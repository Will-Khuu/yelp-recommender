import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from recsys.models.base import History, Request
from recsys.models.popular import RecentPopular


class ItemTower(nn.Module):
    def __init__(self, n_items, n_categories, n_metros, categories, metros, dim=64):
        super().__init__()
        self.id_embedding = nn.Embedding(n_items, dim)
        self.category_bag = nn.EmbeddingBag(n_categories + 1, dim, mode="mean", padding_idx=0)
        self.metro_embedding = nn.Embedding(n_metros, dim)
        self.linear = nn.Linear(dim, dim)
        self.register_buffer("categories", categories)
        self.register_buffer("metros", metros)

    def forward(self, item_idx):
        features = (
            self.id_embedding(item_idx)
            + self.category_bag(self.categories[item_idx])
            + self.metro_embedding(self.metros[item_idx])
        )
        return F.normalize(self.linear(features), dim=-1)


class UserTower(nn.Module):
    def __init__(self, item_embedding, dim=64):
        super().__init__()
        self.item_embedding = item_embedding
        self.linear = nn.Linear(dim, dim)

    def forward(self, history_items, mask):
        embedded = self.item_embedding(history_items) * mask.unsqueeze(-1)
        mean = embedded.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(self.linear(mean), dim=-1)


class TwoTower:
    """Exact per-metro IndexFlatIP search is sufficient for catalogs of about 20k items."""

    name = "two_tower"

    def __init__(
        self,
        dim=64,
        epochs=40,
        batch_size=1024,
        lr=1e-3,
        temperature=0.05,
        max_history=50,
        min_category_count=20,
    ):
        positive = (dim, batch_size, lr, temperature, max_history, min_category_count)
        if any(value <= 0 for value in positive) or epochs < 0:
            raise ValueError("TwoTower requires positive hyperparameters and nonnegative epochs")
        self.dim = dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.temperature = temperature
        self.max_history = max_history
        self.min_category_count = min_category_count
        self.device = torch.device("cpu")

    def fit(self, history: History) -> None:
        # Bound native threading to avoid competing OpenMP pools on CPU.
        torch.set_num_threads(1)
        faiss.omp_set_num_threads(1)
        torch.manual_seed(0)
        np.random.seed(0)
        self.popular = RecentPopular()
        self.popular.fit(history)
        catalog = history.businesses.sort("business_id")
        interactions = history.interactions
        self.items = catalog["business_id"].to_list()
        item_index = {item: i for i, item in enumerate(self.items)}
        categories = catalog["categories"].to_list()
        counts = Counter(category for row in categories for category in set(row))
        vocabulary = {
            category: i + 1
            for i, category in enumerate(
                sorted(
                    category
                    for category, count in counts.items()
                    if count >= self.min_category_count
                )
            )
        }
        category_ids = np.zeros((len(self.items), 8), dtype=np.int64)
        for i, row in enumerate(categories):
            selected = [vocabulary[category] for category in row if category in vocabulary][:8]
            category_ids[i, : len(selected)] = selected
        metros = {metro: i for i, metro in enumerate(sorted(catalog["metro"].unique()))}
        metro_ids = torch.tensor([metros[metro] for metro in catalog["metro"]], dtype=torch.long)
        self.item_tower = ItemTower(
            len(self.items),
            len(vocabulary),
            len(metros),
            torch.from_numpy(category_ids),
            metro_ids,
            self.dim,
        ).to(self.device)
        self.user_tower = UserTower(self.item_tower.id_embedding, self.dim).to(self.device)
        positives = (
            interactions.filter(pl.col("stars") >= history.positive_min_stars)
            .sort(["user_id", "ts", "business_id"])
            .unique(["user_id", "business_id"], keep="last", maintain_order=True)
            .sort(["user_id", "ts", "business_id"])
        )
        self.histories = {}
        flat, starts, targets = [], [], []
        for user, businesses in (
            positives.group_by("user_id", maintain_order=True).agg("business_id").iter_rows()
        ):
            items = [item_index[item] for item in businesses]
            start = len(flat)
            flat.extend(items)
            targets.extend(range(start + 1, start + len(items)))
            starts.extend([start] * (len(items) - 1))
            self.histories[user] = items[-self.max_history :]
        flat = np.array(flat, dtype=np.int64)
        targets = np.array(targets, dtype=np.int64)
        starts = np.array(starts, dtype=np.int64)
        if len(targets):
            probabilities = np.bincount(flat[targets], minlength=len(self.items)) / len(targets)
            log_q = torch.from_numpy(np.log(probabilities.clip(min=1e-12)).astype(np.float32))
            parameters = list(
                dict.fromkeys([*self.item_tower.parameters(), *self.user_tower.parameters()])
            )
            optimizer = torch.optim.Adam(parameters, lr=self.lr)
            generator = torch.Generator(device="cpu").manual_seed(0)
            for _ in range(self.epochs):
                order = torch.randperm(len(targets), generator=generator).numpy()
                for offset in range(0, len(order), self.batch_size):
                    batch = order[offset : offset + self.batch_size]
                    positions = targets[batch, None] - np.arange(self.max_history, 0, -1)
                    mask = positions >= starts[batch, None]
                    inputs = torch.from_numpy(flat[positions.clip(min=0)])
                    target = torch.from_numpy(flat[targets[batch]])
                    users = self.user_tower(inputs, torch.from_numpy(mask))
                    items = self.item_tower(target)
                    scores = users @ items.T / self.temperature - log_q[target].unsqueeze(0)
                    duplicates = target[:, None] == target[None, :]
                    duplicates.fill_diagonal_(False)
                    scores = scores.masked_fill(duplicates, -torch.inf)
                    loss = F.cross_entropy(scores, torch.arange(len(batch)))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
        self.item_tower.eval()
        self.user_tower.eval()
        self.vectors = self.item_vectors()
        self.metro_items = {}
        self.indexes = {}
        for metro, businesses in catalog.group_by("metro").agg("business_id").iter_rows():
            indices = np.array([item_index[item] for item in businesses], dtype=np.int64)
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.vectors[indices])
            self.metro_items[metro] = indices
            self.indexes[metro] = index

    def item_vectors(self) -> np.ndarray:
        """Return vectors in self.items (sorted business_id) order."""
        with torch.no_grad():
            batches = [
                self.item_tower(torch.arange(start, min(start + 4096, len(self.items)))).numpy()
                for start in range(0, len(self.items), 4096)
            ]
        return np.concatenate(batches) if batches else np.empty((0, self.dim), dtype=np.float32)

    def user_vectors(self, user_ids) -> np.ndarray:
        vectors = np.zeros((len(user_ids), self.dim), dtype=np.float32)
        with torch.no_grad():
            for row, user in enumerate(user_ids):
                items = self.histories.get(user, [])
                if not items:
                    continue
                inputs = np.zeros((1, self.max_history), dtype=np.int64)
                mask = np.zeros_like(inputs, dtype=bool)
                inputs[0, : len(items)] = items
                mask[0, : len(items)] = True
                vectors[row] = self.user_tower(
                    torch.from_numpy(inputs), torch.from_numpy(mask)
                ).numpy()[0]
        return vectors

    def covers(self, user_id: str) -> bool:
        return user_id in self.histories

    def recommend(self, requests: Sequence[Request], k: int) -> list[list[str]]:
        self.last_fallback_count = 0
        results = [[] for _ in requests]
        if k <= 0:
            return results
        groups = defaultdict(list)
        for position, request in enumerate(requests):
            if request.user_id not in self.histories:
                results[position] = self.popular.recommend([request], k)[0]
                self.last_fallback_count += 1
            else:
                groups[request.metro].append(position)
        for metro, positions in groups.items():
            if metro not in self.indexes:
                continue
            indices = self.metro_items[metro]
            for start in range(0, len(positions), 256):
                batch = positions[start : start + 256]
                vectors = self.user_vectors([requests[i].user_id for i in batch])
                size = min(len(indices), k + max(len(requests[i].exclude) for i in batch))
                _, neighbors = self.indexes[metro].search(vectors, size)
                for row, position in enumerate(batch):
                    ranked = [self.items[indices[i]] for i in neighbors[row] if i >= 0]
                    results[position] = [
                        item for item in ranked if item not in requests[position].exclude
                    ][:k]
        return results

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "item_tower": self.item_tower.state_dict(),
                "user_tower": self.user_tower.state_dict(),
            },
            path / "towers.pt",
        )
        np.save(path / "vectors.npy", self.vectors)
        params = {
            name: getattr(self, name)
            for name in (
                "dim",
                "epochs",
                "batch_size",
                "lr",
                "temperature",
                "max_history",
                "min_category_count",
            )
        }
        meta = {
            **params,
            "n_items": len(self.items),
            "n_categories": self.item_tower.category_bag.num_embeddings - 1,
            "n_metros": self.item_tower.metro_embedding.num_embeddings,
            "items": self.items,
            "metro_items": {metro: items.tolist() for metro, items in self.metro_items.items()},
        }
        (path / "two_tower.json").write_text(json.dumps(meta) + "\n")
        pl.DataFrame(
            list(self.histories.items()),
            schema={"user_id": pl.String, "items": pl.List(pl.Int64)},
            orient="row",
        ).write_parquet(path / "histories.parquet")
        self.popular.save(path / "popular")

    @classmethod
    def load(cls, path: Path):
        torch.set_num_threads(1)
        faiss.omp_set_num_threads(1)
        meta = json.loads((path / "two_tower.json").read_text())
        model = cls(
            **{
                name: meta[name]
                for name in (
                    "dim",
                    "epochs",
                    "batch_size",
                    "lr",
                    "temperature",
                    "max_history",
                    "min_category_count",
                )
            }
        )
        model.items = meta["items"]
        model.item_tower = ItemTower(
            meta["n_items"],
            meta["n_categories"],
            meta["n_metros"],
            torch.zeros((meta["n_items"], 8), dtype=torch.long),
            torch.zeros(meta["n_items"], dtype=torch.long),
            model.dim,
        )
        model.user_tower = UserTower(model.item_tower.id_embedding, model.dim)
        states = torch.load(path / "towers.pt", weights_only=True, map_location="cpu")
        model.item_tower.load_state_dict(states["item_tower"])
        model.user_tower.load_state_dict(states["user_tower"])
        model.item_tower.eval()
        model.user_tower.eval()
        model.vectors = np.load(path / "vectors.npy", allow_pickle=False)
        model.histories = dict(pl.read_parquet(path / "histories.parquet").iter_rows())
        model.metro_items = {
            metro: np.array(items, dtype=np.int64) for metro, items in meta["metro_items"].items()
        }
        model.indexes = {}
        for metro, indices in model.metro_items.items():
            index = faiss.IndexFlatIP(model.dim)
            index.add(model.vectors[indices])
            model.indexes[metro] = index
        model.popular = RecentPopular.load(path / "popular")
        return model
