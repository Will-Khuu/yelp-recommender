from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import polars as pl
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from recsys.models.base import History, Request
from recsys.models.popular import Popular


class ALS:
    name = "als"

    def fit(self, history: History) -> None:
        self.popular = Popular()
        self.popular.fit(history)
        positives = (
            history.interactions.filter(pl.col("stars") >= history.positive_min_stars)
            .select("user_id", "business_id")
            .unique()
        )
        self.items = sorted(history.businesses["business_id"].to_list())
        item_index = {item: i for i, item in enumerate(self.items)}
        self.users = {user: i for i, user in enumerate(sorted(positives["user_id"].unique()))}
        self.metro_items = {
            metro: np.array([item_index[item] for item in sorted(items)], dtype=np.int32)
            for metro, items in history.businesses.group_by("metro").agg("business_id").iter_rows()
        }
        self.model = AlternatingLeastSquares(
            factors=64, regularization=0.05, alpha=10.0, iterations=20, random_state=0
        )
        if not self.users or not self.items:
            return
        rows = np.array([self.users[user] for user in positives["user_id"]])
        columns = np.array([item_index[item] for item in positives["business_id"]])
        matrix = csr_matrix(
            (np.ones(positives.height, dtype=np.float32), (rows, columns)),
            shape=(len(self.users), len(self.items)),
        )
        self.model.fit(matrix, show_progress=False)

    def covers(self, user_id: str) -> bool:
        return user_id in self.users

    def recommend(self, requests: Sequence[Request], k: int) -> list[list[str]]:
        self.last_fallback_count = 0
        results: list[list[str]] = [[] for _ in requests]
        if k <= 0:
            return results
        groups = defaultdict(list)
        for i, request in enumerate(requests):
            if request.user_id not in self.users:
                results[i] = self.popular.recommend([request], k)[0]
                self.last_fallback_count += 1
            else:
                groups[request.metro].append(i)
        for metro, positions in groups.items():
            items = self.metro_items.get(metro, np.array([], dtype=np.int32))
            if not items.size:
                continue
            factors = self.model.item_factors[items]
            local_index = {self.items[item]: i for i, item in enumerate(items)}
            for start in range(0, len(positions), 256):
                batch = positions[start : start + 256]
                users = [self.users[requests[i].user_id] for i in batch]
                scores = self.model.user_factors[users] @ factors.T
                for row, position in enumerate(batch):
                    excluded = [
                        local_index[item]
                        for item in requests[position].exclude
                        if item in local_index
                    ]
                    scores[row, excluded] = -np.inf
                size = min(k, items.size)
                top = np.argpartition(-scores, size - 1, axis=1)[:, :size]
                for row, position in enumerate(batch):
                    cutoff = scores[row, top[row]].min()
                    candidates = np.flatnonzero(scores[row] >= cutoff)
                    candidates = candidates[np.isfinite(scores[row, candidates])]
                    order = np.lexsort((items[candidates], -scores[row, candidates]))
                    results[position] = [self.items[items[i]] for i in candidates[order[:k]]]
        return results
