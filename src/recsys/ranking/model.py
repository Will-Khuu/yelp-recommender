import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import xgboost as xgb

from recsys.config import Config

RankSplit = Literal["val", "test"]

DEFAULT_PARAMS = {
    "objective": "rank:ndcg",
    "eval_metric": "ndcg@10",
    "eta": 0.05,
    "max_depth": 6,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "lambdarank_pair_method": "topk",
    "tree_method": "hist",
    "seed": 0,
}
NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 50


def ranker_dir(cfg: Config, split: RankSplit) -> Path:
    return cfg.data_dir / f"ranker_{split}"


def sample_negatives(frame: pl.DataFrame, count: int, rng: np.random.Generator) -> pl.DataFrame:
    indices = []
    for _, rows, labels in (
        frame.with_row_index("row")
        .sort("user_id")
        .group_by("user_id", maintain_order=True)
        .agg("row", "label")
        .iter_rows()
    ):
        positive = [row for row, label in zip(rows, labels, strict=True) if label]
        negative = [row for row, label in zip(rows, labels, strict=True) if not label]
        indices.extend(positive)
        indices.extend(rng.choice(negative, min(count, len(negative)), replace=False).tolist())
    return frame[sorted(indices)]


class Ranker:
    def __init__(
        self,
        features: Sequence[str],
        params: dict | None = None,
        negatives_per_user: int = 100,
        early_stopping_users: float = 0.1,
        seed: int = 0,
    ):
        self.features = list(features)
        self.params = {**DEFAULT_PARAMS, "seed": seed, **(params or {})}
        self.negatives_per_user = negatives_per_user
        self.early_stopping_users = early_stopping_users
        self.seed = seed

    def _matrix(self, frame, *, grouped=False):
        missing = set(self.features) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        values = frame.select(self.features).cast(pl.Float32).to_numpy()
        kwargs = {}
        if grouped:
            kwargs = {
                "label": frame["label"].to_numpy(),
                "qid": frame["user_id"].rank("dense").to_numpy().astype(np.uint32),
            }
        return xgb.DMatrix(values, feature_names=self.features, **kwargs)

    def fit(self, frame: pl.DataFrame) -> None:
        eligible = frame.group_by("user_id").agg(pl.col("label").sum()).filter(pl.col("label") > 0)
        frame = frame.join(eligible.select("user_id"), on="user_id", how="semi")
        if frame.is_empty():
            raise ValueError("Ranker training requires users with positive labels")
        frame = sample_negatives(
            frame, self.negatives_per_user, np.random.default_rng(self.seed)
        ).sort("user_id")
        users = sorted(frame["user_id"].unique())
        rng = np.random.default_rng(self.seed)
        count = min(len(users) - 1, max(1, int(len(users) * self.early_stopping_users)))
        if self.early_stopping_users == 0:
            count = 0
        held = rng.choice(users, count, replace=False).tolist()
        train = frame.filter(~pl.col("user_id").is_in(held))
        valid = frame.filter(pl.col("user_id").is_in(held))
        matrix = self._matrix(train, grouped=True)
        evals = [(self._matrix(valid, grouped=True), "validation")] if count else []
        self.booster = xgb.train(
            self.params,
            matrix,
            num_boost_round=NUM_BOOST_ROUND,
            evals=evals,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS if count else None,
            verbose_eval=False,
        )

    def score(self, frame: pl.DataFrame) -> np.ndarray:
        matrix = self._matrix(frame)
        end = self.booster.best_iteration + 1 if hasattr(self.booster, "best_iteration") else 0
        return self.booster.predict(matrix, iteration_range=(0, end))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(path / "ranker.json")
        (path / "ranker_meta.json").write_text(
            json.dumps({"params": self.params, "features": self.features}, indent=2) + "\n"
        )

    @classmethod
    def load(cls, path: Path) -> "Ranker":
        meta = json.loads((path / "ranker_meta.json").read_text())
        model = cls(meta["features"], meta["params"])
        model.booster = xgb.Booster(model_file=path / "ranker.json")
        return model
