import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import polars as pl

from recsys.models.base import History, Request


class Popular:
    name = "popular"

    def fit(self, history: History) -> None:
        counts = (
            history.interactions.filter(pl.col("stars") >= history.positive_min_stars)
            .group_by("business_id")
            .agg(pl.col("user_id").n_unique().alias("positives"))
        )
        ranked = (
            history.businesses.join(counts, on="business_id", how="left")
            .with_columns(pl.col("positives").fill_null(0))
            .sort(["positives", "business_id"], descending=[True, False])
        )
        self.ranked = {
            metro: items
            for metro, items in ranked.group_by("metro", maintain_order=True)
            .agg("business_id")
            .iter_rows()
        }

    def recommend(self, requests: Sequence[Request], k: int) -> list[list[str]]:
        results = []
        for request in requests:
            selected = []
            for item in self.ranked.get(request.metro, []):
                if len(selected) >= k:
                    break
                if item not in request.exclude:
                    selected.append(item)
            results.append(selected)
        return results

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "ranked.json").write_text(json.dumps(self.ranked) + "\n")

    @classmethod
    def load(cls, path: Path):
        model = cls()
        model.ranked = json.loads((path / "ranked.json").read_text())
        return model


class RecentPopular(Popular):
    name = "recent_popular"

    def fit(self, history: History) -> None:
        super().fit(history)
        counts = (
            history.interactions.filter(
                pl.col("stars") >= history.positive_min_stars,
                pl.col("ts") >= history.split_start - timedelta(days=180),
            )
            .group_by("business_id")
            .agg(pl.col("user_id").n_unique())
        )
        recent = dict(counts.iter_rows())
        for metro, items in self.ranked.items():
            positive = sorted(
                (item for item in items if recent.get(item, 0) > 0),
                key=lambda item: (-recent[item], item),
            )
            zero = [item for item in items if recent.get(item, 0) == 0]
            self.ranked[metro] = positive + zero
