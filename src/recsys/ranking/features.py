import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from recsys.config import Config
from recsys.models.base import History, Request
from recsys.retrieval import DEFAULT_SIZES, Candidate, CandidateGenerator

TT_SIM_HISTORY = 50

ATTRIBUTES = (
    "BusinessAcceptsCreditCards",
    "BikeParking",
    "GoodForKids",
    "HasTV",
    "OutdoorSeating",
    "RestaurantsDelivery",
    "RestaurantsGoodForGroups",
    "RestaurantsReservations",
    "RestaurantsTakeOut",
    "WheelchairAccessible",
    "Caters",
)
FEATURE_GROUPS = {
    "retrieval": (
        "rank_two_tower",
        "rank_als",
        "rank_recent_popular",
        "list_position",
        "n_sources",
        "score_two_tower",
        "score_als",
    ),
    "business": (
        "b_pos_all",
        "b_pos_90d",
        "b_pos_180d",
        "b_pos_prev_180d",
        "b_reviews_all",
        "b_stars_smoothed",
        "b_age_days",
        "b_checkins_180d",
        "b_tips_180d",
        "b_n_categories",
        "b_price",
        "b_noise",
        *(f"b_attr_{name}" for name in ATTRIBUTES),
    ),
    "user": (
        "u_reviews",
        "u_mean_stars",
        "u_pos_share",
        "u_age_days",
        "u_yelping_days",
        "u_elite_years",
    ),
    "cross": ("x_dist_km", "x_cat_share", "x_tt_max_sim"),
}


@dataclass(frozen=True)
class FeatureInputs:
    businesses: pl.DataFrame
    users: pl.DataFrame
    tips: pl.DataFrame
    checkins: pl.DataFrame


def load_feature_inputs(cfg: Config) -> FeatureInputs:
    return FeatureInputs(
        *(
            pl.read_parquet(cfg.data_dir / f"{name}.parquet")
            for name in ("businesses", "users", "tips", "checkins")
        )
    )


def _frame(rows, key, columns):
    return pl.DataFrame(rows, schema={key: pl.String, **dict.fromkeys(columns, pl.Float32)})


def _attributes(value):
    attrs = json.loads(value) if value is not None else {}
    attrs = attrs or {}
    price = attrs.get("RestaurantsPriceRange2")
    try:
        price = int(price) if price is not None else None
    except (ValueError, TypeError):
        price = None
    noise = str(attrs.get("NoiseLevel", "")).removeprefix("u").strip("'\"")
    return {
        "b_price": price,
        "b_noise": {"quiet": 1, "average": 2, "loud": 3, "very_loud": 4}.get(noise),
        **{f"b_attr_{name}": {"True": 1, "False": 0}.get(attrs.get(name)) for name in ATTRIBUTES},
    }


class Location(NamedTuple):
    latitude: float
    longitude: float
    categories: tuple[str, ...]


@dataclass(frozen=True)
class FeatureStore:
    cutoff: datetime
    positive_min_stars: int
    business: pl.DataFrame
    users: pl.DataFrame
    histories: dict[str, tuple[list[str], list[int]]]
    locations: dict[str, Location]

    @classmethod
    def build(cls, history: History, inputs: FeatureInputs) -> "FeatureStore":
        cutoff = history.split_start
        reviews = history.interactions
        positive = pl.col("stars") >= history.positive_min_stars
        recent90 = pl.col("ts") >= cutoff - timedelta(days=90)
        recent180 = pl.col("ts") >= cutoff - timedelta(days=180)
        previous180 = pl.col("ts").is_between(
            cutoff - timedelta(days=360), cutoff - timedelta(days=180), closed="left"
        )
        business = reviews.group_by("business_id").agg(
            positive.sum().alias("b_pos_all"),
            (positive & recent90).sum().alias("b_pos_90d"),
            (positive & recent180).sum().alias("b_pos_180d"),
            (positive & previous180).sum().alias("b_pos_prev_180d"),
            pl.len().alias("b_reviews_all"),
            pl.col("stars").sum().alias("star_sum"),
            ((pl.lit(cutoff) - pl.col("ts").min()).dt.total_seconds() / 86400).alias("b_age_days"),
        )
        means = (
            reviews.join(inputs.businesses.select("business_id", "metro"), on="business_id")
            .group_by("metro")
            .agg(pl.col("stars").mean().alias("metro_mean"))
        )
        static = []
        for row in inputs.businesses.iter_rows(named=True):
            static.append(
                {
                    "business_id": row["business_id"],
                    "b_n_categories": len(row["categories"]),
                    **_attributes(row["attributes"]),
                }
            )
        static_columns = (
            "b_n_categories",
            "b_price",
            "b_noise",
            *(f"b_attr_{n}" for n in ATTRIBUTES),
        )
        business = (
            inputs.businesses.select("business_id", "metro")
            .join(business, on="business_id", how="left")
            .join(means, on="metro", how="left")
            .with_columns(
                (
                    (pl.col("star_sum") + 10 * pl.col("metro_mean"))
                    / (pl.col("b_reviews_all") + 10)
                ).alias("b_stars_smoothed")
            )
            .join(_frame(static, "business_id", static_columns), on="business_id", how="left")
        )
        for frame, name in ((inputs.tips, "b_tips_180d"), (inputs.checkins, "b_checkins_180d")):
            counts = (
                frame.filter(
                    pl.col("ts").is_between(cutoff - timedelta(days=180), cutoff, closed="left")
                )
                .group_by("business_id")
                .len(name=name)
            )
            business = business.join(counts, on="business_id", how="left").with_columns(
                pl.col(name).fill_null(0)
            )
        users = reviews.group_by("user_id").agg(
            pl.len().alias("u_reviews"),
            pl.col("stars").mean().alias("u_mean_stars"),
            positive.mean().alias("u_pos_share"),
            ((pl.lit(cutoff) - pl.col("ts").min()).dt.total_seconds() / 86400).alias("u_age_days"),
        )
        metadata = inputs.users.select(
            "user_id",
            pl.when(pl.col("yelping_since") < cutoff)
            .then((pl.lit(cutoff) - pl.col("yelping_since")).dt.total_seconds() / 86400)
            .alias("u_yelping_days"),
            pl.col("elite_years")
            .list.eval(pl.element() < cutoff.year)
            .list.sum()
            .alias("u_elite_years"),
        )
        users = users.join(metadata, on="user_id", how="full", coalesce=True)
        histories = {
            user: (items, stars)
            for user, items, stars in reviews.sort(["ts", "business_id"])
            .group_by("user_id")
            .agg("business_id", "stars")
            .iter_rows()
        }
        locations = {
            row["business_id"]: Location(
                float("nan") if row["latitude"] is None else row["latitude"],
                float("nan") if row["longitude"] is None else row["longitude"],
                tuple(row["categories"]),
            )
            for row in inputs.businesses.iter_rows(named=True)
        }
        return cls(
            cutoff,
            history.positive_min_stars,
            business.select("business_id", *FEATURE_GROUPS["business"]),
            users,
            histories,
            locations,
        )

    def features(self, pairs: pl.DataFrame, generator: CandidateGenerator) -> pl.DataFrame:
        histories = self.histories
        locations = self.locations
        users = self.users.filter(pl.col("user_id").is_in(pairs["user_id"].unique()))
        frame = (
            pairs.join(
                self.business,
                on="business_id",
                how="left",
                maintain_order="left",
            )
            .join(users, on="user_id", how="left", maintain_order="left")
            .with_columns(
                pl.sum_horizontal(
                    pl.col(f"rank_{name}").is_not_null().cast(pl.Int32)
                    for name in ("two_tower", "als", "recent_popular")
                ).alias("n_sources")
            )
        )
        tt = generator.sources["two_tower"]
        als = generator.sources["als"]
        tt_index = {item: i for i, item in enumerate(tt.items)}
        als_index = {item: i for i, item in enumerate(als.items)}
        columns = {
            name: np.full(frame.height, np.nan, dtype=np.float32)
            for name in ("score_two_tower", "score_als", *FEATURE_GROUPS["cross"])
        }
        groups = frame.with_row_index("row").group_by("user_id").agg("row", "business_id")
        tt_users = dict(
            zip(groups["user_id"], tt.user_vectors(groups["user_id"].to_list()), strict=True)
        )
        for user, rows, items in groups.iter_rows():
            item_ids = np.array([tt_index[item] for item in items])
            vectors = tt.vectors[item_ids]
            if tt.covers(user):
                columns["score_two_tower"][rows] = vectors @ tt_users[user]
            if als.covers(user):
                indices = [als_index[item] for item in items]
                columns["score_als"][rows] = (
                    als.item_factors[indices] @ als.user_factors[als.users[user]]
                )
            if user not in histories:
                continue
            past_items, stars = histories[user]
            coords = np.array(
                [[locations[item].latitude, locations[item].longitude] for item in past_items],
                dtype=float,
            )
            valid = np.isfinite(coords).all(axis=1)
            if valid.any():
                center = np.radians(coords[valid].mean(axis=0))
                dest = np.radians(
                    np.array(
                        [[locations[item].latitude, locations[item].longitude] for item in items],
                        dtype=float,
                    )
                )
                delta = dest - center
                a = (
                    np.sin(delta[:, 0] / 2) ** 2
                    + np.cos(center[0]) * np.cos(dest[:, 0]) * np.sin(delta[:, 1] / 2) ** 2
                )
                columns["x_dist_km"][rows] = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            positives = [
                item
                for item, star in zip(past_items, stars, strict=True)
                if star >= self.positive_min_stars
            ]
            if not positives:
                continue
            category_sets = [set(locations[item].categories) for item in positives]
            shares = {}
            for item in items:
                cats = frozenset(locations[item].categories)
                if cats not in shares:
                    shares[cats] = sum(bool(cats & other) for other in category_sets) / len(
                        positives
                    )
            columns["x_cat_share"][rows] = [
                shares[frozenset(locations[item].categories)] for item in items
            ]
            past_vectors = tt.vectors[[tt_index[item] for item in positives[-TT_SIM_HISTORY:]]]
            for start in range(0, len(rows), 1024):
                columns["x_tt_max_sim"][rows[start : start + 1024]] = (
                    vectors[start : start + 1024] @ past_vectors.T
                ).max(axis=1)
        frame = frame.with_columns(
            pl.Series(name, values).fill_nan(None) for name, values in columns.items()
        )
        return frame.with_columns(
            pl.col(name).cast(pl.Float32) for group in FEATURE_GROUPS.values() for name in group
        )

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.business.write_parquet(path / "business.parquet")
        self.users.write_parquet(path / "users.parquet")
        pl.DataFrame(
            [(user, items, stars) for user, (items, stars) in self.histories.items()],
            schema={
                "user_id": pl.String,
                "business_ids": pl.List(pl.String),
                "stars": pl.List(pl.Int64),
            },
            orient="row",
        ).write_parquet(path / "histories.parquet")
        pl.DataFrame(
            [
                (item, loc.latitude, loc.longitude, list(loc.categories))
                for item, loc in self.locations.items()
            ],
            schema={
                "business_id": pl.String,
                "latitude": pl.Float64,
                "longitude": pl.Float64,
                "categories": pl.List(pl.String),
            },
            orient="row",
        ).write_parquet(path / "locations.parquet")
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "cutoff": self.cutoff.isoformat(),
                    "positive_min_stars": self.positive_min_stars,
                }
            )
            + "\n"
        )

    @classmethod
    def load(cls, path: Path) -> "FeatureStore":
        meta = json.loads((path / "meta.json").read_text())
        histories = {
            user: (items, stars)
            for user, items, stars in pl.read_parquet(path / "histories.parquet").iter_rows()
        }
        locations = {
            item: Location(latitude, longitude, tuple(categories))
            for item, latitude, longitude, categories in pl.read_parquet(
                path / "locations.parquet"
            ).iter_rows()
        }
        return cls(
            datetime.fromisoformat(meta["cutoff"]),
            meta["positive_min_stars"],
            pl.read_parquet(path / "business.parquet"),
            pl.read_parquet(path / "users.parquet"),
            histories,
            locations,
        )


def candidate_pairs(
    requests: Sequence[Request],
    candidates: Sequence[Sequence[Candidate]],
    truth: Mapping[str, frozenset[str]] | None = None,
) -> pl.DataFrame:
    schema = {"user_id": pl.String, "business_id": pl.String, "list_position": pl.Int64}
    schema.update({f"rank_{name}": pl.Int64 for name in DEFAULT_SIZES})
    if truth is not None:
        schema["label"] = pl.Int8
    rows = [
        (
            request.user_id,
            item.business_id,
            position,
            *(item.source_ranks.get(name) for name in DEFAULT_SIZES),
            *((int(item.business_id in truth[request.user_id]),) if truth is not None else ()),
        )
        for request, ranked in zip(requests, candidates, strict=True)
        for position, item in enumerate(ranked)
    ]
    return pl.DataFrame(rows, schema=schema, orient="row")
