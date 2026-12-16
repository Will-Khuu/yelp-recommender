from dataclasses import dataclass
from time import perf_counter

import polars as pl

from recsys.models.base import Request
from recsys.ranking.features import candidate_pairs
from recsys.retrieval import DEFAULT_SIZES
from recsys.serving.bundle import Bundle


class UnknownMetro(ValueError):
    pass


class MetroRequired(ValueError):
    pass


@dataclass(frozen=True)
class RecommendedItem:
    business_id: str
    name: str
    score: float
    sources: list[str]


@dataclass(frozen=True)
class Recommendation:
    user_id: str
    metro: str
    cold: bool
    items: list[RecommendedItem]
    timings_ms: dict[str, float]


def recommend(bundle: Bundle, user_id: str, k: int, metro: str | None = None) -> Recommendation:
    start = perf_counter()
    if metro is not None:
        if metro not in bundle.metros:
            raise UnknownMetro(f"Unknown metro: {metro}")
    else:
        metro = bundle.home_metros.get(user_id) or bundle.default_metro
        if metro is None:
            raise MetroRequired("A metro is required for this user")
    cold = user_id not in bundle.store.histories
    exclude = frozenset() if cold else frozenset(bundle.store.histories[user_id][0])
    request = Request(user_id, metro, exclude)
    retrieval_start = perf_counter()
    candidates = bundle.generator.generate([request])[0]
    features_start = perf_counter()
    pairs = candidate_pairs([request], [candidates])
    frame = bundle.store.features(pairs, bundle.generator)
    ranking_start = perf_counter()
    items = []
    if candidates:
        scores = bundle.ranker.score(frame)
        ranked = (
            frame.with_columns(pl.Series("score", scores))
            .sort(["score", "list_position"], descending=[True, False])
            .head(k)
        )
        for row in ranked.iter_rows(named=True):
            candidate = candidates[int(row["list_position"])]
            items.append(
                RecommendedItem(
                    row["business_id"],
                    bundle.names[row["business_id"]],
                    float(row["score"]),
                    [name for name in DEFAULT_SIZES if name in candidate.source_ranks],
                )
            )
    end = perf_counter()
    return Recommendation(
        user_id,
        metro,
        cold,
        items,
        {
            "retrieval": (features_start - retrieval_start) * 1000,
            "features": (ranking_start - features_start) * 1000,
            "ranking": (end - ranking_start) * 1000,
            "total": (end - start) * 1000,
        },
    )
