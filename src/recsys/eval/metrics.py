from collections.abc import Sequence
from math import log2


def recall_at_k(ranked: Sequence[str], truth: frozenset[str], k: int) -> float:
    if not truth or k <= 0:
        return 0.0
    return len(set(ranked[:k]) & truth) / len(truth)


def ndcg_at_k(ranked: Sequence[str], truth: frozenset[str], k: int) -> float:
    if not truth or k <= 0:
        return 0.0
    actual = sum(1 / log2(i + 2) for i, item in enumerate(ranked[:k]) if item in truth)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(truth))))
    return actual / ideal


def hit_rate_at_k(ranked: Sequence[str], truth: frozenset[str], k: int) -> float:
    return float(k > 0 and bool(set(ranked[:k]) & truth))
