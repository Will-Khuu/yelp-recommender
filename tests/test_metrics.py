from math import log2

import pytest

from recsys.eval.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k


def test_recall():
    assert recall_at_k(["a", "x", "b", "c"], frozenset({"a", "b", "c"}), 3) == 2 / 3


def test_ndcg():
    truth = frozenset({"a", "b"})
    assert ndcg_at_k(["a", "b", "x"], truth, 3) == 1.0
    expected = (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3))
    assert ndcg_at_k(["x", "a", "y", "b"], truth, 4) == pytest.approx(expected)


@pytest.mark.parametrize("metric", [recall_at_k, ndcg_at_k, hit_rate_at_k])
def test_empty(metric):
    assert metric([], frozenset({"a"}), 10) == 0
    assert metric(["a"], frozenset(), 10) == 0
    assert metric(["a"], frozenset({"a"}), 0) == 0


def test_hit_rate():
    assert hit_rate_at_k(["x", "a"], frozenset({"a"}), 1) == 0
    assert hit_rate_at_k(["x", "a"], frozenset({"a"}), 2) == 1
