from datetime import datetime

import polars as pl
import pytest

from recsys.eval.task import EvalTask
from recsys.models.base import History, Request
from recsys.retrieval import Candidate, CandidateGenerator, candidate_recall


class Source:
    def __init__(self, ranked):
        self.ranked = ranked
        self.fitted = False

    def fit(self, history):
        self.fitted = True

    def recommend(self, requests, k):
        assert self.fitted
        return [self.ranked[:k] for _ in requests]


def test_round_robin_and_ranks():
    sources = {
        "two_tower": Source(["a", "b", "c"]),
        "als": Source(["b", "d", "a"]),
        "recent_popular": Source(["e", "a"]),
    }
    generator = CandidateGenerator(sources, {name: 3 for name in sources}, "recent_popular")
    generator.fit(None)
    ranked = generator.generate([Request("u", "city", frozenset())])[0]
    assert [item.business_id for item in ranked] == ["a", "b", "e", "d", "c"]
    assert ranked[0].source_ranks == {"two_tower": 0, "als": 2, "recent_popular": 1}
    assert ranked[1].source_ranks == {"two_tower": 1, "als": 0}
    assert generator.generate([]) == []


def test_recall_and_source_contributions():
    history = History(
        pl.DataFrame({"ts": pl.Series([], dtype=pl.Datetime)}),
        pl.DataFrame(),
        datetime(2021, 1, 1),
        4,
    )
    task = EvalTask(
        "val",
        history,
        [Request("u", "city", frozenset())],
        {"u": frozenset({"a", "b", "c"})},
        {"u": "warm"},
        {},
    )
    report = candidate_recall(
        [
            [
                Candidate("a", {"tower": 0, "als": 1}),
                Candidate("x", {"als": 0}),
                Candidate("c", {"tower": 1}),
            ]
        ],
        task,
        {"tower": Source([]), "als": Source([])},
    )
    assert report.overall["candidate_recall"] == pytest.approx(2 / 3)
    assert report.overall["mean_list_length"] == 3
    assert report.overall["source_recall"] == {"tower": 2 / 3, "als": 1 / 3}
    assert report.overall["only_by_source"] == {"tower": 1 / 3, "als": 0}
    assert report.slices["warm"] == report.overall
    assert report.slices["cold"]["users"] == 0
    assert report.slices["cold"]["covered_share"] == {"tower": 1.0, "als": 1.0}
    with pytest.raises(ValueError, match="count"):
        candidate_recall([], task, {})


class PersonalizedSource(Source):
    def covers(self, user_id):
        return user_id == "warm"

    def recommend(self, requests, k):
        assert all(self.covers(request.user_id) for request in requests)
        return super().recommend(requests, k)


def test_uncovered_budget_and_coverage_report():
    sources = {
        "backfill": Source(["a", "b", "c", "d"]),
        "personalized": PersonalizedSource(["x", "y"]),
    }
    generator = CandidateGenerator(sources, {"backfill": 1, "personalized": 2}, "backfill")
    generator.fit(None)
    requests = [Request(user, "city", frozenset()) for user in ("cold", "warm", "light")]
    candidates = generator.generate(requests)
    assert [item.business_id for item in candidates[0]] == ["a", "b", "c"]
    assert all(item.source_ranks.keys() == {"backfill"} for item in candidates[0])
    assert [item.business_id for item in candidates[1]] == ["a", "x", "y"]
    task = EvalTask(
        "val",
        None,
        requests,
        {user: frozenset({"c", "x"}) for user in ("cold", "warm", "light")},
        {user: user for user in ("cold", "warm", "light")},
        {},
    )
    report = candidate_recall(candidates, task, sources)
    assert report.overall["covered_share"] == {"backfill": 1.0, "personalized": 1 / 3}
    for label in ("cold", "light"):
        assert report.slices[label]["covered_share"] == {"backfill": 1.0, "personalized": 0.0}
        assert report.slices[label]["source_recall"] == {"backfill": 0.5, "personalized": 0.0}
    assert report.slices["warm"]["covered_share"] == {"backfill": 1.0, "personalized": 1.0}
    cold_report = candidate_recall([[] for _ in requests], task, sources)
    assert cold_report.overall["covered_share"] == report.overall["covered_share"]
    assert cold_report.overall["source_recall"]["personalized"] == 0.0


def test_unknown_backfill():
    with pytest.raises(ValueError, match="Backfill"):
        CandidateGenerator({"source": Source([])}, {"source": 1}, "missing")
