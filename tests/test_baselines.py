import json
from dataclasses import replace
from datetime import datetime
from math import log2

import polars as pl
import pytest

from recsys.config import Config
from recsys.eval.run import evaluate, write_reports
from recsys.eval.task import EvalTask
from recsys.models.als import ALS
from recsys.models.base import History, Request
from recsys.models.popular import Popular, RecentPopular


@pytest.fixture
def history():
    rows = [
        ("u", "a", 5, datetime(2020, 1, 1)),
        ("u", "a", 5, datetime(2020, 12, 1)),
        ("v", "b", 5, datetime(2020, 12, 1)),
        ("w", "b", 5, datetime(2020, 1, 1)),
        ("v", "c", 5, datetime(2020, 1, 1)),
        ("w", "c", 5, datetime(2020, 1, 1)),
        ("v", "d", 1, datetime(2020, 12, 1)),
        ("w", "z", 5, datetime(2020, 12, 1)),
    ]
    return History(
        pl.DataFrame(rows, schema=["user_id", "business_id", "stars", "ts"], orient="row"),
        pl.DataFrame(
            {
                "business_id": ["a", "b", "c", "d", "z"],
                "metro": ["city", "city", "city", "city", "elsewhere"],
            }
        ),
        datetime(2021, 1, 1),
        4,
    )


def test_popular(history):
    model = Popular()
    model.fit(history)
    requests = [Request("u", "city", frozenset({"b"})), Request("cold", "elsewhere", frozenset())]
    assert model.recommend(requests, 50) == [["c", "a", "d"], ["z"]]
    assert model.recommend(requests, 0) == [[], []]


def test_recent_popular(history):
    model = RecentPopular()
    model.fit(history)
    assert model.recommend([Request("cold", "city", frozenset())], 10) == [["a", "b", "c", "d"]]


@pytest.fixture
def task(history):
    return EvalTask(
        "val",
        history,
        [Request("u", "city", frozenset({"a"}))],
        {"u": frozenset({"b", "new"})},
        {"u": "light"},
        {"city": frozenset({"a", "b", "c", "d"}), "elsewhere": frozenset({"z"})},
    )


@pytest.mark.parametrize("ranked", [["a"], ["z"], ["b", "b"], ["unknown"], ["b"] * 51])
def test_contract(task, ranked):
    class Invalid:
        name = "bad_model"

        def fit(self, history):
            pass

        def recommend(self, requests, k):
            return [ranked]

    with pytest.raises(ValueError, match="bad_model.*u"):
        evaluate(task, Invalid())


def test_report(task, tmp_path, capsys):
    report = evaluate(task, Popular())
    assert report.overall == {
        "users": 1,
        "recall_at_10": 0.5,
        "recall_at_50": 0.5,
        "ndcg_at_10": 1 / (1 + 1 / log2(3)),
        "hit_rate_at_10": 1.0,
    }
    assert report.slices["light"] == report.overall
    assert report.slices["cold"]["users"] == 0
    assert report.confidence_intervals["recall_at_10"] == (0.5, 0.5)
    assert report.catalog_coverage_at_10 == 3 / 5
    assert report.truth_outside_catalog == 1
    assert report.truth_outside_catalog_share == 0.5
    assert report.users_with_truth_outside_catalog == 1
    cfg = Config(
        "synthetic",
        tmp_path,
        tmp_path,
        tmp_path,
        None,
        ("Food",),
        datetime(2021, 1, 1),
        datetime(2021, 7, 1),
        4,
    )
    md, data = write_reports(cfg, "val", [report])
    assert md.read_text() == capsys.readouterr().out
    assert "| popular | light | 1 |" in md.read_text()
    assert "| popular | 1 |" in md.read_text()
    assert "| Fallback users |" in md.read_text()
    assert report.fallback_users == 0
    assert json.loads(data.read_text())[0]["fallback_users"] == 0
    assert json.loads(data.read_text())[0]["overall"] == report.overall
    assert evaluate(task, Popular()).confidence_intervals == report.confidence_intervals


def test_empty_task(task):
    report = evaluate(replace(task, requests=[], truth={}, slices={}), Popular())
    assert report.overall["users"] == 0
    assert report.confidence_intervals["recall_at_10"] == (0.0, 0.0)


def test_als_taste_groups_and_cold_fallback():
    rows = []
    for group in ("a", "b"):
        for user in range(20):
            for item in range(6):
                rows.append((f"{group}{user}", f"{group}{item}", 5, datetime(2020, 1, 1)))
        rows.append((f"{group}_target", f"{group}0", 5, datetime(2020, 1, 1)))
    items = [f"{group}{item}" for group in ("a", "b") for item in range(6)]
    history = History(
        pl.DataFrame(rows, schema=["user_id", "business_id", "stars", "ts"], orient="row"),
        pl.DataFrame({"business_id": items, "metro": ["city"] * len(items)}),
        datetime(2021, 1, 1),
        4,
    )
    model = ALS()
    model.fit(history)
    requests = [
        Request(f"{group}_target", "city", frozenset({f"{group}0"})) for group in ("a", "b")
    ]
    requests.append(Request("cold", "city", frozenset({"a0"})))
    results = model.recommend(requests, 20)
    for group, ranked in zip(("a", "b"), results[:2], strict=True):
        assert ranked[0].startswith(group)
        own = [i for i, item in enumerate(ranked) if item.startswith(group)]
        other = [i for i, item in enumerate(ranked) if not item.startswith(group)]
        assert max(own) < min(other)
        assert f"{group}0" not in ranked
        assert len(ranked) == len(set(ranked)) == 11
    popular = Popular()
    popular.fit(history)
    assert results[2] == popular.recommend([requests[2]], 20)[0]
    assert model.recommend([Request("a_target", "missing", frozenset())], 10) == [[]]


def test_als_no_positives(history):
    model = ALS()
    model.fit(
        replace(history, interactions=history.interactions.with_columns(pl.lit(1).alias("stars")))
    )
    assert model.recommend([Request("u", "city", frozenset({"a"}))], 2) == [["b", "c"]]


def test_bootstrap_over_users(task):
    requests = [*task.requests, Request("second", "city", frozenset({"a"}))]
    task = replace(
        task,
        requests=requests,
        truth={**task.truth, "second": frozenset({"b"})},
        slices={**task.slices, "second": "cold"},
    )
    report = evaluate(task, Popular())
    assert report.overall["recall_at_10"] == 0.75
    assert report.confidence_intervals["recall_at_10"] == (0.5, 1.0)
    assert report.slices["cold"]["recall_at_10"] == 1.0


def test_truth_outside_request_metro(task):
    report = evaluate(replace(task, truth={"u": frozenset({"b", "z"})}), Popular())
    assert report.truth_outside_catalog == 1
    assert report.truth_outside_catalog_share == 0.5
    assert report.users_with_truth_outside_catalog == 1


@pytest.mark.parametrize("ks", [(10,), (5, 10, 20)])
def test_requested_cutoffs(task, ks):
    report = evaluate(task, Popular(), ks=ks)
    assert {key for key in report.overall if key.startswith("recall_at_")} == {
        f"recall_at_{k}" for k in ks
    }
    assert set(report.slices["light"]) == set(report.overall)


@pytest.mark.parametrize("ks", [(), (50,), (0, 10), (-1, 10)])
def test_invalid_cutoffs(task, ks):
    with pytest.raises(ValueError, match="Ranking cutoffs"):
        evaluate(task, Popular(), ks=ks)


def test_result_count_error_limits_users(task):
    class MissingResults(Popular):
        def recommend(self, requests, k):
            return []

    requests = [Request(f"user_{i}", "city", frozenset()) for i in range(12)]
    with pytest.raises(ValueError) as error:
        evaluate(replace(task, requests=requests), MissingResults())
    message = str(error.value)
    assert "12 total users" in message
    for request in requests[:5]:
        assert request.user_id in message
    for request in requests[5:]:
        assert request.user_id not in message


def test_als_reports_cold_and_low_star_fallback(task):
    low_star = pl.DataFrame(
        [("low", "a", 1, datetime(2020, 1, 1))],
        schema=task.history.interactions.schema,
        orient="row",
    )
    history = replace(task.history, interactions=pl.concat([task.history.interactions, low_star]))
    requests = [Request("cold", "city", frozenset()), Request("low", "city", frozenset({"a"}))]
    task = replace(
        task,
        history=history,
        requests=requests,
        truth={request.user_id: frozenset({"b"}) for request in requests},
        slices={"cold": "cold", "low": "light"},
    )
    model = ALS()
    assert evaluate(task, model).fallback_users == 2
    assert model.covers("u")
    assert not model.covers("cold")
    assert not model.covers("low")
    assert model.recommend([], 10) == []
    assert model.last_fallback_count == 0
    model.recommend(requests, 10)
    assert model.last_fallback_count == 2
    assert model.recommend(requests, 0) == [[], []]
    assert model.last_fallback_count == 0
