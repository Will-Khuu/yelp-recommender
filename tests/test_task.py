from dataclasses import replace
from datetime import datetime

import polars as pl
import pytest

from recsys.config import Config
from recsys.eval.task import build_task
from recsys.models.base import History


@pytest.fixture
def cfg(tmp_path):
    cfg = Config(
        name="synthetic",
        raw_dir=tmp_path,
        data_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        metros=None,
        categories=("Food",),
        val_start=datetime(2021, 1, 1),
        test_start=datetime(2021, 7, 1),
        positive_min_stars=4,
    )
    businesses = pl.DataFrame(
        {"business_id": ["a", "b", "new"], "metro": ["alpha", "beta", "beta"]}
    )
    businesses.write_parquet(tmp_path / "businesses.parquet")
    rows = []
    for user, count in [("one", 1), ("four", 4), ("five", 5), ("repeat", 1)]:
        rows.extend([(user, "a", 2, datetime(2020, 1, 1), "train")] * count)
        rows.append((user, "a" if user == "repeat" else "b", 5, cfg.val_start, "val"))
    rows.extend(
        [
            ("seed", "b", 5, datetime(2020, 1, 1), "train"),
            ("cold", "new", 2, cfg.val_start, "val"),
            ("cold", "a", 5, datetime(2021, 2, 1), "val"),
            ("cold", "new", 5, datetime(2021, 3, 1), "val"),
            ("one", "new", 5, cfg.test_start, "test"),
            ("tie", "a", 5, datetime(2020, 1, 1), "train"),
            ("tie", "b", 5, datetime(2020, 1, 1), "train"),
            ("tie", "new", 5, cfg.val_start, "val"),
        ]
    )
    pl.DataFrame(
        rows, schema=["user_id", "business_id", "stars", "ts", "split"], orient="row"
    ).write_parquet(tmp_path / "interactions.parquet")
    return cfg


def test_task_protocol(cfg):
    task = build_task(cfg, "val")
    assert task.history.interactions["ts"].max() < cfg.val_start
    assert task.history.interactions.columns == ["user_id", "business_id", "stars", "ts"]
    assert [r.user_id for r in task.requests] == sorted(task.truth)
    requests = {request.user_id: request for request in task.requests}
    assert "repeat" not in requests
    assert requests["cold"].metro == "beta"
    assert requests["tie"].metro == "alpha"
    assert requests["one"].exclude == frozenset({"a"})
    assert task.slices == {
        "cold": "cold",
        "one": "light",
        "four": "light",
        "five": "warm",
        "tie": "light",
    }
    assert task.truth["cold"] == frozenset({"a", "new"})
    assert "new" not in task.catalog_by_metro["beta"]
    assert set(task.history.businesses["business_id"]) == {"a", "b"}


def test_test_history_includes_val(cfg):
    task = build_task(cfg, "test")
    assert task.history.interactions["ts"].max() == datetime(2021, 3, 1)
    assert task.truth == {"one": frozenset({"new"})}
    assert "new" in task.catalog_by_metro["beta"]


@pytest.mark.parametrize("timestamp", [datetime(2021, 1, 1), datetime(2021, 1, 2)])
def test_history_leakage_guard(cfg, timestamp):
    task = build_task(cfg, "val")
    leaked = task.history.interactions.with_columns(pl.lit(timestamp).alias("ts"))
    with pytest.raises(ValueError, match="History contains interactions at or after split_start"):
        replace(task.history, interactions=leaked)


def test_empty_history(cfg):
    task = build_task(replace(cfg, val_start=datetime(2019, 1, 1)), "val")
    assert task.history.interactions.is_empty()
    assert set(task.slices.values()) == {"cold"}
    assert task.catalog_by_metro == {}


def test_missing_business(cfg):
    path = cfg.data_dir / "businesses.parquet"
    pl.read_parquet(path).filter(pl.col("business_id") != "new").write_parquet(path)
    with pytest.raises(ValueError, match="missing from businesses"):
        build_task(cfg, "val")


def test_empty_history_constructor(cfg):
    frame = pl.DataFrame(
        schema={"user_id": pl.String, "business_id": pl.String, "stars": pl.Int8, "ts": pl.Datetime}
    )
    history = History(frame, pl.read_parquet(cfg.data_dir / "businesses.parquet"), cfg.val_start, 4)
    assert history.interactions.is_empty()


def test_val_matches_split_column(cfg):
    from polars.testing import assert_frame_equal

    from recsys.eval.task import build_window_task

    task = build_task(cfg, "val")
    old = pl.read_parquet(cfg.data_dir / "interactions.parquet")
    old_labels = old.filter(pl.col("split") == "val")
    old_past = old.filter(pl.col("ts") < cfg.val_start).drop("split")
    seen = old_past.select("user_id", "business_id").unique()
    novel = old_labels.filter(pl.col("stars") >= cfg.positive_min_stars).join(
        seen, on=["user_id", "business_id"], how="anti"
    )
    truth = {
        user: frozenset(items)
        for user, items in novel.group_by("user_id").agg("business_id").iter_rows()
    }
    assert task.truth == truth
    assert_frame_equal(task.history.interactions, old_past)
    window = build_window_task(cfg, "val", cfg.val_start, cfg.test_start)
    assert task.requests == window.requests
    assert task.slices == window.slices
    assert task.catalog_by_metro == window.catalog_by_metro


def test_ranker_window(cfg):
    cfg = replace(cfg, ranker_train_start=datetime(2020, 1, 1))
    task = build_task(cfg, "ranker_train")
    assert task.history.interactions.is_empty()
    assert task.truth["seed"] == frozenset({"b"})
    assert "cold" not in task.truth
