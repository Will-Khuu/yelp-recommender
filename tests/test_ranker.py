from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from recsys.config import Config
from recsys.data.ingest import ingest
from recsys.eval.run import evaluate, score_lists
from recsys.eval.task import build_task
from recsys.models.popular import Popular
from recsys.models.two_tower import TwoTower
from recsys.ranking import model, pipeline
from recsys.ranking.model import Ranker
from recsys.ranking.pipeline import Stage, rank_lists


@pytest.fixture
def tiny_rounds(monkeypatch):
    monkeypatch.setattr(model, "NUM_BOOST_ROUND", 12)
    monkeypatch.setattr(model, "EARLY_STOPPING_ROUNDS", 3)


def test_ranker_behavior(tiny_rounds):
    rng = np.random.default_rng(0)
    frame = pl.DataFrame(
        {
            "user_id": [f"u{u:03}" for u in range(30) for _ in range(12)],
            "label": [1, 1, *([0] * 10)] * 30,
        }
    ).with_columns((pl.col("label") + pl.Series(rng.normal(0, 0.05, 360))).alias("signal"))
    empty_user = frame.head(12).with_columns(
        pl.lit("zero").alias("user_id"), pl.lit(0, dtype=pl.Int64).alias("label")
    )
    ranker = Ranker(["signal"], {"min_child_weight": 1, "max_depth": 2})
    ranker.fit(pl.concat([frame, empty_user]))
    scores = ranker.score(frame).reshape(30, 12)
    assert np.mean(scores[:, :2].min(axis=1) > scores[:, 2:].max(axis=1)) > 0.8
    np.testing.assert_allclose(ranker.score(frame.reverse()), ranker.score(frame)[::-1])
    other = Ranker(["signal"], {"min_child_weight": 1, "max_depth": 2})
    other.fit(frame)
    np.testing.assert_array_equal(other.score(frame), ranker.score(frame))
    with pytest.raises(ValueError, match="Missing feature"):
        ranker.score(frame.drop("signal"))
    with pytest.raises(ValueError, match="positive labels"):
        ranker.fit(empty_user)


@pytest.fixture
def fixture_cfg(tmp_path):
    cfg = Config(
        "fixture",
        Path(__file__).parent / "fixtures" / "yelp",
        tmp_path,
        tmp_path / "reports",
        ("philadelphia",),
        ("Restaurants", "Food"),
        datetime(2021, 1, 1),
        datetime(2021, 7, 1),
        4,
        ranker_train_start=datetime(2020, 1, 2),
    )
    ingest(cfg)
    return cfg


def test_score_lists_and_ties(fixture_cfg):
    task = build_task(fixture_cfg, "test")
    assert task.requests
    popular = Popular()
    report = evaluate(task, popular)
    direct = score_lists(task, popular.name, popular.recommend(task.requests, 50))
    assert replace(report, fit_seconds=0, recommend_seconds=0) == direct
    rows = [
        (request.user_id, item, pos)
        for request in task.requests
        for item, pos in [("c", 2), ("b", 0), ("a", 1)]
    ]
    frame = pl.DataFrame(rows, schema=["user_id", "business_id", "list_position"], orient="row")
    stage = Stage(task, frame, None)
    assert rank_lists(stage, np.zeros(frame.height), 2) == [["b", "a"] for _ in task.requests]


def test_pipeline_end_to_end(fixture_cfg, tiny_rounds, monkeypatch):
    from recsys.retrieval import default_generator

    def tiny_generator():
        generator = default_generator()
        generator.sources["two_tower"] = TwoTower(dim=4, epochs=0)
        return generator

    monkeypatch.setattr(pipeline, "default_generator", tiny_generator)
    monkeypatch.setattr(pipeline, "GRID", [{"max_depth": 2, "min_child_weight": 1}])
    # Ensure each fixture window has novel candidates and positive training labels.
    businesses = pl.read_parquet(fixture_cfg.data_dir / "businesses.parquet")
    businesses = pl.concat(
        [
            businesses.filter(pl.col("metro") == "philadelphia")
            .head(1)
            .with_columns(pl.lit(f"item{i}").alias("business_id"))
            for i in range(4)
        ]
    )
    businesses.write_parquet(fixture_cfg.data_dir / "businesses.parquet")
    items = businesses["business_id"].to_list()
    rows = [("seed", item, 5, datetime(2019, 1, 1), "train") for item in items]
    for u in range(8):
        for item, ts, split in zip(
            items[:3],
            [datetime(2020, 2, 1), datetime(2021, 2, 1), datetime(2021, 8, 1)],
            ["train", "val", "test"],
            strict=True,
        ):
            rows.append((str(u), item, 5, ts, split))
    pl.DataFrame(
        rows, schema=["user_id", "business_id", "stars", "ts", "split"], orient="row"
    ).write_parquet(fixture_cfg.data_dir / "interactions.parquet")
    val = pipeline.run_val(fixture_cfg)
    pipeline.write_ranker_report(fixture_cfg, "val", val)
    assert len(val.grid) == 1
    assert len(val.ablation) == 4
    assert (fixture_cfg.reports_dir / "ranker_val.md").exists()
    assert (fixture_cfg.data_dir / "ranker.json").exists()
    model_path = fixture_cfg.data_dir / "ranker.json"
    meta_path = fixture_cfg.data_dir / "ranker_meta.json"
    saved_model = model_path.read_bytes()
    saved_meta = meta_path.read_bytes()
    test = pipeline.run_test(fixture_cfg)
    assert model_path.read_bytes() == saved_model
    assert meta_path.read_bytes() == saved_meta
    assert [r.name for r in test.comparison] == ["retrieval_order", "two_tower", "ranker"]
    assert test.stage_sizes["test"]["rows"] > 0
