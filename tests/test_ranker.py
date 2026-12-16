import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from recsys.eval.run import evaluate, score_lists
from recsys.eval.task import build_task
from recsys.models.popular import Popular
from recsys.ranking import pipeline
from recsys.ranking.model import Ranker
from recsys.ranking.pipeline import Stage, rank_lists


def test_ranker_behavior(tiny_rounds, tmp_path):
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
    assert ranker.booster.best_iteration >= 0
    ranker.save(tmp_path / "ranker")
    loaded = Ranker.load(tmp_path / "ranker")
    np.testing.assert_array_equal(loaded.score(frame), ranker.score(frame))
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


def test_pipeline_end_to_end(trained_cfg):
    fixture_cfg = trained_cfg
    val_data = json.loads((fixture_cfg.reports_dir / "ranker_val.json").read_text())
    assert len(val_data["grid"]) == 1
    assert len(val_data["ablation"]) == 4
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
