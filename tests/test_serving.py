import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from recsys.eval.task import build_task
from recsys.models.als import ALS
from recsys.models.popular import Popular, RecentPopular
from recsys.models.two_tower import TwoTower
from recsys.ranking.features import FeatureStore, candidate_pairs, load_feature_inputs
from recsys.ranking.model import Ranker, ranker_dir
from recsys.ranking.pipeline import build_stage, rank_lists, run_test, write_ranker_report
from recsys.retrieval import CandidateGenerator, default_generator
from recsys.serving.app import app_from_env, create_app
from recsys.serving.bundle import BundleError, build_bundle, load_bundle


@pytest.mark.parametrize("model", [Popular(), RecentPopular(), ALS(), TwoTower(dim=4, epochs=1)])
def test_model_roundtrip(trained_cfg, tmp_path, model):
    task = build_task(trained_cfg, "val")
    assert task.requests
    model.fit(task.history)
    path = tmp_path / model.name
    model.save(path)
    loaded = type(model).load(path)
    results = model.recommend(task.requests, 10)
    assert all(results)
    assert loaded.recommend(task.requests, 10) == results
    if hasattr(model, "covers"):
        for request in task.requests:
            assert loaded.covers(request.user_id) == model.covers(request.user_id)
        assert loaded.covers("unknown") == model.covers("unknown")


def test_generator_and_features_roundtrip(trained_cfg, tmp_path):
    task = build_task(trained_cfg, "val")
    assert task.requests
    generator = default_generator()
    generator.sources["two_tower"] = TwoTower(dim=4, epochs=1)
    generator.fit(task.history)
    generator.save(tmp_path / "generator")
    loaded = CandidateGenerator.load(tmp_path / "generator")
    candidates = generator.generate(task.requests)
    assert all(candidates)
    assert loaded.generate(task.requests) == candidates
    pairs = candidate_pairs(task.requests, candidates, task.truth)
    store = FeatureStore.build(task.history, load_feature_inputs(trained_cfg))
    store.save(tmp_path / "features")
    restored = FeatureStore.load(tmp_path / "features")
    features = store.features(pairs, generator)
    assert not features.is_empty()
    assert restored.features(pairs, loaded).equals(features)


def test_batch_invariance(trained_cfg):
    task = build_task(trained_cfg, "val")
    assert task.requests
    tower = TwoTower(dim=8, epochs=1)
    tower.fit(task.history)
    users = [request.user_id for request in task.requests]
    vectors = tower.user_vectors(users)
    for row, user in enumerate(users):
        np.testing.assert_array_equal(vectors[row], tower.user_vectors([user])[0])
    als = ALS()
    als.fit(task.history)
    results = als.recommend(task.requests, 3)
    assert all(results)
    assert results == [als.recommend([request], 3)[0] for request in task.requests]


@pytest.mark.parametrize("split", ("val", "test"))
def test_api_matches_offline(trained_cfg, tmp_path, split):
    if split == "test":
        report = run_test(trained_cfg)
        write_ranker_report(trained_cfg, "test", report)
    path = tmp_path / "bundle"
    build_bundle(trained_cfg, path, split)
    bundle = load_bundle(path)
    client = TestClient(create_app(bundle))
    task = build_task(trained_cfg, split)
    assert bundle.manifest["split"] == split
    assert bundle.manifest["cutoff"] == task.history.split_start.isoformat()
    report = json.loads((trained_cfg.reports_dir / f"ranker_{split}.json").read_text())
    metrics = next(entry["overall"] for entry in report["comparison"] if entry["name"] == "ranker")
    assert bundle.manifest["metrics"] == metrics
    assert "val_metrics" not in bundle.manifest
    stage = build_stage(trained_cfg, task, load_feature_inputs(trained_cfg), sample_negatives=None)
    assert task.requests
    scores = Ranker.load(ranker_dir(trained_cfg, split)).score(stage.frame)
    offline = rank_lists(stage.frame, task.requests, scores, 10)
    offline_scores = dict(
        zip(stage.frame.select("user_id", "business_id").iter_rows(), scores, strict=True)
    )
    for request, expected in zip(task.requests, offline, strict=True):
        pairs = candidate_pairs([request], [bundle.generator.generate([request])[0]])
        features = bundle.store.features(pairs, bundle.generator)
        expected_features = stage.frame.filter(pl.col("user_id") == request.user_id).drop("label")
        assert features.equals(expected_features)
        response = client.get(
            "/recommend", params={"user_id": request.user_id, "metro": request.metro}
        )
        assert response.status_code == 200
        body = response.json()
        ids = [item["business_id"] for item in body["items"]]
        assert ids == expected
        assert body["items"]
        for item in body["items"]:
            assert item["score"] == float(offline_scores[request.user_id, item["business_id"]])
        assert not set(ids) & request.exclude
        assert body["cold"] is False
        assert body["bundle"] == {key: bundle.manifest[key] for key in ("cutoff", "git_commit")}
        assert set(body["timings_ms"]) == {"retrieval", "features", "ranking", "total"}
    cold = client.get("/recommend", params={"user_id": "unknown"})
    assert cold.status_code == 200
    assert cold.json()["cold"] is True
    assert cold.json()["items"]
    assert all(item["sources"] == ["recent_popular"] for item in cold.json()["items"])
    assert (
        client.get("/recommend", params={"user_id": "unknown", "metro": "unknown"}).status_code
        == 422
    )
    assert client.get("/recommend", params={"user_id": "unknown", "k": 0}).status_code == 422
    assert client.get("/recommend", params={"user_id": "", "k": 10}).status_code == 422
    assert client.get("/recommend", params={"user_id": "unknown", "k": 101}).status_code == 422
    assert client.get("/recommend").status_code == 422
    no_default = TestClient(create_app(replace(bundle, default_metro=None)))
    assert no_default.get("/recommend", params={"user_id": "unknown"}).status_code == 422
    user = task.requests[0].user_id
    home = no_default.get("/recommend", params={"user_id": user})
    assert home.status_code == 200
    assert home.json()["metro"] == bundle.home_metros[user]
    assert client.get("/healthz").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/metadata").json() == json.loads((path / "manifest.json").read_text())
    assert client.get("/recommend", params={"user_id": "seed"}).json()["items"] == []


def test_bundle_files_and_rebuild(trained_cfg, tmp_path):
    path = tmp_path / "bundle"
    with pytest.raises(BundleError, match="make bundle"):
        load_bundle(path)
    build_bundle(trained_cfg, path)
    (path / "ranker" / "ranker.json").unlink()
    (path / "home_metros.parquet").unlink()
    with pytest.raises(BundleError) as error:
        load_bundle(path)
    assert "ranker/ranker.json" in str(error.value)
    assert "home_metros.parquet" in str(error.value)
    build_bundle(trained_cfg, path)
    assert not path.with_name(path.name + ".tmp").exists()
    assert load_bundle(path).manifest["name"] == trained_cfg.name
    with pytest.raises(BundleError, match="SPLIT=test"):
        build_bundle(trained_cfg, path, "test")
    (ranker_dir(trained_cfg, "val") / "ranker.json").unlink()
    with pytest.raises(BundleError, match="ranker.json.*make rank"):
        build_bundle(trained_cfg, path)


def test_missing_bundle_env(monkeypatch):
    monkeypatch.delenv("RECSYS_BUNDLE", raising=False)
    with pytest.raises(BundleError, match="RECSYS_BUNDLE"):
        app_from_env()


def test_all_metros_bundle(trained_cfg, tmp_path):
    path = tmp_path / "bundle"
    build_bundle(replace(trained_cfg, metros=None), path)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["default_metro"] is None
