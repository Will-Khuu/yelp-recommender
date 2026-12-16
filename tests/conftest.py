import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from recsys.config import Config
from recsys.data.ingest import ingest
from recsys.models.two_tower import TwoTower
from recsys.ranking import model, pipeline
from recsys.serving import bundle


@pytest.fixture
def tiny_rounds(monkeypatch):
    monkeypatch.setattr(model, "NUM_BOOST_ROUND", 12)
    monkeypatch.setattr(model, "EARLY_STOPPING_ROUNDS", 3)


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


@pytest.fixture
def trained_cfg(fixture_cfg, tiny_rounds, monkeypatch):
    from recsys.retrieval import default_generator

    def tiny_generator():
        generator = default_generator()
        generator.sources["two_tower"] = TwoTower(dim=4, epochs=0)
        return generator

    monkeypatch.setattr(pipeline, "default_generator", tiny_generator)
    monkeypatch.setattr(bundle, "default_generator", tiny_generator)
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
    return fixture_cfg
