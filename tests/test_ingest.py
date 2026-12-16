import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from recsys.config import Config
from recsys.data.ingest import (
    BUSINESS_COLUMNS,
    CHECKIN_COLUMNS,
    INTERACTION_COLUMNS,
    TIP_COLUMNS,
    USER_COLUMNS,
    ingest,
)
from recsys.data.metros import assign_metro
from recsys.data.stats import write_stats

FIXTURES = Path(__file__).parent / "fixtures" / "yelp"
COLUMNS = {
    "businesses": BUSINESS_COLUMNS,
    "interactions": INTERACTION_COLUMNS,
    "users": USER_COLUMNS,
    "tips": TIP_COLUMNS,
    "checkins": CHECKIN_COLUMNS,
}


@pytest.fixture
def cfg(tmp_path):
    return Config(
        name="synthetic",
        raw_dir=FIXTURES,
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        metros=("philadelphia",),
        categories=("Restaurants", "Food"),
        val_start=datetime(2021, 1, 1),
        test_start=datetime(2021, 7, 1),
        positive_min_stars=4,
    )


def read(cfg, name):
    return pl.read_parquet(cfg.data_dir / f"{name}.parquet")


def test_filters_and_all_metros(cfg):
    ingest(cfg)
    assert set(read(cfg, "businesses")["business_id"]) == {"p1", "p2"}
    for name in ("interactions", "tips", "checkins"):
        assert set(read(cfg, name)["business_id"]) == {"p1", "p2"}
    assert read(cfg, "tips").height == 2
    assert read(cfg, "checkins").height == 4
    assert set(read(cfg, "checkins")["ts"]) == {datetime(2020, 1, 1, 9), datetime(2021, 7, 1, 10)}
    ingest(replace(cfg, metros=None))
    assert set(read(cfg, "businesses")["business_id"]) == {"p1", "p2", "t1", "t2"}


def test_sql_matches_reference(cfg):
    cfg = replace(cfg, metros=None, categories=("Restaurants", "Food", "Shopping"))
    ingest(cfg)
    actual = dict(read(cfg, "businesses").select("business_id", "metro").iter_rows())
    for line in (FIXTURES / "yelp_academic_dataset_business.json").read_text().splitlines():
        row = json.loads(line)
        assert actual.get(row["business_id"]) == assign_metro(row["latitude"], row["longitude"])


def test_schemas_and_snapshot_exclusion(cfg):
    ingest(cfg)
    forbidden = {
        "review_count",
        "is_open",
        "hours",
        "average_stars",
        "useful",
        "funny",
        "cool",
        "fans",
        "friends",
    }
    for name, columns in COLUMNS.items():
        frame = read(cfg, name)
        assert frame.columns == columns
        assert not forbidden.intersection(frame.columns)
        assert not any(
            column.startswith("compliment_") for column in frame.columns if name != "tips"
        )
    assert "stars" not in read(cfg, "businesses").columns
    assert read(cfg, "interactions").schema["stars"] == pl.Int8
    assert read(cfg, "interactions").schema["ts"] == pl.Datetime("us")
    assert read(cfg, "users").schema["elite_years"] == pl.List(pl.Int16)
    business = read(cfg, "businesses").filter(pl.col("business_id") == "p1").row(0, named=True)
    assert business["categories"] == ["Restaurants", "Food"]
    assert json.loads(business["attributes"]) == {"OutdoorSeating": "True"}
    assert read(cfg, "businesses").filter(pl.col("business_id") == "p2")["attributes"][0] is None


def test_splits_duplicates_and_elite(cfg):
    ingest(cfg)
    interactions = read(cfg, "interactions")
    assert interactions.height == 16
    assert interactions.filter(pl.col("ts") == cfg.val_start)["split"].to_list() == ["val"]
    assert interactions.filter(pl.col("ts") == cfg.test_start)["split"].to_list() == ["test"]
    for row in interactions.iter_rows(named=True):
        expected = (
            "train"
            if row["ts"] < cfg.val_start
            else ("val" if row["ts"] < cfg.test_start else "test")
        )
        assert row["split"] == expected
    elite = dict(read(cfg, "users").select("user_id", "elite_years").iter_rows())
    assert elite == {"u1": [2018, 2019, 2020], "u2": [], "u3": [], "u4": [2021]}


def test_idempotence(cfg):
    ingest(cfg)
    before = {name: read(cfg, name) for name in COLUMNS}
    ingest(cfg)
    for name, frame in before.items():
        assert_frame_equal(frame.sort(frame.columns), read(cfg, name).sort(frame.columns))
    assert not list(cfg.data_dir.glob("*.tmp"))


def test_stats(cfg):
    ingest(cfg)
    path = write_stats(cfg)
    assert path == cfg.reports_dir / "data_stats.md"
    report = path.read_text()
    assert "Share of test users with zero train reviews: 0.666667" in report
    assert "Share of test reviews whose business has zero train reviews: 0.666667" in report
    assert "| train | 6 | 2 | 1 | 0.666667 |" in report
    assert "| val | 4 | 2 | 1 | 0.500000 |" in report
    assert "| test | 6 | 3 | 2 | 0.666667 |" in report
    assert "| interactions | 16 |" in report


def test_stats_rejects_empty_split(cfg):
    cfg = replace(cfg, val_start=datetime(2030, 1, 1), test_start=datetime(2031, 1, 1))
    ingest(cfg)
    with pytest.raises(ValueError, match="^split val is empty$"):
        write_stats(cfg)


def test_stats_rejects_boundary_violation(cfg):
    ingest(cfg)
    path = str(cfg.data_dir / "interactions.parquet")
    with duckdb.connect() as db:
        db.read_parquet(path).create("broken")
        db.execute("UPDATE broken SET ts = ? WHERE split = 'train'", [cfg.val_start])
        db.table("broken").write_parquet(path)
    with pytest.raises(ValueError, match="Train timestamps"):
        write_stats(cfg)


def test_cli_ingest_writes_stats(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    config = tmp_path / "fixture.toml"
    config.write_text(
        'name = "fixture"\n'
        'metros = ["philadelphia"]\n'
        'categories = ["Restaurants", "Food"]\n'
        "val_start = 2021-01-01T00:00:00\n"
        "test_start = 2021-07-01T00:00:00\n"
        "positive_min_stars = 4\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "recsys", "ingest", "--config", str(config)],
        env={**os.environ, "YELP_RAW_DIR": str(FIXTURES)},
        capture_output=True,
        text=True,
        check=True,
    )
    report = tmp_path / "reports" / "fixture" / "data_stats.md"
    assert str(report) in result.stdout
    assert "| interactions | 16 |" in report.read_text()
