from pathlib import Path

import pytest

from recsys.config import load_config
from recsys.data.metros import METRO_CENTERS

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "yelp"


@pytest.fixture
def config_path(tmp_path, monkeypatch):
    monkeypatch.setenv("YELP_RAW_DIR", str(FIXTURES))
    (tmp_path / "pyproject.toml").touch()
    path = tmp_path / "configs" / "test.toml"
    path.parent.mkdir()
    path.write_text((ROOT / "configs" / "philadelphia.toml").read_text())
    return path


def test_load_config(config_path):
    cfg = load_config(config_path)
    assert cfg.raw_dir == FIXTURES
    assert cfg.metros == ("philadelphia",)
    assert cfg.categories == ("Restaurants", "Food")
    assert cfg.data_dir == config_path.parents[1] / "data" / "philadelphia"
    assert cfg.reports_dir == config_path.parents[1] / "reports" / "philadelphia"


def test_all_metros(monkeypatch):
    monkeypatch.setenv("YELP_RAW_DIR", str(FIXTURES))
    assert load_config(ROOT / "configs" / "all.toml").metros is None


def test_unknown_metro(config_path):
    config_path.write_text(config_path.read_text().replace('["philadelphia"]', '["unknown"]'))
    with pytest.raises(ValueError, match="valid names") as error:
        load_config(config_path)
    assert all(name in str(error.value) for name in METRO_CENTERS)


def test_empty_metros(config_path):
    config_path.write_text(config_path.read_text().replace('["philadelphia"]', "[]"))
    with pytest.raises(ValueError, match="^metros must not be empty$"):
        load_config(config_path)


def test_empty_categories(config_path):
    config_path.write_text(config_path.read_text().replace('["Restaurants", "Food"]', "[]"))
    with pytest.raises(ValueError, match="^categories must not be empty$"):
        load_config(config_path)


@pytest.mark.parametrize("boundary", ["2021-01-01", "2020-01-01"])
def test_invalid_boundaries(config_path, boundary):
    config_path.write_text(config_path.read_text().replace("2021-07-01", boundary))
    with pytest.raises(ValueError, match="val_start must be before test_start"):
        load_config(config_path)


def test_missing_raw_dir(monkeypatch):
    monkeypatch.delenv("YELP_RAW_DIR", raising=False)
    with pytest.raises(SystemExit, match="YELP_RAW_DIR"):
        load_config(ROOT / "configs" / "philadelphia.toml")


def test_nonexistent_raw_dir(config_path, monkeypatch, tmp_path):
    monkeypatch.setenv("YELP_RAW_DIR", str(tmp_path / "missing"))
    with pytest.raises(SystemExit, match="YELP_RAW_DIR"):
        load_config(config_path)


@pytest.mark.parametrize("value", ["2021-01-01T00:00:00", "2020-07-01T00:00:00Z", '"bad"'])
def test_invalid_ranker_boundary(config_path, value):
    config_path.write_text(config_path.read_text().replace("2020-07-01T00:00:00", value))
    with pytest.raises(ValueError, match="ranker_train_start"):
        load_config(config_path)
