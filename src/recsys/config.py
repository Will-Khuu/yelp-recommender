import os
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from recsys.data.metros import METRO_CENTERS

Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class Config:
    name: str
    raw_dir: Path
    data_dir: Path
    reports_dir: Path
    metros: tuple[str, ...] | None
    categories: tuple[str, ...]
    val_start: datetime
    test_start: datetime
    positive_min_stars: int
    ranker_train_start: datetime = datetime(2020, 7, 1)


def load_config(path: Path) -> Config:
    raw = os.environ.get("YELP_RAW_DIR")
    if not raw:
        raise SystemExit("YELP_RAW_DIR must name the raw Yelp dataset folder")
    raw_dir = Path(raw).expanduser()
    if not raw_dir.is_dir():
        raise SystemExit(f"YELP_RAW_DIR folder does not exist: {raw_dir}")
    path = path.resolve()
    with path.open("rb") as source:
        values = tomllib.load(source)
    root = next((p for p in path.parents if (p / "pyproject.toml").is_file()), None)
    if root is None:
        raise ValueError(f"No repository root containing pyproject.toml above {path}")
    name = values["name"]
    valid_name = isinstance(name, str) and bool(name) and Path(name).name == name
    if not valid_name or name in {".", ".."}:
        raise ValueError("name must be a non-empty folder name")
    selected = values["metros"]
    if selected == "all":
        metros = None
    elif isinstance(selected, list) and all(isinstance(m, str) for m in selected):
        if not selected:
            raise ValueError("metros must not be empty")
        metros = tuple(selected)
        unknown = set(metros) - METRO_CENTERS.keys()
        if unknown:
            raise ValueError(
                f"Unknown metros {sorted(unknown)}; valid names: {sorted(METRO_CENTERS)}"
            )
    else:
        raise ValueError('metros must be "all" or a list of metro names')
    categories = values["categories"]
    valid_categories = isinstance(categories, list) and all(isinstance(c, str) for c in categories)
    if not valid_categories:
        raise ValueError("categories must be a list of strings")
    if not categories:
        raise ValueError("categories must not be empty")
    val_start = values["val_start"]
    test_start = values["test_start"]
    valid_boundaries = isinstance(val_start, datetime) and isinstance(test_start, datetime)
    if not valid_boundaries:
        raise ValueError("val_start and test_start must be TOML datetimes")
    has_timezone = val_start.tzinfo is not None or test_start.tzinfo is not None
    if has_timezone:
        raise ValueError("split boundaries must be timezone-naive datetimes")
    if val_start >= test_start:
        raise ValueError("val_start must be before test_start")
    ranker_train_start = values.get("ranker_train_start", datetime(2020, 7, 1))
    if not isinstance(ranker_train_start, datetime):
        raise ValueError("ranker_train_start must be a TOML datetime")
    if ranker_train_start.tzinfo is not None:
        raise ValueError("ranker_train_start must be a timezone-naive datetime")
    if ranker_train_start >= val_start:
        raise ValueError("ranker_train_start must be before val_start")
    positive_min_stars = values["positive_min_stars"]
    valid_threshold = type(positive_min_stars) is int and positive_min_stars in range(1, 6)
    if not valid_threshold:
        raise ValueError("positive_min_stars must be an integer from 1 to 5")
    return Config(
        ranker_train_start=ranker_train_start,
        name=name,
        raw_dir=raw_dir,
        data_dir=root / "data" / name,
        reports_dir=root / "reports" / name,
        metros=metros,
        categories=tuple(categories),
        val_start=val_start,
        test_start=test_start,
        positive_min_stars=positive_min_stars,
    )
