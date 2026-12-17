import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from recsys.config import Config
from recsys.eval.task import build_task, home_metros
from recsys.ranking.features import FeatureStore, load_feature_inputs
from recsys.ranking.model import Ranker, RankSplit, ranker_dir
from recsys.retrieval import CandidateGenerator, default_generator


class BundleError(Exception):
    pass


@dataclass(frozen=True)
class Bundle:
    manifest: dict
    generator: CandidateGenerator
    store: FeatureStore
    ranker: Ranker
    names: dict[str, str]
    metros: frozenset[str]
    home_metros: dict[str, str]
    default_metro: str | None


def _git_commit() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError) as error:
        logging.warning("Could not read git revision: %s", error)
        return "unknown"


def build_bundle(cfg: Config, out: Path, split: RankSplit = "val") -> None:
    required = [
        ranker_dir(cfg, split) / "ranker.json",
        ranker_dir(cfg, split) / "ranker_meta.json",
        cfg.reports_dir / f"ranker_{split}.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise BundleError(
            f"Missing files: {', '.join(missing)}; run `make rank SPLIT={split}` first"
        )
    report = json.loads((cfg.reports_dir / f"ranker_{split}.json").read_text())
    ranker_entry = next(
        (entry for entry in report["comparison"] if entry["name"] == "ranker"), None
    )
    if ranker_entry is None:
        raise BundleError(
            f"ranker_{split}.json has no ranker entry; run `make rank SPLIT={split}` first"
        )
    metrics = ranker_entry["overall"]
    task = build_task(cfg, split)
    history = task.history
    generator = default_generator()
    generator.fit(history)
    store = FeatureStore.build(history, load_feature_inputs(cfg))
    ranker = Ranker.load(ranker_dir(cfg, split))
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    generator.save(tmp / "generator")
    store.save(tmp / "features")
    ranker.save(tmp / "ranker")
    names = pl.read_parquet(cfg.data_dir / "businesses.parquet").select("business_id", "name")
    history.businesses.select("business_id", "metro").join(names, on="business_id").select(
        "business_id", "name", "metro"
    ).write_parquet(tmp / "businesses.parquet")
    pl.DataFrame(
        list(home_metros(history.interactions, history.businesses).items()),
        schema={"user_id": pl.String, "metro": pl.String},
        orient="row",
    ).write_parquet(tmp / "home_metros.parquet")
    manifest = {
        "name": cfg.name,
        "cutoff": history.split_start.isoformat(),
        "split": split,
        "metros": sorted(history.businesses["metro"].unique()),
        "default_metro": cfg.metros[0] if cfg.metros is not None and len(cfg.metros) == 1 else None,
        "positive_min_stars": history.positive_min_stars,
        "features": ranker.features,
        "ranker_params": ranker.params,
        "metrics": metrics,
        "git_commit": _git_commit(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)


def load_bundle(path: Path) -> Bundle:
    if not (path / "manifest.json").is_file():
        raise BundleError(f"No bundle at {path}; run `make bundle` first")
    required = [
        "generator/generator.json",
        "features/meta.json",
        "ranker/ranker.json",
        "ranker/ranker_meta.json",
        "businesses.parquet",
        "home_metros.parquet",
    ]
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise BundleError(f"Missing bundle entries: {', '.join(missing)}")
    manifest = json.loads((path / "manifest.json").read_text())
    businesses = pl.read_parquet(path / "businesses.parquet")
    return Bundle(
        manifest,
        CandidateGenerator.load(path / "generator"),
        FeatureStore.load(path / "features"),
        Ranker.load(path / "ranker"),
        dict(businesses.select("business_id", "name").iter_rows()),
        frozenset(businesses["metro"]),
        dict(pl.read_parquet(path / "home_metros.parquet").iter_rows()),
        manifest["default_metro"],
    )
