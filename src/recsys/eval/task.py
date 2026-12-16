from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import polars as pl

from recsys.config import Config
from recsys.models.base import History, Request

TaskName = Literal["ranker_train", "val", "test"]


@dataclass(frozen=True)
class EvalTask:
    split: TaskName
    history: History
    requests: list[Request]
    truth: dict[str, frozenset[str]]
    slices: dict[str, Literal["cold", "light", "warm"]]
    catalog_by_metro: dict[str, frozenset[str]]


def build_task(cfg: Config, split: TaskName) -> EvalTask:
    windows = {
        "ranker_train": (cfg.ranker_train_start, cfg.val_start),
        "val": (cfg.val_start, cfg.test_start),
        "test": (cfg.test_start, None),
    }
    if split not in windows:
        raise ValueError(f"Invalid evaluation split: {split}")
    return build_window_task(cfg, split, *windows[split])


def build_window_task(
    cfg: Config, name: TaskName, start: datetime, end: datetime | None
) -> EvalTask:
    interactions = pl.read_parquet(cfg.data_dir / "interactions.parquet").select(
        "user_id", "business_id", "stars", "ts", "split"
    )
    businesses = pl.read_parquet(cfg.data_dir / "businesses.parquet")
    for frame, columns in (
        (interactions, interactions.columns),
        (businesses, ["business_id", "metro"]),
    ):
        if any(frame[column].null_count() for column in columns):
            raise ValueError("Evaluation input contains null keys, ratings, timestamps or metros")
    if businesses["business_id"].n_unique() != businesses.height:
        raise ValueError("Duplicate business_id in businesses")
    unknown = interactions.join(businesses.select("business_id"), on="business_id", how="anti")
    if not unknown.is_empty():
        raise ValueError("Interaction business_id missing from businesses")
    split_start = start
    past = interactions.filter(pl.col("ts") < split_start).drop("split")
    catalog = businesses.join(past.select("business_id").unique(), on="business_id", how="semi")
    history = History(past, catalog, split_start, cfg.positive_min_stars)
    evaluation = interactions.filter(pl.col("ts") >= start)
    if end is not None:
        evaluation = evaluation.filter(pl.col("ts") < end)
    seen = past.select("user_id", "business_id").unique()
    positives = evaluation.filter(pl.col("stars") >= cfg.positive_min_stars)
    novel = positives.join(seen, on=["user_id", "business_id"], how="anti")
    truth = {
        user: frozenset(items)
        for user, items in novel.group_by("user_id").agg(pl.col("business_id").unique()).iter_rows()
    }
    excludes = {
        user: frozenset(items)
        for user, items in seen.group_by("user_id").agg("business_id").iter_rows()
    }
    counts = dict(past.group_by("user_id").len().iter_rows())
    metros = home_metros(past, businesses)
    earliest = dict(
        evaluation.join(businesses.select("business_id", "metro"), on="business_id")
        .sort(["ts", "metro", "business_id"])
        .unique("user_id", keep="first", maintain_order=True)
        .select("user_id", "metro")
        .iter_rows()
    )
    requests = [
        Request(user, metros.get(user, earliest[user]), excludes.get(user, frozenset()))
        for user in sorted(truth)
    ]
    slices = {}
    for request in requests:
        count = counts.get(request.user_id, 0)
        slices[request.user_id] = "cold" if count == 0 else ("light" if count < 5 else "warm")
    catalog_by_metro = {
        metro: frozenset(items)
        for metro, items in catalog.group_by("metro").agg("business_id").iter_rows()
    }
    return EvalTask(name, history, requests, truth, slices, catalog_by_metro)


def home_metros(past: pl.DataFrame, businesses: pl.DataFrame) -> dict[str, str]:
    located = past.join(businesses.select("business_id", "metro"), on="business_id")
    return dict(
        located.group_by("user_id", "metro")
        .len()
        .sort(["user_id", "len", "metro"], descending=[False, True, False])
        .unique("user_id", keep="first", maintain_order=True)
        .select("user_id", "metro")
        .iter_rows()
    )
