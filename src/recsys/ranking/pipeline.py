import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import polars as pl

from recsys.config import Config
from recsys.eval.run import ModelReport, score_lists
from recsys.eval.task import EvalTask, build_task
from recsys.models.base import Request
from recsys.ranking.features import (
    FEATURE_GROUPS,
    FeatureInputs,
    FeatureStore,
    candidate_pairs,
    load_feature_inputs,
)
from recsys.ranking.model import Ranker, RankSplit, ranker_dir
from recsys.ranking.model import sample_negatives as _sample
from recsys.retrieval import CandidateGenerator, default_generator

CHUNK_USERS = 10_000

GRID = [
    {"max_depth": depth, "min_child_weight": weight} for depth in (4, 6, 8) for weight in (10, 50)
]


@dataclass(frozen=True)
class Stage:
    task: EvalTask
    frame: pl.DataFrame
    generator: CandidateGenerator


@dataclass(frozen=True)
class RankerReport:
    comparison: list[ModelReport]
    grid: list[dict]
    ablation: dict[str, ModelReport]
    feature_importance: dict[str, float]
    stage_sizes: dict[str, dict]
    chosen_params: dict
    features: list[str]


@dataclass(frozen=True)
class EvalStage:
    task: EvalTask
    generator: CandidateGenerator
    store: FeatureStore


@dataclass(frozen=True)
class EvalLists:
    lists: dict[str, list[list[str]]]
    seconds: dict[str, float]
    rows: int
    positives: int


def build_stage(
    cfg: Config,
    task: EvalTask,
    inputs: FeatureInputs,
    *,
    sample_negatives: int | None,
    chunk_users: int = CHUNK_USERS,
) -> Stage:
    generator = default_generator()
    generator.fit(task.history)
    store = FeatureStore.build(task.history, inputs)
    rng = np.random.default_rng(0)
    frames = []
    total = (len(task.requests) + chunk_users - 1) // chunk_users
    for start in range(0, len(task.requests), chunk_users):
        print(f"{task.split} chunk {start // chunk_users + 1}/{total}", flush=True)
        chunk = task.requests[start : start + chunk_users]
        candidates = generator.generate(chunk)
        pairs = candidate_pairs(chunk, candidates, task.truth)
        del candidates
        if sample_negatives is not None:
            pairs = _sample(pairs, sample_negatives, rng)
        frames.append(store.features(pairs, generator))
    if not frames:
        frames.append(store.features(candidate_pairs([], [], task.truth), generator))
    return Stage(task, pl.concat(frames), generator)


def build_eval_stage(task: EvalTask, inputs: FeatureInputs) -> EvalStage:
    generator = default_generator()
    generator.fit(task.history)
    return EvalStage(task, generator, FeatureStore.build(task.history, inputs))


def rank_lists(
    frame: pl.DataFrame, requests: Sequence[Request], scores: np.ndarray, k: int
) -> list[list[str]]:
    ranked = (
        frame.with_columns(pl.Series("score", scores))
        .sort(["user_id", "score", "list_position"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("business_id").head(k))
    )
    lists = dict(ranked.iter_rows())
    return [lists.get(request.user_id, []) for request in requests]


def rank_eval(
    stage: EvalStage,
    rankers: Mapping[str, Ranker],
    k: int,
    chunk_users: int = CHUNK_USERS,
) -> EvalLists:
    lists = {name: [] for name in (*rankers, "retrieval_order")}
    seconds = dict.fromkeys(rankers, 0.0)
    rows, positives = 0, 0
    task = stage.task
    total = (len(task.requests) + chunk_users - 1) // chunk_users
    for start in range(0, len(task.requests), chunk_users):
        print(f"{task.split} chunk {start // chunk_users + 1}/{total}", flush=True)
        chunk = task.requests[start : start + chunk_users]
        candidates = stage.generator.generate(chunk)
        pairs = candidate_pairs(chunk, candidates, task.truth)
        del candidates
        frame = stage.store.features(pairs, stage.generator)
        del pairs
        rows += frame.height
        positives += int(frame["label"].sum())
        for name, ranker in rankers.items():
            score_start = perf_counter()
            lists[name].extend(rank_lists(frame, chunk, ranker.score(frame), k))
            seconds[name] += perf_counter() - score_start
        lists["retrieval_order"].extend(
            rank_lists(frame, chunk, -frame["list_position"].to_numpy(), k)
        )
        del frame
    return EvalLists(lists, seconds, rows, positives)


def _sizes(stage, seconds):
    return {
        "users": len(stage.task.requests),
        "rows": stage.frame.height,
        "positives": int(stage.frame["label"].sum()),
        "seconds": seconds,
    }


def _fit(train, features, params):
    ranker = Ranker(features, params)
    start = perf_counter()
    ranker.fit(train.frame)
    return ranker, perf_counter() - start


def _save(cfg: Config, split: RankSplit, winner: Ranker) -> None:
    winner.save(ranker_dir(cfg, split))


def _finish(evaluation, retrieval_lists, winner, report, grid, ablation, sizes):
    task = evaluation.task
    retrieval = score_lists(task, "retrieval_order", retrieval_lists)
    start = perf_counter()
    tower = evaluation.generator.sources["two_tower"]
    lists = tower.recommend(task.requests, 50)
    tower_report = score_lists(
        task,
        "two_tower",
        lists,
        recommend_seconds=perf_counter() - start,
        fallback_users=tower.last_fallback_count,
    )
    importance = dict(
        sorted(
            winner.booster.get_score(importance_type="gain").items(),
            key=lambda pair: (-pair[1], pair[0]),
        )[:20]
    )
    return RankerReport(
        [retrieval, tower_report, report],
        grid,
        ablation,
        importance,
        sizes,
        winner.params,
        winner.features,
    )


def run_val(cfg: Config) -> RankerReport:
    inputs = load_feature_inputs(cfg)
    start = perf_counter()
    print("Building ranker_train stage", flush=True)
    train = build_stage(cfg, build_task(cfg, "ranker_train"), inputs, sample_negatives=100)
    sizes = {"ranker_train": _sizes(train, perf_counter() - start)}
    print(f"ranker_train: {sizes['ranker_train']}", flush=True)
    start = perf_counter()
    print("Building val stage", flush=True)
    evaluation = build_eval_stage(build_task(cfg, "val"), inputs)
    build_seconds = perf_counter() - start
    features = [feature for group in FEATURE_GROUPS.values() for feature in group]
    rankers, fit_seconds = {}, {}
    for index, params in enumerate(GRID):
        print(f"Grid: {params}", flush=True)
        name = f"grid_{index}"
        rankers[name], fit_seconds[name] = _fit(train, features, params)
    start = perf_counter()
    lists = rank_eval(evaluation, rankers, 50)
    sizes["val"] = {
        "users": len(evaluation.task.requests),
        "rows": lists.rows,
        "positives": lists.positives,
        "seconds": build_seconds + perf_counter() - start,
    }
    print(f"val: {sizes['val']}", flush=True)
    grid = []
    winner, best = None, None
    for index, params in enumerate(GRID):
        name = f"grid_{index}"
        report = score_lists(
            evaluation.task,
            "ranker",
            lists.lists[name],
            fit_seconds=fit_seconds[name],
            recommend_seconds=lists.seconds[name],
        )
        grid.append(
            {
                "params": params,
                "ndcg_at_10": report.overall["ndcg_at_10"],
                "recall_at_10": report.overall["recall_at_10"],
            }
        )
        if best is None or report.overall["ndcg_at_10"] > best.overall["ndcg_at_10"]:
            winner, best = rankers[name], report
    ablation_rankers, ablation_fit_seconds = {}, {}
    cumulative = []
    for group, names in FEATURE_GROUPS.items():
        cumulative.extend(names)
        if group != "cross":
            ablation_rankers[group], ablation_fit_seconds[group] = _fit(
                train, cumulative, winner.params
            )
    ablation_lists = rank_eval(evaluation, ablation_rankers, 50)
    ablation = {
        group: score_lists(
            evaluation.task,
            group,
            ablation_lists.lists[group],
            fit_seconds=ablation_fit_seconds[group],
            recommend_seconds=ablation_lists.seconds[group],
        )
        for group in ablation_rankers
    }
    ablation["cross"] = best
    _save(cfg, "val", winner)
    return _finish(evaluation, lists.lists["retrieval_order"], winner, best, grid, ablation, sizes)


def run_test(cfg: Config) -> RankerReport:
    metadata = json.loads((cfg.reports_dir / "ranker_val.json").read_text())
    inputs = load_feature_inputs(cfg)
    start = perf_counter()
    print("Building val stage", flush=True)
    train = build_stage(cfg, build_task(cfg, "val"), inputs, sample_negatives=100)
    sizes = {"val": _sizes(train, perf_counter() - start)}
    print(f"val: {sizes['val']}", flush=True)
    start = perf_counter()
    print("Building test stage", flush=True)
    evaluation = build_eval_stage(build_task(cfg, "test"), inputs)
    build_seconds = perf_counter() - start
    winner, fit_seconds = _fit(train, metadata["features"], metadata["chosen_params"])
    _save(cfg, "test", winner)
    start = perf_counter()
    lists = rank_eval(evaluation, {"ranker": winner}, 50)
    sizes["test"] = {
        "users": len(evaluation.task.requests),
        "rows": lists.rows,
        "positives": lists.positives,
        "seconds": build_seconds + perf_counter() - start,
    }
    print(f"test: {sizes['test']}", flush=True)
    report = score_lists(
        evaluation.task,
        "ranker",
        lists.lists["ranker"],
        fit_seconds=fit_seconds,
        recommend_seconds=lists.seconds["ranker"],
    )
    return _finish(evaluation, lists.lists["retrieval_order"], winner, report, [], {}, sizes)


def _metric_table(reports, *, slices=False):
    lines = [
        "| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |",
        "| --- | --- | ---: | ---: | --- | ---: | --- |",
    ]
    for report in reports:
        summaries = report.slices if slices else {"overall": report.overall}
        for name, values in summaries.items():
            intervals = (
                report.slice_confidence_intervals[name] if slices else report.confidence_intervals
            )
            cells = []
            for metric in ("ndcg_at_10", "recall_at_10"):
                lo, hi = intervals[metric]
                cells.append(f"{values[metric]:.6f} | [{lo:.6f}, {hi:.6f}]")
            lines.append(f"| {report.name} | {name} | {values['users']} | {' | '.join(cells)} |")
    return lines


def write_ranker_report(cfg: Config, split: str, report: RankerReport) -> None:
    lines = [
        f"# Ranker: {split}",
        "",
        "## Comparison",
        "",
        *_metric_table(report.comparison),
        "",
        *_metric_table(report.comparison, slices=True),
        "",
        "95% intervals bootstrap users with 1000 resamples (seed 0).",
        "",
        "## Ablation",
        "",
        "Cumulative groups: retrieval, +business, +user, +cross (ranker).",
        "",
    ]
    lines.extend(_metric_table(list(report.ablation.values())))
    lines.extend(
        [
            "",
            *_metric_table(list(report.ablation.values()), slices=True),
            "",
            "## Grid",
            "",
            "| Parameters | NDCG@10 | Recall@10 |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in report.grid:
        lines.append(f"| {row['params']} | {row['ndcg_at_10']:.6f} | {row['recall_at_10']:.6f} |")
    lines.extend(["", "## Feature importance", "", "| Feature | Gain |", "| --- | ---: |"])
    lines.extend(f"| {name} | {gain:.6f} |" for name, gain in report.feature_importance.items())
    lines.extend(
        [
            "",
            "## Stage sizes",
            "",
            "| Stage | Users | Rows | Positives | Seconds |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, values in report.stage_sizes.items():
        lines.append(
            f"| {name} | {values['users']} | {values['rows']} | "
            f"{values['positives']} | {values['seconds']:.3f} |"
        )
    markdown = "\n".join(lines) + "\n"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / f"ranker_{split}.json").write_text(
        json.dumps(asdict(report), indent=2) + "\n"
    )
    (cfg.reports_dir / f"ranker_{split}.md").write_text(markdown)
    print(markdown, end="")
