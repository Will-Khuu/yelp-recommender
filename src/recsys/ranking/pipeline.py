import json
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import polars as pl

from recsys.config import Config
from recsys.eval.run import ModelReport, score_lists
from recsys.eval.task import EvalTask, build_task
from recsys.ranking.features import (
    FEATURE_GROUPS,
    FeatureInputs,
    build_features,
    load_feature_inputs,
)
from recsys.ranking.model import Ranker
from recsys.ranking.model import sample_negatives as _sample
from recsys.retrieval import DEFAULT_SIZES, CandidateGenerator, default_generator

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


def build_stage(
    cfg: Config, task: EvalTask, inputs: FeatureInputs, *, sample_negatives: int | None
) -> Stage:
    generator = default_generator()
    generator.fit(task.history)
    candidates = generator.generate(task.requests)
    schema = {"user_id": pl.String, "business_id": pl.String, "list_position": pl.Int64}
    schema.update({f"rank_{name}": pl.Int64 for name in DEFAULT_SIZES})
    schema["label"] = pl.Int8
    rows = [
        (
            request.user_id,
            item.business_id,
            position,
            *(item.source_ranks.get(name) for name in DEFAULT_SIZES),
            int(item.business_id in task.truth[request.user_id]),
        )
        for request, ranked in zip(task.requests, candidates, strict=True)
        for position, item in enumerate(ranked)
    ]
    pairs = pl.DataFrame(rows, schema=schema, orient="row")
    del rows, candidates
    if sample_negatives is not None:
        pairs = _sample(pairs, sample_negatives)
    return Stage(task, build_features(pairs, task.history, inputs, generator), generator)


def rank_lists(stage: Stage, scores: np.ndarray, k: int) -> list[list[str]]:
    ranked = (
        stage.frame.with_columns(pl.Series("score", scores))
        .sort(["user_id", "score", "list_position"], descending=[False, True, False])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("business_id").head(k))
    )
    lists = dict(ranked.iter_rows())
    return [lists.get(request.user_id, []) for request in stage.task.requests]


def _sizes(stage, seconds):
    return {
        "users": len(stage.task.requests),
        "rows": stage.frame.height,
        "positives": int(stage.frame["label"].sum()),
        "seconds": seconds,
    }


def _stages(cfg, train_name, eval_name):
    inputs = load_feature_inputs(cfg)
    stages, sizes = [], {}
    for name, count in ((train_name, 100), (eval_name, None)):
        start = perf_counter()
        print(f"Building {name} stage", flush=True)
        stage = build_stage(cfg, build_task(cfg, name), inputs, sample_negatives=count)
        sizes[name] = _sizes(stage, perf_counter() - start)
        print(f"{name}: {sizes[name]}", flush=True)
        stages.append(stage)
    return *stages, sizes


def _fit(train, evaluation, features, params, name):
    ranker = Ranker(features, params)
    start = perf_counter()
    ranker.fit(train.frame)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    lists = rank_lists(evaluation, ranker.score(evaluation.frame), 50)
    report = score_lists(
        evaluation.task,
        name,
        lists,
        fit_seconds=fit_seconds,
        recommend_seconds=perf_counter() - start,
    )
    return ranker, report


def _save(cfg: Config, winner: Ranker) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    winner.booster.save_model(cfg.data_dir / "ranker.json")
    (cfg.data_dir / "ranker_meta.json").write_text(
        json.dumps(
            {
                "params": winner.params,
                "features": winner.features,
            },
            indent=2,
        )
        + "\n"
    )


def _finish(cfg, evaluation, winner, report, grid, ablation, sizes):
    task = evaluation.task
    retrieval = score_lists(
        task,
        "retrieval_order",
        rank_lists(evaluation, -evaluation.frame["list_position"].to_numpy(), 50),
    )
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
    train, evaluation, sizes = _stages(cfg, "ranker_train", "val")
    features = [feature for group in FEATURE_GROUPS.values() for feature in group]
    grid = []
    winner, best = None, None
    for params in GRID:
        print(f"Grid: {params}", flush=True)
        ranker, report = _fit(train, evaluation, features, params, "ranker")
        grid.append(
            {
                "params": params,
                "ndcg_at_10": report.overall["ndcg_at_10"],
                "recall_at_10": report.overall["recall_at_10"],
            }
        )
        if best is None or report.overall["ndcg_at_10"] > best.overall["ndcg_at_10"]:
            winner, best = ranker, report
    ablation, cumulative = {}, []
    for group, names in FEATURE_GROUPS.items():
        cumulative.extend(names)
        if group == "cross":
            ablation[group] = best
        else:
            _, ablation[group] = _fit(train, evaluation, cumulative, winner.params, group)
    _save(cfg, winner)
    return _finish(cfg, evaluation, winner, best, grid, ablation, sizes)


def run_test(cfg: Config) -> RankerReport:
    metadata = json.loads((cfg.reports_dir / "ranker_val.json").read_text())
    train, evaluation, sizes = _stages(cfg, "val", "test")
    winner, report = _fit(
        train, evaluation, metadata["features"], metadata["chosen_params"], "ranker"
    )
    return _finish(cfg, evaluation, winner, report, [], {}, sizes)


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
