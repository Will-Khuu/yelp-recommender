import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from recsys.config import Config
from recsys.eval.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from recsys.eval.task import EvalTask
from recsys.models.base import Recommender


@dataclass(frozen=True)
class ModelReport:
    name: str
    fit_seconds: float
    recommend_seconds: float
    fallback_users: int
    overall: dict[str, float | int]
    slices: dict[str, dict[str, float | int]]
    confidence_intervals: dict[str, tuple[float, float]]
    slice_confidence_intervals: dict[str, dict[str, tuple[float, float]]]
    catalog_coverage_at_10: float
    truth_businesses: int
    truth_outside_catalog: int
    truth_outside_catalog_share: float
    users_with_truth_outside_catalog: int


def _bootstrap(values: np.ndarray) -> tuple[float, float]:
    if not len(values):
        return (0.0, 0.0)
    rng = np.random.default_rng(0)
    means = []
    for _ in range(10):
        indices = rng.integers(0, len(values), size=(100, len(values)))
        means.extend(values[indices].mean(axis=1))
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def evaluate(task: EvalTask, model: Recommender, ks=(10, 50)) -> ModelReport:
    if any(k <= 0 for k in ks):
        raise ValueError("Ranking cutoffs must be positive")
    if 10 not in ks:
        raise ValueError("Ranking cutoffs must include 10")
    cutoffs = sorted(set(ks))
    k = max(cutoffs)
    start = perf_counter()
    model.fit(task.history)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    results = model.recommend(task.requests, k)
    recommend_seconds = perf_counter() - start
    fallback_users = getattr(model, "last_fallback_count", 0)
    return score_lists(
        task,
        model.name,
        results,
        fit_seconds=fit_seconds,
        recommend_seconds=recommend_seconds,
        fallback_users=fallback_users,
        ks=ks,
    )


def score_lists(
    task: EvalTask,
    name: str,
    results: list[list[str]],
    *,
    fit_seconds: float = 0.0,
    recommend_seconds: float = 0.0,
    fallback_users: int = 0,
    ks=(10, 50),
) -> ModelReport:
    if any(k <= 0 for k in ks):
        raise ValueError("Ranking cutoffs must be positive")
    if 10 not in ks:
        raise ValueError("Ranking cutoffs must include 10")
    cutoffs = sorted(set(ks))
    k = max(cutoffs)
    if len(results) != len(task.requests):
        users = ", ".join(request.user_id for request in task.requests[:5])
        raise ValueError(
            f"{name}: result count mismatch for users {users} "
            f"({len(task.requests)} total users): expected {len(task.requests)}, got {len(results)}"
        )
    values = {f"recall_at_{cutoff}": [] for cutoff in cutoffs}
    values.update(ndcg_at_10=[], hit_rate_at_10=[])
    covered = set()
    catalog = frozenset().union(*task.catalog_by_metro.values())
    outside = 0
    outside_users = 0
    total_truth = 0
    for request, ranked in zip(task.requests, results, strict=True):
        allowed = task.catalog_by_metro.get(request.metro, frozenset())
        violation = (
            len(ranked) > k
            or len(set(ranked)) != len(ranked)
            or bool(set(ranked) - allowed)
            or bool(set(ranked) & request.exclude)
        )
        if violation:
            raise ValueError(f"{name}: invalid recommendations for user {request.user_id}")
        truth = task.truth[request.user_id]
        for cutoff in cutoffs:
            values[f"recall_at_{cutoff}"].append(recall_at_k(ranked, truth, cutoff))
        values["ndcg_at_10"].append(ndcg_at_k(ranked, truth, 10))
        values["hit_rate_at_10"].append(hit_rate_at_k(ranked, truth, 10))
        covered.update(ranked[:10])
        missing = len(truth - allowed)
        outside += missing
        outside_users += int(missing > 0)
        total_truth += len(truth)
    arrays = {name: np.array(numbers) for name, numbers in values.items()}

    def summarize(indices: list[int]) -> dict[str, float | int]:
        summary = {"users": len(indices)}
        for name, numbers in arrays.items():
            summary[name] = float(numbers[indices].mean()) if indices else 0.0
        return summary

    overall = summarize(list(range(len(task.requests))))
    slices = {
        slice_name: summarize(
            [
                i
                for i, request in enumerate(task.requests)
                if task.slices[request.user_id] == slice_name
            ]
        )
        for slice_name in ("cold", "light", "warm")
    }
    intervals = {name: _bootstrap(arrays[name]) for name in ("recall_at_10", "ndcg_at_10")}
    return ModelReport(
        name=name,
        fit_seconds=fit_seconds,
        recommend_seconds=recommend_seconds,
        fallback_users=fallback_users,
        overall=overall,
        slices=slices,
        confidence_intervals=intervals,
        slice_confidence_intervals={
            slice_name: {
                metric: _bootstrap(
                    arrays[metric][
                        [
                            i
                            for i, request in enumerate(task.requests)
                            if task.slices[request.user_id] == slice_name
                        ]
                    ]
                )
                for metric in ("recall_at_10", "ndcg_at_10")
            }
            for slice_name in slices
        },
        catalog_coverage_at_10=len(covered) / len(catalog) if catalog else 0.0,
        truth_businesses=total_truth,
        truth_outside_catalog=outside,
        truth_outside_catalog_share=outside / total_truth if total_truth else 0.0,
        users_with_truth_outside_catalog=outside_users,
    )


def write_reports(cfg: Config, split: str, reports: list[ModelReport]) -> tuple[Path, Path]:
    lines = [f"# Evaluation: {split}", ""]
    metrics = list(reports[0].overall) if reports else []
    header = " | ".join(metrics)
    lines.extend(
        [
            f"| Model | {header} | Coverage@10 | Recall@10 95% CI | NDCG@10 95% CI | "
            "Fallback users | Fit seconds | Recommend seconds |",
            "| " + " | ".join(["---"] * (len(metrics) + 7)) + " |",
        ]
    )
    for report in reports:
        numbers = " | ".join(
            str(report.overall[key]) if key == "users" else f"{report.overall[key]:.6f}"
            for key in metrics
        )
        intervals = " | ".join(
            f"[{lower:.6f}, {upper:.6f}]" for lower, upper in report.confidence_intervals.values()
        )
        lines.append(
            f"| {report.name} | {numbers} | {report.catalog_coverage_at_10:.6f} | {intervals} | "
            f"{report.fallback_users} | {report.fit_seconds:.3f} | {report.recommend_seconds:.3f} |"
        )
    lines.extend(
        [
            "",
            f"| Model | Slice | {header} | Recall@10 95% CI | NDCG@10 95% CI |",
            "| " + " | ".join(["---"] * (len(metrics) + 4)) + " |",
        ]
    )
    for report in reports:
        for slice_name, summary in report.slices.items():
            numbers = " | ".join(
                str(summary[key]) if key == "users" else f"{summary[key]:.6f}" for key in metrics
            )
            intervals = " | ".join(
                f"[{lower:.6f}, {upper:.6f}]"
                for lower, upper in report.slice_confidence_intervals[slice_name].values()
            )
            lines.append(f"| {report.name} | {slice_name} | {numbers} | {intervals} |")
    lines.extend(
        [
            "",
            "| Model | Truth businesses (user-business pairs) | Outside catalog | Outside share | "
            "Users with truth outside catalog |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for report in reports:
        lines.append(
            f"| {report.name} | {report.truth_businesses} | {report.truth_outside_catalog} | "
            f"{report.truth_outside_catalog_share:.6f} | "
            f"{report.users_with_truth_outside_catalog} |"
        )
    lines.extend(
        [
            "",
            "95% intervals bootstrap users with 1000 resamples (seed 0). "
            "Judge model differences against these intervals.",
        ]
    )
    markdown = "\n".join(lines) + "\n"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = cfg.reports_dir / f"results_{split}.md"
    json_path = cfg.reports_dir / f"results_{split}.json"
    md_path.write_text(markdown)
    json_path.write_text(json.dumps([asdict(report) for report in reports], indent=2) + "\n")
    print(markdown, end="")
    return md_path, json_path
