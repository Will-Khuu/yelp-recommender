import argparse
import platform
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from recsys.config import load_config
from recsys.eval.task import build_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    cfg = load_config(args.config)
    timings = {
        name: [] for name in ("client total", "server total", "retrieval", "features", "ranking")
    }
    slices = {name: [] for name in ("cold", "light", "warm")}
    with httpx.Client(base_url=args.url) as client:
        response = client.get("/metadata")
        response.raise_for_status()
        metadata = response.json()
        split = metadata.get("split")
        if split not in ("val", "test"):
            parser.error("/metadata must contain a split key with value 'val' or 'test'")
        task = build_task(cfg, split)
        if args.requests > len(task.requests):
            parser.error(
                f"--requests ({args.requests}) exceeds available requests ({len(task.requests)})"
            )
        indices = np.random.default_rng(args.seed).choice(
            len(task.requests), args.requests, replace=False
        )
        requests = [task.requests[i] for i in indices]

        def send(request):
            response = client.get(
                "/recommend",
                params={
                    "user_id": request.user_id,
                    "k": 10,
                    "metro": request.metro,
                },
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
            return response.json()

        for request in requests[: args.warmup]:
            send(request)
        for request in requests:
            start = perf_counter()
            result = send(request)
            elapsed = (perf_counter() - start) * 1000
            timings["client total"].append(elapsed)
            slices[task.slices[request.user_id]].append(elapsed)
            server = result["timings_ms"]
            timings["server total"].append(server["total"])
            for name in ("retrieval", "features", "ranking"):
                timings[name].append(server[name])
    lines = [
        "# Recommendation latency",
        "",
        f"URL: {args.url}",
        f"Bundle split: {split}",
        f"Requests: {len(requests)}",
        f"Seed: {args.seed}",
        f"Platform: {platform.platform()}",
        f"Machine: {platform.machine()}",
        "",
        "| Stage | p50 ms | p95 ms | p99 ms | max ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, values in timings.items():
        percentiles = np.percentile(values, [50, 95, 99, 100], method="linear")
        cells = " | ".join(f"{value:.3f}" for value in percentiles)
        lines.append(f"| {name} | {cells} |")
    lines.extend(
        ["", "| Slice | Count | p50 ms | p95 ms | p99 ms |", "| --- | ---: | ---: | ---: | ---: |"]
    )
    for name, values in slices.items():
        cells = (
            " | ".join(
                f"{value:.3f}" for value in np.percentile(values, [50, 95, 99], method="linear")
            )
            if values
            else "— | — | —"
        )
        lines.append(f"| {name} | {len(values)} | {cells} |")
    markdown = "\n".join(lines) + "\n"
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "latency.md").write_text(markdown)
    print(markdown, end="")


if __name__ == "__main__":
    main()
