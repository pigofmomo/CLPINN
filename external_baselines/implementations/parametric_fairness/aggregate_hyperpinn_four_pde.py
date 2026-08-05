#!/usr/bin/env python3
"""Aggregate the capacity-matched four-PDE HyperPINN offline runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


METHOD = "capacity-matched HyperPINN mechanism adaptation"
CASES = ("burgers", "allen_cahn", "kovasznay", "poisson")
SEEDS = (0, 1, 2)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    root = Path(args.results_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    selected: dict[tuple[str, int], tuple[Path, dict[str, object]]] = {}
    for path in root.rglob("run_summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if summary.get("method") != METHOD:
            continue
        capacity = summary.get("capacity_match", {})
        capacity_rule = capacity.get("capacity_rule")
        # 2026-07-25 的等总容量 runner 尚未写入 capacity_rule；它以总参数
        # 相对差不超过 1% 为同一口径。后续 target-shape 诊断均显式标记。
        legacy_total_stored = (
            capacity_rule is None
            and abs(float(capacity.get("relative_difference", np.inf))) <= 0.01
        )
        if capacity_rule != "total_stored" and not legacy_total_stored:
            continue
        key = (str(summary.get("case")), int(summary.get("seed", -1)))
        if key in selected:
            raise RuntimeError(
                f"duplicate fair HyperPINN result for {key}: "
                f"{selected[key][0]} and {path}"
            )
        selected[key] = (path, summary)

    expected = {(case, seed) for case in CASES for seed in SEEDS}
    missing = sorted(expected - set(selected))
    if missing:
        raise SystemExit(f"incomplete four-PDE evidence; missing {missing}")

    rows: list[dict[str, object]] = []
    aggregates: dict[str, object] = {}
    for case in CASES:
        case_runs = [selected[(case, seed)] for seed in SEEDS]
        metric_names = list(case_runs[0][1]["aggregate_metrics"])
        case_aggregate: dict[str, object] = {}
        for metric in metric_names:
            values = np.asarray(
                [
                    float(summary["aggregate_metrics"][metric])
                    for _, summary in case_runs
                ],
                dtype=np.float64,
            )
            case_aggregate[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": values.tolist(),
            }
        capacities = [
            int(summary["capacity_match"]["hyperpinn_parameters"])
            for _, summary in case_runs
        ]
        targets = [
            int(summary["capacity_match"]["generated_target_parameters"])
            for _, summary in case_runs
        ]
        if len(set(capacities)) != 1 or len(set(targets)) != 1:
            raise RuntimeError(f"capacity mismatch across {case} seeds")
        case_aggregate["quality_checks"] = {
            "seeds": list(SEEDS),
            "all_metrics_finite": bool(
                all(
                    np.isfinite(float(summary["aggregate_metrics"][metric]))
                    for _, summary in case_runs
                    for metric in metric_names
                )
            ),
            "same_capacity_across_seeds": True,
            "hyperpinn_parameters": capacities[0],
            "generated_target_parameters": targets[0],
        }
        aggregates[case] = case_aggregate
        for path, summary in case_runs:
            rows.append(
                {
                    "case": case,
                    "seed": summary["seed"],
                    "source": str(path),
                    "train_wall_seconds": summary["resources"]["train_wall_seconds"],
                    "hyperpinn_parameters": summary["capacity_match"][
                        "hyperpinn_parameters"
                    ],
                    "generated_target_parameters": summary["capacity_match"][
                        "generated_target_parameters"
                    ],
                    **summary["aggregate_metrics"],
                }
            )

    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with (output / "offline_by_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (output / "aggregate.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "method": METHOD,
                "cases": list(CASES),
                "seeds": list(SEEDS),
                "capacity_rule": "total_stored",
                "aggregates": aggregates,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output / "aggregate.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
