#!/usr/bin/env python3
"""Aggregate fair HyperPINN 500-step curves for Allen--Cahn and Kovasznay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CASES = ("allen_cahn", "kovasznay")
SEEDS = (0, 1, 2)
LEARNING_RATES = ("lr1e3", "lr3e4")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", required=True)
    parser.add_argument("--completion-root", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def curve_path(
    legacy_root: Path,
    completion_root: Path,
    case: str,
    seed: int,
    learning_rate: str,
) -> Path:
    if seed == 0:
        directory = (
            "adaptation_seed0_retry1"
            if learning_rate == "lr1e3"
            else "adaptation_lr3e4_seed0"
        )
        return legacy_root / directory / case / "curves.csv"
    return (
        completion_root
        / f"adaptation_{learning_rate}"
        / f"{case}_seed{seed}"
        / "curves.csv"
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = arguments()
    legacy_root = Path(args.legacy_root).resolve()
    completion_root = Path(args.completion_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    by_seed: list[dict[str, object]] = []
    aggregates: dict[str, object] = {}
    for case in CASES:
        aggregates[case] = {}
        for learning_rate in LEARNING_RATES:
            seed_rows: list[dict[str, object]] = []
            for seed in SEEDS:
                path = curve_path(
                    legacy_root, completion_root, case, seed, learning_rate
                )
                rows = read_rows(path)
                final = [row for row in rows if int(row["step"]) == 500]
                if len(final) != 3:
                    raise RuntimeError(
                        f"{path} must contain exactly three step-500 targets"
                    )
                metrics = [
                    name
                    for name in final[0]
                    if name.startswith("relative_l2")
                ]
                row: dict[str, object] = {
                    "case": case,
                    "learning_rate": (
                        1e-3 if learning_rate == "lr1e3" else 3e-4
                    ),
                    "seed": seed,
                    "source": str(path),
                }
                for metric in metrics:
                    row[metric] = float(
                        np.mean([float(target[metric]) for target in final])
                    )
                seed_rows.append(row)
                by_seed.append(row)
            metric_names = [
                name
                for name in seed_rows[0]
                if name.startswith("relative_l2")
            ]
            aggregates[case][learning_rate] = {
                metric: {
                    "mean": float(
                        np.mean([float(row[metric]) for row in seed_rows])
                    ),
                    "std": float(
                        np.std([float(row[metric]) for row in seed_rows])
                    ),
                    "values": [float(row[metric]) for row in seed_rows],
                }
                for metric in metric_names
            }
            aggregates[case][learning_rate]["quality_checks"] = {
                "seeds": list(SEEDS),
                "targets_per_seed": 3,
                "step": 500,
                "all_metrics_finite": bool(
                    all(
                        np.isfinite(float(row[metric]))
                        for row in seed_rows
                        for metric in metric_names
                    )
                ),
            }

    fields: list[str] = []
    for row in by_seed:
        for name in row:
            if name not in fields:
                fields.append(name)
    with (output / "online_500_by_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(by_seed)
    (output / "online_500_aggregate.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "method": "four-PDE HyperPINN-generated target test-time adaptation",
                "cases": list(CASES),
                "seeds": list(SEEDS),
                "learning_rates": [1e-3, 3e-4],
                "step": 500,
                "aggregates": aggregates,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output / "online_500_aggregate.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
