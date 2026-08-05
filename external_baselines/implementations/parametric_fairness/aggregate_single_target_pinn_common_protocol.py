#!/usr/bin/env python3
"""Aggregate the four-PDE single-target PINN common-protocol batch."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return sum(values) / len(values)


def main() -> int:
    batch = Path(arguments().batch_dir).resolve()
    per_seed: list[dict[str, object]] = []
    for case_dir in sorted(path for path in batch.iterdir() if path.is_dir()):
        for seed_dir in sorted(path for path in case_dir.iterdir() if path.is_dir()):
            curve = seed_dir / "curves.csv"
            resources = seed_dir / "resources.csv"
            if not curve.exists() or not resources.exists():
                continue
            rows = read_rows(curve)
            seed = int(rows[0]["seed"])
            steps = sorted({int(row["step"]) for row in rows})
            baseline = {
                int(row["target_index"]): float(row["target_macro_relative_l2"])
                for row in rows
                if int(row["step"]) == 0
            }
            resource_rows = read_rows(resources)
            for step in steps:
                selected = [row for row in rows if int(row["step"]) == step]
                l2_values = [float(row["target_macro_relative_l2"]) for row in selected]
                mse_values = [float(row["target_macro_mse"]) for row in selected]
                finite = [row["finite"].lower() == "true" for row in selected]
                summary_row: dict[str, object] = {
                        "case": case_dir.name,
                        "seed": seed,
                        "step": step,
                        "target_count": len(selected),
                        "finite_targets": sum(finite),
                        "macro_mse": mean(mse_values),
                        "mean_target_relative_l2": mean(l2_values),
                        "median_target_relative_l2": statistics.median(l2_values),
                        "worst_target_relative_l2": max(l2_values),
                        "improved_targets_vs_step0": sum(
                            value < baseline[int(row["target_index"])]
                            for value, row in zip(l2_values, selected)
                        ),
                        "mean_cumulative_seconds_per_target": mean(
                            [float(row["cumulative_train_seconds"]) for row in selected]
                        ),
                        "mean_point_exposure_per_target": mean(
                            [float(row["point_exposure"]) for row in selected]
                        ),
                        "mean_trainable_parameters": mean(
                            [float(row["trainable_parameters"]) for row in resource_rows]
                        ),
                        "mean_peak_training_memory_bytes": mean(
                            [float(row["peak_training_memory_bytes"]) for row in resource_rows]
                        ),
                    }
                if case_dir.name == "kovasznay":
                    for component_field in (
                        "mse_u",
                        "mse_v",
                        "mse_p",
                        "relative_l2_u",
                        "relative_l2_v",
                        "relative_l2_p",
                    ):
                        summary_row[f"mean_target_{component_field}"] = mean(
                            [float(row[component_field]) for row in selected]
                        )
                per_seed.append(summary_row)
    if not per_seed:
        raise SystemExit("no completed curves found")
    write_rows(batch / "per_seed_summary.csv", per_seed)

    aggregate: list[dict[str, object]] = []
    keys = sorted({(str(row["case"]), int(row["step"])) for row in per_seed})
    metric_fields = [
        "macro_mse",
        "mean_target_relative_l2",
        "median_target_relative_l2",
        "worst_target_relative_l2",
        "improved_targets_vs_step0",
        "mean_cumulative_seconds_per_target",
        "mean_point_exposure_per_target",
        "mean_trainable_parameters",
        "mean_peak_training_memory_bytes",
    ]
    component_fields = [
        "mean_target_mse_u",
        "mean_target_mse_v",
        "mean_target_mse_p",
        "mean_target_relative_l2_u",
        "mean_target_relative_l2_v",
        "mean_target_relative_l2_p",
    ]
    for case, step in keys:
        selected = [
            row for row in per_seed if row["case"] == case and int(row["step"]) == step
        ]
        result: dict[str, object] = {
            "case": case,
            "step": step,
            "available_seeds": len(selected),
            "finite_seeds": sum(
                int(row["finite_targets"]) == int(row["target_count"]) for row in selected
            ),
        }
        for field in metric_fields:
            values = [float(row[field]) for row in selected]
            result[f"{field}_mean"] = mean(values)
            result[f"{field}_population_std"] = statistics.pstdev(values)
        for field in component_fields:
            if all(field in row and row[field] != "" for row in selected):
                values = [float(row[field]) for row in selected]
                result[f"{field}_mean"] = mean(values)
                result[f"{field}_population_std"] = statistics.pstdev(values)
        aggregate.append(result)
    write_rows(batch / "three_seed_summary.csv", aggregate)
    print(f"aggregated {len(per_seed)} per-seed checkpoints into {len(aggregate)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
