#!/usr/bin/env python3
"""Independent completeness and aggregation QA for the standard-PINN batch."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


TARGETS = {
    "burgers": [[0.11], [0.21], [0.41], [0.61], [0.81]],
    "allen_cahn": [[0.03, 4.5], [0.01, 5.0], [0.004, 4.5]],
    "kovasznay": [[415.0], [400.0], [365.0]],
    "poisson": [[1.6, 4.0, 6.0, 11.0], [2.0, 3.2, 10.0, 11.0], [1.0, 3.4, 9.0, 7.0]],
}
CHECKPOINTS = [0, 25, 50, 100, 250, 500, 1000, 2000, 5000]


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    return parser.parse_args()


def main() -> int:
    batch = Path(arguments().batch_dir).resolve()
    errors: list[str] = []
    all_curve_rows: list[dict[str, str]] = []
    all_resource_rows: list[dict[str, str]] = []
    for case, targets in TARGETS.items():
        for seed in (0, 1, 2):
            run = batch / case / f"seed_{seed}"
            status = json.loads((run / "status.json").read_text(encoding="utf-8"))
            if status.get("state") != "completed" or status.get("completed_targets") != len(targets):
                errors.append(f"incomplete status: {case} seed {seed}: {status}")
            curves = read(run / "curves.csv")
            resources = read(run / "resources.csv")
            expected_curve_count = len(targets) * len(CHECKPOINTS)
            if len(curves) != expected_curve_count:
                errors.append(f"curve row count: {case} seed {seed}: {len(curves)} != {expected_curve_count}")
            if len(resources) != len(targets):
                errors.append(f"resource row count: {case} seed {seed}: {len(resources)} != {len(targets)}")
            curve_keys = {(int(row["target_index"]), int(row["step"])) for row in curves}
            expected_keys = {(index, step) for index in range(len(targets)) for step in CHECKPOINTS}
            if curve_keys != expected_keys:
                errors.append(f"curve key mismatch: {case} seed {seed}")
            if len(curve_keys) != len(curves):
                errors.append(f"duplicate curve keys: {case} seed {seed}")
            resource_keys = {int(row["target_index"]) for row in resources}
            if resource_keys != set(range(len(targets))) or len(resources) != len(resource_keys):
                errors.append(f"resource key mismatch/duplicates: {case} seed {seed}")
            for row in curves:
                index = int(row["target_index"])
                if json.loads(row["parameter"]) != targets[index]:
                    errors.append(f"target mismatch: {case} seed {seed} target {index}")
                if row["finite"].lower() != "true":
                    errors.append(f"non-finite curve row: {case} seed {seed} target {index} step {row['step']}")
                numeric = [
                    float(row[name])
                    for name in row
                    if name not in {"case", "seed", "target_index", "parameter", "finite"}
                ]
                if not all(math.isfinite(value) for value in numeric):
                    errors.append(f"non-finite numeric curve field: {case} seed {seed} target {index} step {row['step']}")
            for row in resources:
                index = int(row["target_index"])
                if json.loads(row["parameter"]) != targets[index]:
                    errors.append(f"resource target mismatch: {case} seed {seed} target {index}")
                if row["finite_final"].lower() != "true":
                    errors.append(f"non-finite resource row: {case} seed {seed} target {index}")
                expected_exposure = int(row["actual_training_rows"]) * int(row["max_steps"])
                if int(row["point_exposure"]) != expected_exposure:
                    errors.append(f"point exposure mismatch: {case} seed {seed} target {index}")
            all_curve_rows.extend(curves)
            all_resource_rows.extend(resources)

    summary_rows = read(batch / "three_seed_summary.csv")
    summary_index = {(row["case"], int(row["step"])): row for row in summary_rows}
    if len(summary_rows) != len(TARGETS) * len(CHECKPOINTS) or len(summary_index) != len(summary_rows):
        errors.append("three-seed summary has missing or duplicate case/step rows")
    for case, targets in TARGETS.items():
        for step in CHECKPOINTS:
            per_seed = []
            for seed in (0, 1, 2):
                chosen = [
                    row
                    for row in all_curve_rows
                    if row["case"] == case and int(row["seed"]) == seed and int(row["step"]) == step
                ]
                per_seed.append(sum(float(row["target_macro_relative_l2"]) for row in chosen) / len(targets))
            summary = summary_index[(case, step)]
            if not close(float(summary["mean_target_relative_l2_mean"]), sum(per_seed) / 3):
                errors.append(f"summary mean mismatch: {case} step {step}")
            if not close(float(summary["mean_target_relative_l2_population_std"]), statistics.pstdev(per_seed)):
                errors.append(f"summary population std mismatch: {case} step {step}")
            if int(summary["available_seeds"]) != 3 or int(summary["finite_seeds"]) != 3:
                errors.append(f"summary seed coverage mismatch: {case} step {step}")

    comparison = read(batch / "comparison_with_cl_residual_head.csv")
    standard_comparison = [row for row in comparison if row["method"].startswith("standard")]
    for row in standard_comparison:
        summary = summary_index[(row["case"], int(row["step"]))]
        if not close(float(row["macro_relative_l2_mean"]), float(summary["mean_target_relative_l2_mean"])):
            errors.append(f"comparison join mismatch: {row['case']} step {row['step']}")

    report = {
        "assessment": "ready_to_share" if not errors else "needs_revision",
        "batch_dir": str(batch),
        "expected_grain": "case x seed x fixed target x checkpoint",
        "completed_case_seed_runs": 12,
        "independent_target_trainings": len(all_resource_rows),
        "curve_rows": len(all_curve_rows),
        "unique_curve_keys": len(
            {(row["case"], int(row["seed"]), int(row["target_index"]), int(row["step"])) for row in all_curve_rows}
        ),
        "resource_rows": len(all_resource_rows),
        "summary_rows": len(summary_rows),
        "comparison_rows": len(comparison),
        "checks": [
            "completed status and target counts",
            "case/seed/target/checkpoint completeness and uniqueness",
            "fixed target identity",
            "finite flags and numeric finiteness",
            "resource uniqueness and point-exposure arithmetic",
            "independent three-seed L2 mean and population std recomputation",
            "standard-PINN comparison-table join reconciliation",
        ],
        "errors": errors,
        "required_caveats": [
            "CL residual-head comparisons require offline pretraining whose cost is reported separately.",
            "Fixed 5000-step Adam endpoints are not claims of full convergence.",
            "Optional L-BFGS runs are single predeclared targets and do not replace the main comparison.",
        ],
    }
    output = batch / "validation_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
