#!/usr/bin/env python3
"""Join the new standard-PINN curves to locked CL residual-head summaries."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CL_SOURCES = {
    "burgers": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/Burgers_全未见五点5000步四方法在线适应曲线.csv",
        "ACR residual head",
        1301,
    ),
    "poisson": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/Poisson_三方法三seed难度点5000步在线适应曲线.csv",
        "ACR residual head",
        481,
    ),
    "allen_cahn": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/三方程独立离线三seed在线适应曲线.csv",
        "CL-PINN",
        1301,
    ),
    "kovasznay": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/三方程独立离线三seed在线适应曲线.csv",
        "CL-PINN",
        1353,
    ),
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    return parser.parse_args()


def read(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, rows):
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    batch = Path(arguments().batch_dir).resolve()
    standard = read(batch / "three_seed_summary.csv")
    output = []
    for case, (source_rel, method_name, trainable_count) in CL_SOURCES.items():
        source = PROJECT_ROOT / source_rel
        cl_rows = [
            row
            for row in read(source)
            if row["method"] == method_name
            and ("case" not in row or row["case"] == case)
        ]
        cl_by_step = {int(row["step"]): row for row in cl_rows}
        standard_by_step = {
            int(row["step"]): row for row in standard if row["case"] == case
        }
        common_steps = sorted(set(cl_by_step) & set(standard_by_step))
        for step in common_steps:
            cl = cl_by_step[step]
            sp = standard_by_step[step]
            output.append(
                {
                    "case": case,
                    "step": step,
                    "method": "CL ACR frozen-base residual head",
                    "macro_relative_l2_mean": cl["macro_l2_mean"],
                    "macro_relative_l2_population_std": cl["macro_l2_population_std"],
                    "worst_target_relative_l2_mean": cl["worst_target_l2_mean"],
                    "worst_target_relative_l2_population_std": cl["worst_target_l2_population_std"],
                    "seconds_per_target_mean": cl.get("seconds_per_parameter_mean", ""),
                    "seconds_per_target_population_std": cl.get("seconds_per_parameter_population_std", ""),
                    "online_trainable_parameters": trainable_count,
                    "offline_pretraining": "required; reported separately in external baseline cost table",
                    "source": source_rel,
                }
            )
            output.append(
                {
                    "case": case,
                    "step": step,
                    "method": "standard coordinate-only PINN from random initialization",
                    "macro_relative_l2_mean": sp["mean_target_relative_l2_mean"],
                    "macro_relative_l2_population_std": sp["mean_target_relative_l2_population_std"],
                    "worst_target_relative_l2_mean": sp["worst_target_relative_l2_mean"],
                    "worst_target_relative_l2_population_std": sp["worst_target_relative_l2_population_std"],
                    "seconds_per_target_mean": sp["mean_cumulative_seconds_per_target_mean"],
                    "seconds_per_target_population_std": sp["mean_cumulative_seconds_per_target_population_std"],
                    "online_trainable_parameters": sp["mean_trainable_parameters_mean"],
                    "offline_pretraining": "none shared; full network retrained independently for every target",
                    "source": str((batch / "three_seed_summary.csv").relative_to(PROJECT_ROOT)),
                }
            )
    if not output:
        raise SystemExit("no common checkpoints found")
    write(batch / "comparison_with_cl_residual_head.csv", output)
    print(f"wrote {len(output)} comparison rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
