#!/usr/bin/env python3
"""Plot independent-offline-seed CL-PINN and P2INN adaptation curves."""

from __future__ import annotations

import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]
BATCH = PROJECT / "external_baselines/results/common_protocol/followup_20260725/external_four_pde_p2inn"
STEPS = [0, 25, 50, 100, 250, 500]
CASES = {
    "allen_cahn": {
        "title": "Allen–Cahn",
        "cl_seed0": "cl_finetune_full_seed0",
        "p2_seed0": "p2inn_adaptation_lr3e4_seed0",
    },
    "kovasznay": {
        "title": "Kovasznay",
        "cl_seed0": "cl_finetune_lr3e4_seed0",
        "p2_seed0": "p2inn_adaptation_lr1e3_seed0",
    },
    "poisson": {
        "title": "Poisson–Boltzmann",
        "cl_seed0": "cl_finetune_full_seed0",
        "p2_seed0": "p2inn_adaptation_lr1e3_seed0",
    },
}


def curve(path: Path) -> tuple[dict[int, float], dict[int, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    l2_columns = [name for name in rows[0] if "relative_l2" in name]
    mean_by_step: dict[int, float] = {}
    worst_by_step: dict[int, float] = {}
    for step in STEPS:
        selected = [row for row in rows if int(row["step"]) == step]
        target_macro = [
            statistics.mean(float(row[name]) for name in l2_columns)
            for row in selected
        ]
        mean_by_step[step] = statistics.mean(target_macro)
        worst_by_step[step] = max(target_macro)
    return mean_by_step, worst_by_step


def source_paths(case_name: str, method: str, seed0_tag: str) -> list[Path]:
    paths = [BATCH / seed0_tag / case_name / "curves.csv"]
    if method == "CL-PINN":
        paths.extend(
            BATCH
            / f"cl_finetune_independent_offlineseed{seed}"
            / case_name
            / "curves.csv"
            for seed in (1, 2)
        )
    else:
        paths.extend(
            BATCH
            / f"p2inn_adaptation_offlineseed{seed}"
            / case_name
            / "curves.csv"
            for seed in (1, 2)
        )
    return paths


def main() -> int:
    output_csv = BATCH / "三方程独立离线三seed在线适应曲线.csv"
    output_png = BATCH / "三方程独立离线三seed在线适应曲线.png"
    aggregate_rows: list[dict[str, object]] = []

    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), constrained_layout=True)
    colors = {"CL-PINN": "#1f77b4", "P2INN": "#d62728"}
    for axis, (case_name, spec) in zip(axes, CASES.items()):
        for method, seed0_key in (
            ("CL-PINN", "cl_seed0"),
            ("P2INN", "p2_seed0"),
        ):
            seed_curves = [
                curve(path)
                for path in source_paths(case_name, method, str(spec[seed0_key]))
            ]
            means = []
            stds = []
            for step in STEPS:
                per_seed = [item[0][step] for item in seed_curves]
                per_seed_worst = [item[1][step] for item in seed_curves]
                mean = statistics.mean(per_seed)
                std = statistics.pstdev(per_seed)
                means.append(mean)
                stds.append(std)
                aggregate_rows.append(
                    {
                        "case": case_name,
                        "method": method,
                        "step": step,
                        "macro_l2_mean": mean,
                        "macro_l2_population_std": std,
                        "worst_target_l2_mean": statistics.mean(per_seed_worst),
                        "worst_target_l2_population_std": statistics.pstdev(
                            per_seed_worst
                        ),
                        "offline_seed_values": ";".join(
                            f"{value:.12g}" for value in per_seed
                        ),
                    }
                )
            lower = [max(value - spread, 1e-8) for value, spread in zip(means, stds)]
            upper = [value + spread for value, spread in zip(means, stds)]
            axis.plot(
                STEPS,
                means,
                marker="o",
                linewidth=2,
                color=colors[method],
                label=method,
            )
            axis.fill_between(
                STEPS,
                lower,
                upper,
                color=colors[method],
                alpha=0.16,
                linewidth=0,
            )
        axis.set_title(str(spec["title"]))
        axis.set_xlabel("Online Adam steps")
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Macro relative L2 (mean ± population std)")
    axes[0].legend(frameon=False)
    figure.savefig(output_png, dpi=180)
    plt.close(figure)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    print(output_png)
    print(output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
