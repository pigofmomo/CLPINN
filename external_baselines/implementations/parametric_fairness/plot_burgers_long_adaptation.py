#!/usr/bin/env python3
"""Plot 5000-step adaptation on five parameters unseen by all offline seeds."""

from __future__ import annotations

import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]
BATCH = PROJECT / "external_baselines/results/common_protocol/followup_20260725/external_four_pde_p2inn"
GENERAL_HYPER_BATCH = (
    PROJECT / "external_baselines/results/common_protocol/followup_20260725/external_four_pde_hyperpinn"
)
STEPS = [0, 500, 1000, 2000, 5000]
RUNS = {
    "ACR residual head": [
        BATCH / f"cl_finetune_common_unseen5_5k_offlineseed{seed}" / "curves.csv"
        for seed in range(3)
    ],
    "HyperPINN generated target": [
        BATCH
        / f"hyperpinn20k_adaptation_common_unseen5_5k_seed{seed}"
        / "curves.csv"
        for seed in range(3)
    ],
    "P2INN full network": [
        BATCH / "p2inn_adaptation_common_unseen5_5k_seed0" / "curves.csv",
        BATCH
        / "p2inn_adaptation_common_unseen5_5k_offlineseed1"
        / "curves.csv",
        BATCH
        / "p2inn_adaptation_common_unseen5_5k_offlineseed2"
        / "curves.csv",
    ],
    "General HyperPINN (capacity matched)": [
        GENERAL_HYPER_BATCH
        / f"adaptation_common_unseen5_5k_offlineseed{seed}"
        / "burgers"
        / "curves.csv"
        for seed in range(3)
    ],
}


def per_seed(path: Path) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    l2_columns = [name for name in rows[0] if "relative_l2" in name]
    means: dict[int, float] = {}
    worst: dict[int, float] = {}
    seconds: dict[int, float] = {}
    for step in STEPS:
        selected = [row for row in rows if int(row["step"]) == step]
        target_values = [
            statistics.mean(float(row[name]) for name in l2_columns)
            for row in selected
        ]
        means[step] = statistics.mean(target_values)
        worst[step] = max(target_values)
        seconds[step] = statistics.mean(
            float(row["cumulative_adapt_seconds"]) for row in selected
        )
    return means, worst, seconds


def main() -> int:
    output_csv = BATCH / "Burgers_全未见五点5000步四方法在线适应曲线.csv"
    output_png = BATCH / "Burgers_全未见五点5000步四方法在线适应曲线.png"
    colors = {
        "ACR residual head": "#1f77b4",
        "HyperPINN generated target": "#2ca02c",
        "P2INN full network": "#d62728",
        "General HyperPINN (capacity matched)": "#9467bd",
    }
    rows: list[dict[str, object]] = []
    figure, axis = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    for method, paths in RUNS.items():
        seed_data = [per_seed(path) for path in paths]
        means = []
        stds = []
        for step in STEPS:
            seed_values = [data[0][step] for data in seed_data]
            seed_worst = [data[1][step] for data in seed_data]
            seed_seconds = [data[2][step] for data in seed_data]
            mean = statistics.mean(seed_values)
            std = statistics.pstdev(seed_values)
            means.append(mean)
            stds.append(std)
            rows.append(
                {
                    "method": method,
                    "step": step,
                    "macro_l2_mean": mean,
                    "macro_l2_population_std": std,
                    "worst_target_l2_mean": statistics.mean(seed_worst),
                    "worst_target_l2_population_std": statistics.pstdev(seed_worst),
                    "seconds_per_parameter_mean": statistics.mean(seed_seconds),
                    "seconds_per_parameter_population_std": statistics.pstdev(
                        seed_seconds
                    ),
                    "offline_seed_values": ";".join(
                        f"{value:.12g}" for value in seed_values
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
            label=method,
            color=colors[method],
        )
        axis.fill_between(
            STEPS,
            lower,
            upper,
            alpha=0.16,
            color=colors[method],
            linewidth=0,
        )
    axis.set_xlabel("Online Adam steps")
    axis.set_ylabel("Macro relative L2 (mean ± population std)")
    axis.set_yscale("log")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(frameon=False)
    figure.savefig(output_png, dpi=180)
    plt.close(figure)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output_png)
    print(output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
