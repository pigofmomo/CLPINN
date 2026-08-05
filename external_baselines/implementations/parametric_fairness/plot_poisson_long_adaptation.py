#!/usr/bin/env python3
"""Plot three-seed Poisson adaptation on the same fixed difficulty targets."""

from __future__ import annotations

import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]
P2_BATCH = PROJECT / "external_baselines/results/common_protocol/followup_20260725/external_four_pde_p2inn"
HYPER_BATCH = (
    PROJECT / "external_baselines/results/common_protocol/followup_20260725/external_four_pde_hyperpinn"
)
STEPS = [0, 500, 1000, 2000, 5000]
RUNS = {
    "ACR residual head": [
        P2_BATCH
        / f"cl_finetune_poisson_difficulty3_5k_offlineseed{seed}"
        / "curves.csv"
        for seed in range(3)
    ],
    "P2INN full network": [
        P2_BATCH
        / f"p2inn_adaptation_poisson_difficulty3_5k_offlineseed{seed}"
        / "curves.csv"
        for seed in range(3)
    ],
    "General HyperPINN (capacity matched)": [
        HYPER_BATCH
        / (
            "adaptation_poisson_difficulty3_5k_lr1e3_offlineseed0"
            if seed == 0
            else f"adaptation_poisson_difficulty3_5k_offlineseed{seed}"
        )
        / "poisson"
        / "curves.csv"
        for seed in range(3)
    ],
}


def per_seed(path: Path) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    means: dict[int, float] = {}
    worst: dict[int, float] = {}
    seconds: dict[int, float] = {}
    for step in STEPS:
        selected = [row for row in rows if int(row["step"]) == step]
        values = [float(row["relative_l2"]) for row in selected]
        means[step] = statistics.mean(values)
        worst[step] = max(values)
        seconds[step] = statistics.mean(
            float(row["cumulative_adapt_seconds"]) for row in selected
        )
    return means, worst, seconds


def main() -> int:
    output_csv = P2_BATCH / "Poisson_三方法三seed难度点5000步在线适应曲线.csv"
    output_png = P2_BATCH / "Poisson_三方法三seed难度点5000步在线适应曲线.png"
    colors = {
        "ACR residual head": "#1f77b4",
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
        lower = [max(value - spread, 1e-9) for value, spread in zip(means, stds)]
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
