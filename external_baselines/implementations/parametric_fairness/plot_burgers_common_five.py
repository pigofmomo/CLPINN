#!/usr/bin/env python3
"""Aggregate and plot the fixed-five-point Burgers adaptation comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


PROTOCOLS = {
    "meta-five": {
        "methods": {
            "CL-PINN residual head": [
                "cl_finetune_metapinn_five_lr1e3_seed0",
                "cl_finetune_metapinn_five_lr1e3_adaptseed1",
                "cl_finetune_metapinn_five_lr1e3_adaptseed2",
            ],
            "HyperPINN generated target": [
                "hyperpinn_adaptation_metapinn_five_seed0",
                "hyperpinn_adaptation_metapinn_five_seed1",
                "hyperpinn_adaptation_metapinn_five_seed2",
            ],
            "P2INN full network": [
                "p2inn_adaptation_metapinn_five_lr1e3_seed0",
            ],
        },
        "meta_mean": 0.00317835,
        "meta_std": 0.000218974,
        "output_stem": "Burgers_同五点在线适应曲线",
        "title": "Burgers: test-time adaptation on shared parameters",
    },
    "all-unseen-five": {
        "methods": {
            "CL-PINN residual head": [
                "cl_finetune_common_unseen5_offlineseed0",
                "cl_finetune_common_unseen5_offlineseed1",
                "cl_finetune_common_unseen5_offlineseed2",
            ],
            "HyperPINN generated target": [
                "hyperpinn20k_adaptation_common_unseen5_seed0",
                "hyperpinn20k_adaptation_common_unseen5_seed1",
                "hyperpinn20k_adaptation_common_unseen5_seed2",
            ],
            "P2INN full network": [
                "p2inn_adaptation_common_unseen5_seed0",
            ],
        },
        "meta_mean": 0.0030359297144937195,
        "meta_std": 0.00028830406015328553,
        "output_stem": "Burgers_全未见五点在线适应曲线",
        "title": "Burgers: adaptation on parameters unseen by every CL seed",
    },
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument(
        "--protocol", choices=sorted(PROTOCOLS), default="meta-five"
    )
    return parser.parse_args()


def read_seed_curve(path: Path) -> dict[int, dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    curve: dict[int, dict[str, float]] = {}
    for step in sorted({int(row["step"]) for row in rows}):
        selected = [row for row in rows if int(row["step"]) == step]
        curve[step] = {
            "mean": statistics.mean(
                float(row["relative_l2"]) for row in selected
            ),
            "worst": max(float(row["relative_l2"]) for row in selected),
            "seconds": statistics.mean(
                float(row["cumulative_adapt_seconds"]) for row in selected
            ),
        }
    return curve


def main() -> int:
    args = arguments()
    batch = Path(args.batch_dir).resolve()
    protocol = PROTOCOLS[args.protocol]
    summary_rows: list[dict[str, float | int | str]] = []
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    colors = {
        "CL-PINN residual head": "#1f77b4",
        "HyperPINN generated target": "#ff7f0e",
        "P2INN full network": "#2ca02c",
    }

    for method, run_names in protocol["methods"].items():
        seed_curves = [
            read_seed_curve(batch / run_name / "curves.csv")
            for run_name in run_names
        ]
        steps = sorted(seed_curves[0])
        means = []
        deviations = []
        for step in steps:
            seed_means = [curve[step]["mean"] for curve in seed_curves]
            seed_worst = [curve[step]["worst"] for curve in seed_curves]
            seed_seconds = [curve[step]["seconds"] for curve in seed_curves]
            mean = statistics.mean(seed_means)
            deviation = statistics.pstdev(seed_means)
            means.append(mean)
            deviations.append(deviation)
            summary_rows.append(
                {
                    "method": method,
                    "step": step,
                    "seed_count": len(seed_curves),
                    "mean_relative_l2": mean,
                    "population_std_across_seed_means": deviation,
                    "mean_worst_relative_l2": statistics.mean(seed_worst),
                    "mean_seconds_per_parameter": statistics.mean(seed_seconds),
                }
            )
        color = colors[method]
        line_style = "--" if len(seed_curves) == 1 else "-"
        label = f"{method} (n={len(seed_curves)})"
        axis.plot(
            steps,
            means,
            marker="o",
            linewidth=2,
            linestyle=line_style,
            color=color,
            label=label,
        )
        if len(seed_curves) > 1:
            lower = [max(value - spread, 1e-8) for value, spread in zip(means, deviations)]
            upper = [value + spread for value, spread in zip(means, deviations)]
            axis.fill_between(steps, lower, upper, color=color, alpha=0.15)

    meta_mean = float(protocol["meta_mean"])
    meta_std = float(protocol["meta_std"])
    axis.axhline(
        meta_mean,
        color="#9467bd",
        linestyle=":",
        linewidth=2,
        label="Meta-PINN spline final (500 Adam + 100 L-BFGS)",
    )
    axis.axhspan(
        meta_mean - meta_std,
        meta_mean + meta_std,
        color="#9467bd",
        alpha=0.10,
    )
    axis.set_yscale("log")
    axis.set_xlabel("Online Adam steps")
    axis.set_ylabel("Mean relative L2 on five shared test parameters")
    axis.set_title(str(protocol["title"]))
    axis.grid(True, which="both", alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles, labels, fontsize=8, loc="center right")
    figure.tight_layout()
    output_stem = str(protocol["output_stem"])
    figure.savefig(batch / f"{output_stem}.png", dpi=220)
    plt.close(figure)

    with (batch / f"{output_stem}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
