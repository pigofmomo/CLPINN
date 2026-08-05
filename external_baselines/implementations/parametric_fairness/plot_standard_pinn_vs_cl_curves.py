#!/usr/bin/env python3
"""Plot source-backed standard-PINN and CL residual-head L2 curves.

Chart contract: four small-multiple line panels answer how quickly a full PINN
from random initialization approaches a fixed unseen target set relative to a
frozen-base residual head.  The y axis is logarithmic because the compared
errors span several orders of magnitude.  Color and line style both encode the
two methods.  The output is a static PNG/PDF for the paper revision workspace;
the reviewed CSV inputs remain the canonical numerical evidence.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CASE_LABELS = {
    "burgers": "Burgers",
    "allen_cahn": "Allen–Cahn",
    "kovasznay": "Kovasznay",
    "poisson": "Poisson–Boltzmann",
}

CL_SOURCES = {
    "burgers": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/Burgers_全未见五点5000步四方法在线适应曲线.csv",
        "ACR residual head",
    ),
    "poisson": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/Poisson_三方法三seed难度点5000步在线适应曲线.csv",
        "ACR residual head",
    ),
    "allen_cahn": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/三方程独立离线三seed在线适应曲线.csv",
        "CL-PINN",
    ),
    "kovasznay": (
        "external_baselines/results/common_protocol/followup_20260725/"
        "external_four_pde_p2inn/三方程独立离线三seed在线适应曲线.csv",
        "CL-PINN",
    ),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--batch-dir", required=True)
    return parser.parse_args()


def draw_band(ax, steps, means, stds, color):
    lower = np.maximum(np.asarray(means) - np.asarray(stds), np.finfo(float).tiny)
    upper = np.asarray(means) + np.asarray(stds)
    ax.fill_between(steps, lower, upper, color=color, alpha=0.14, linewidth=0)


def main() -> int:
    args = arguments()
    project = Path(args.project_root).resolve()
    batch = Path(args.batch_dir).resolve()
    standard_rows = read_csv(batch / "three_seed_summary.csv")
    output_dir = batch / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    blue = "#2F6B9A"
    orange = "#D17A22"
    ink = "#252A30"
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6), sharex=True)
    for ax, case in zip(axes.flat, CASE_LABELS):
        standard = sorted(
            (row for row in standard_rows if row["case"] == case),
            key=lambda row: int(row["step"]),
        )
        source_rel, method = CL_SOURCES[case]
        cl = [row for row in read_csv(project / source_rel) if row["method"] == method]
        if "case" in cl[0]:
            cl = [row for row in cl if row["case"] == case]
        cl.sort(key=lambda row: int(row["step"]))

        standard_steps = np.asarray([int(row["step"]) for row in standard])
        standard_means = np.asarray(
            [float(row["mean_target_relative_l2_mean"]) for row in standard]
        )
        standard_stds = np.asarray(
            [float(row["mean_target_relative_l2_population_std"]) for row in standard]
        )
        cl_steps = np.asarray([int(row["step"]) for row in cl])
        cl_means = np.asarray([float(row["macro_l2_mean"]) for row in cl])
        cl_stds = np.asarray([float(row["macro_l2_population_std"]) for row in cl])

        draw_band(ax, standard_steps, standard_means, standard_stds, orange)
        draw_band(ax, cl_steps, cl_means, cl_stds, blue)
        ax.plot(
            standard_steps,
            standard_means,
            color=orange,
            marker="s",
            markersize=3.8,
            linewidth=1.8,
            linestyle="--",
            label="Standard PINN",
        )
        ax.plot(
            cl_steps,
            cl_means,
            color=blue,
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.1,
            markersize=4.2,
            linewidth=1.9,
            label="CL residual head",
        )
        ax.set_title(CASE_LABELS[case], fontsize=10.5, color=ink, pad=6)
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=25, linscale=1.0)
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
        ax.grid(axis="x", color="#EDF0F2", linewidth=0.55, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8A929A")
        ax.tick_params(colors="#4D555D", labelsize=8.5)

    for ax in axes[-1, :]:
        ax.set_xlabel("Online optimization steps", fontsize=9.5, color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean target relative L2", fontsize=9.5, color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.958),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )
    fig.suptitle("Standard PINN vs CL residual head", fontsize=13, color=ink, y=0.998)
    fig.text(
        0.5,
        0.918,
        "Fixed unseen targets; mean over seeds with population-standard-deviation bands",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#58616A",
    )
    fig.tight_layout(rect=(0.035, 0.035, 0.99, 0.875), h_pad=1.4, w_pad=1.3)
    png = output_dir / "standard_pinn_vs_cl_l2_curves.png"
    pdf = output_dir / "standard_pinn_vs_cl_l2_curves.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
