"""论文实验的误差分布与训练曲线绘图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from cl_pinn.visualization import configure_publication_style, save_publication_figure


configure_publication_style()
PALETTE = ("#2F6B9A", "#D98C2B", "#6F7D3C", "#A64B6B", "#555555")


def _output_path(save_path, name=None):
    path = Path(save_path)
    if name is not None:
        path = path / name
    return path


def _load_error(path):
    data = np.loadtxt(path).astype(np.float32, copy=False)
    data = np.atleast_2d(data)
    # 最后一行是跨参数平均值，不属于参数网格。
    return data[:-1]


def plot_loss_curve(path, save_path, legend):
    loss = np.atleast_2d(np.loadtxt(path).astype(np.float32, copy=False))
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    series_count = min(len(legend), loss.shape[1] - 1)
    for index in range(series_count):
        values = loss[:, index + 1]
        mask = np.isfinite(values) & (values > 0)
        ax.plot(
            loss[mask, 0],
            values[mask],
            label=legend[index],
            color=PALETTE[index % len(PALETTE)],
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Training loss")
    ax.set_yscale("log")
    ax.set_title("Training loss history")
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False)
    save_publication_figure(fig, save_path)


def plot_error_distribution1d(
    path,
    save_path,
    param_name,
    metrics,
    legend=None,
    x_log=False,
    y_log=False,
):
    error = _load_error(path)
    x = error[:, 0]
    for columns, metric_name in metrics:
        columns = columns if isinstance(columns, list) else [columns]
        labels = legend or [metric_name] * len(columns)
        fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
        for index, column in enumerate(columns):
            y = error[:, column]
            ax.plot(
                x,
                y,
                marker="o",
                markerfacecolor="white",
                markeredgewidth=1.1,
                color=PALETTE[index % len(PALETTE)],
                label=labels[index],
            )
        ax.set_xlabel(param_name)
        ax.set_ylabel(metric_name)
        ax.set_title(f"{metric_name} across the parameter space")
        if x_log:
            ax.set_xscale("log")
        if y_log:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.22, linewidth=0.7)
        if len(columns) > 1:
            ax.legend(frameon=False)
        save_publication_figure(
            fig, _output_path(save_path, f"error_distribution_{metric_name}.png")
        )


def plot_error_distribution2d(path, save_path, param_name, metrics, red_dots=False):
    error = _load_error(path)
    x1 = error[:, 0]
    x2 = error[:, 1]
    unique_x1 = np.unique(x1)
    unique_x2 = np.unique(x2)
    if unique_x1.size * unique_x2.size != error.shape[0]:
        raise ValueError("The test points do not form a complete 2-D parameter grid.")
    for column, metric_name in metrics:
        values = error[:, column]
        value_grid = values.reshape(unique_x1.size, unique_x2.size)
        fig, ax = plt.subplots(figsize=(7.4, 6.2), constrained_layout=True)
        image = ax.imshow(
            value_grid,
            origin="lower",
            aspect="auto",
            cmap="magma",
            norm=Normalize(vmin=0.0, vmax=float(np.nanmax(value_grid))),
        )
        ax.set_xticks(np.arange(unique_x2.size), labels=[f"{v:g}" for v in unique_x2])
        ax.set_yticks(np.arange(unique_x1.size), labels=[f"{v:g}" for v in unique_x1])
        ax.tick_params(axis="x", labelrotation=40)
        ax.set_xlabel(param_name[1])
        ax.set_ylabel(param_name[0])
        ax.set_title(f"{metric_name} across the parameter space")
        colorbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.025)
        colorbar.set_label(metric_name)
        if red_dots:
            ax.scatter([], [], marker="o", facecolors="none", edgecolors="#2F6B9A")
        save_publication_figure(
            fig, _output_path(save_path, f"error_distribution_{metric_name}.png")
        )


def plot_error_distribution4d(path, save_path, param_name, params_select, metrics):
    error = _load_error(path)
    x1, x2, x3, x4 = (error[:, index] for index in range(4))
    unique_x3 = np.unique(x3)
    unique_x4 = np.unique(x4)
    params_select = np.asarray(params_select, dtype=np.float32)
    for column, metric_name in metrics:
        values = error[:, column]
        norm = Normalize(vmin=0.0, vmax=float(np.nanmax(values)))
        for panel, (x1_value, x2_value) in enumerate(params_select):
            value_grid = np.full((unique_x3.size, unique_x4.size), np.nan, dtype=np.float32)
            for row, x3_value in enumerate(unique_x3):
                for col, x4_value in enumerate(unique_x4):
                    mask = (
                        np.isclose(x1, x1_value)
                        & np.isclose(x2, x2_value)
                        & np.isclose(x3, x3_value)
                        & np.isclose(x4, x4_value)
                    )
                    if np.any(mask):
                        value_grid[row, col] = values[mask][0]
            fig, axis = plt.subplots(figsize=(7.0, 5.6), constrained_layout=True)
            image = axis.imshow(
                value_grid, origin="lower", aspect="auto", cmap="magma", norm=norm
            )
            axis.set_xticks(
                np.arange(unique_x4.size), labels=[f"{v:g}" for v in unique_x4]
            )
            axis.set_yticks(
                np.arange(unique_x3.size), labels=[f"{v:g}" for v in unique_x3]
            )
            axis.tick_params(axis="x", labelrotation=40)
            axis.set_title(
                f"{param_name[0]}={float(x1_value):g}, "
                f"{param_name[1]}={float(x2_value):g}"
            )
            axis.set_xlabel(param_name[3])
            axis.set_ylabel(param_name[2])
            colorbar = fig.colorbar(image, ax=axis, shrink=0.88, pad=0.025)
            colorbar.set_label(metric_name)
            fig.suptitle(f"{metric_name} across the parameter space")
            save_publication_figure(
                fig,
                _output_path(
                    save_path,
                    f"error_distribution_{metric_name}_slice_{panel}.png",
                ),
            )
