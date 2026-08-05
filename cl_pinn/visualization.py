"""SCI 论文静态图的统一样式与导出工具。"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PUBLICATION_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "savefig.dpi": 400,
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

# 按常见双栏论文版心宽度直接出图，避免 LaTeX 二次缩放后字体变小。
DOUBLE_COLUMN_WIDTH_INCH = 7.2


def configure_publication_style() -> None:
    """为当前进程启用统一的论文绘图样式。"""
    mpl.rcParams.update(PUBLICATION_STYLE)


def save_publication_figure(fig, output_path, *, close=True) -> tuple[Path, Path]:
    """同时导出高分辨率 PNG 和可编辑矢量 PDF。"""
    output_path = Path(output_path)
    if output_path.suffix.lower() in {".png", ".pdf", ".svg", ".eps"}:
        output_path = output_path.with_suffix("")
    # 参数值常含小数点，不能把 ``a=0.001`` 误判成文件扩展名。
    png_path = Path(str(output_path) + ".png")
    pdf_path = Path(str(output_path) + ".pdf")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=400, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    if close:
        plt.close(fig)
    return png_path, pdf_path


def _finite_limits(*arrays) -> tuple[float, float]:
    values = np.concatenate(
        [np.asarray(array, dtype=np.float32).ravel() for array in arrays]
    )
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    lower, upper = float(values.min()), float(values.max())
    if np.isclose(lower, upper):
        padding = max(abs(lower) * 0.05, 1e-7)
        return lower - padding, upper + padding
    return lower, upper


def plot_scalar_triptych(
    predicted,
    reference,
    *,
    extent,
    output_path,
    figure_title,
    x_label,
    y_label,
    transpose=False,
):
    """绘制预测、参考解和绝对误差，并锁定可比色标。"""
    configure_publication_style()
    predicted = np.asarray(predicted, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if transpose:
        predicted = predicted.T
        reference = reference.T
    absolute_error = np.abs(predicted - reference)
    value_min, value_max = _finite_limits(predicted, reference)
    error_max = float(np.nanmax(absolute_error)) if absolute_error.size else 1.0
    if not np.isfinite(error_max) or error_max <= 0:
        error_max = 1.0

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.8, 3.55),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    value_norm = mpl.colors.Normalize(vmin=value_min, vmax=value_max)
    error_norm = mpl.colors.Normalize(vmin=0.0, vmax=error_max)
    images = [
        axes[0].imshow(
            predicted,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            norm=value_norm,
        ),
        axes[1].imshow(
            reference,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            norm=value_norm,
        ),
        axes[2].imshow(
            absolute_error,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="magma",
            norm=error_norm,
        ),
    ]
    for axis, title in zip(axes, ("Predicted", "Reference", "Absolute error")):
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.tick_params(direction="out", length=3.5, width=0.8)
    axes[0].set_ylabel(y_label)
    value_bar = fig.colorbar(images[0], ax=axes[:2], shrink=0.88, pad=0.02)
    value_bar.set_label("Solution value")
    error_bar = fig.colorbar(images[2], ax=axes[2], shrink=0.88, pad=0.02)
    error_bar.set_label("Absolute error")
    fig.suptitle(figure_title)
    save_publication_figure(fig, output_path)


def plot_surface_pair(
    x_grid,
    y_grid,
    predicted,
    reference,
    *,
    output_path,
    figure_title,
):
    """使用共享 z 轴与色标绘制两个可比较的三维曲面。"""
    configure_publication_style()
    predicted = np.asarray(predicted, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    value_min, value_max = _finite_limits(predicted, reference)
    norm = mpl.colors.Normalize(vmin=value_min, vmax=value_max)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH_INCH, 3.8),
        subplot_kw={"projection": "3d"},
        constrained_layout=True,
    )
    for axis, values, title in zip(
        axes, (predicted, reference), ("Predicted", "Reference")
    ):
        axis.plot_surface(
            x_grid,
            y_grid,
            values,
            cmap="viridis",
            norm=norm,
            linewidth=0,
            antialiased=True,
            rasterized=True,
        )
        axis.set_title(title)
        axis.set_xlabel(r"$x$")
        axis.set_ylabel(r"$y$")
        axis.set_zlabel(r"$u(x,y)$", labelpad=8)
        axis.set_zlim(value_min, value_max)
        axis.view_init(elev=28, azim=-125)
    scalar_mappable = mpl.cm.ScalarMappable(norm=norm, cmap="viridis")
    colorbar = fig.colorbar(scalar_mappable, ax=axes, shrink=0.72, pad=0.05)
    colorbar.set_label("Solution value")
    fig.suptitle(figure_title)
    save_publication_figure(fig, output_path)


def plot_field_comparison_grid(
    predicted_fields,
    reference_fields,
    *,
    component_labels,
    extent,
    output_path,
    figure_title,
    x_label=r"$x$",
    y_label=r"$y$",
):
    """将多分量场拆成独立三联图，避免论文版心内出现九宫格小字。"""
    predicted_fields = [
        np.asarray(field, dtype=np.float32) for field in predicted_fields
    ]
    reference_fields = [
        np.asarray(field, dtype=np.float32) for field in reference_fields
    ]
    if not (
        len(predicted_fields) == len(reference_fields) == len(component_labels)
    ):
        raise ValueError("Field and component-label counts must match.")

    output_path = Path(output_path)
    for index, (predicted, reference, component) in enumerate(
        zip(predicted_fields, reference_fields, component_labels)
    ):
        plot_scalar_triptych(
            predicted,
            reference,
            extent=extent,
            output_path=Path(str(output_path) + f"_component_{index}"),
            figure_title=f"{figure_title}: {component}",
            x_label=x_label,
            y_label=y_label,
        )
