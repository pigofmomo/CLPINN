"""为已完成的 Schaffer 实验补生成代表参数预测图与逐参数指标。"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cl_pinn.experiments.param_pde.continuous_function.Schaffer_param import (
    evaluate_param,
    get_model,
    plot_param,
)
from cl_pinn.visualization import configure_publication_style, save_publication_figure


DEFAULT_PARAMETERS = (0.001, 0.01, 0.1, 0.5, 0.8, 1.0)
configure_publication_style()


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = []
    for path in run_dir.glob("model-*.pt"):
        match = re.search(r"model-(\d+)\.pt$", path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        raise FileNotFoundError(f"没有找到模型：{run_dir}")
    return max(checkpoints)[1]


def visualize_run(run_dir: Path, parameters) -> None:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = get_model(config)
    model.restore(str(_latest_checkpoint(run_dir)))
    output = run_dir / "代表参数可视化"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for requested in parameters:
        grid = np.asarray(model.data.paramdomain.grid_points, dtype=np.float32).reshape(-1)
        selected = float(grid[np.argmin(np.abs(grid - requested))])
        param = np.asarray([selected], dtype=np.float32)
        errors, predicted, reference = evaluate_param(
            model, param, ["mse", "l2 relative error", "max absolute error"]
        )
        plot_param(predicted, reference, str(output) + "/", param)
        rows.append(
            {
                "requested_parameter": requested,
                "grid_parameter": errors[0],
                "mse": errors[1],
                "l2_relative_error": errors[2],
                "max_absolute_error": errors[3],
            }
        )
    with (output / "代表参数指标.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _completed_runs(root: Path):
    run_dirs = sorted(path for path in root.rglob("run_*_seed_*") if path.is_dir())
    if root.is_dir() and re.fullmatch(r"run_\d+_seed_-?\d+", root.name):
        run_dirs.insert(0, root)
    return [
        path
        for path in run_dirs
        if (path / "config.json").exists()
        and (path / "test_errors.txt").exists()
        and any(path.glob("model-*.pt"))
    ]


def _aggregate(completed, output: Path) -> None:
    records = []
    for run_dir in completed:
        path = run_dir / "代表参数可视化" / "代表参数指标.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                records.append(
                    {
                        "method": run_dir.parent.name,
                        "seed": int(run_dir.name.rsplit("_", 1)[-1]),
                        **{key: float(value) for key, value in row.items()},
                    }
                )
    if not records:
        return
    output.mkdir(parents=True, exist_ok=True)
    grouped = {}
    metric_keys = ("mse", "l2_relative_error", "max_absolute_error")
    for row in records:
        key = (row["method"], row["grid_parameter"])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (method, parameter), rows in sorted(grouped.items()):
        item = {"method": method, "parameter": parameter, "count": len(rows)}
        for metric in metric_keys:
            values = np.asarray([row[metric] for row in rows], dtype=np.float32)
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values))
        summary.append(item)
    with (output / "代表参数指标汇总.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    labels = {
        "mse": "MSE",
        "l2_relative_error": "L2 relative error",
        "max_absolute_error": "Max absolute error",
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.3), constrained_layout=True)
    methods = sorted({row["method"] for row in summary})
    colors = ("#2878B5", "#D95319", "#3B9C55", "#8C56A8")
    for axis, metric in zip(axes, metric_keys):
        for color, method in zip(colors, methods):
            rows = [row for row in summary if row["method"] == method]
            x = np.asarray([row["parameter"] for row in rows], dtype=np.float32)
            mean = np.asarray([row[f"{metric}_mean"] for row in rows], dtype=np.float32)
            std = np.asarray([row[f"{metric}_std"] for row in rows], dtype=np.float32)
            lower_error = np.minimum(std, mean * 0.95)
            axis.errorbar(
                x,
                mean,
                yerr=np.vstack((lower_error, std)),
                fmt="o-",
                color=color,
                capsize=2.5,
                elinewidth=1.0,
                label=method,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel(r"Parameter $a$")
        axis.set_ylabel(labels[metric])
        axis.set_title(labels[metric])
        axis.grid(True, alpha=0.22, linewidth=0.7)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=len(methods), frameon=False)
    fig.suptitle("Representative-parameter performance (mean ± std)")
    save_publication_figure(fig, output / "代表参数性能对比.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="包含 run_*_seed_* 的实验目录")
    parser.add_argument(
        "--parameters",
        default=",".join(map(str, DEFAULT_PARAMETERS)),
        help="逗号分隔的代表参数；会自动对齐至最近的实验网格点",
    )
    parser.add_argument(
        "--wait-for-runs",
        type=int,
        default=0,
        help="等待至少指定数量的完整运行后再开始，用于后台自动收尾",
    )
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument(
        "--report-output",
        type=Path,
        help="同时调用 report_results 生成参数选择、loss 和 metric 过程图",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="只汇总已经生成的代表参数指标，不重新加载模型",
    )
    args = parser.parse_args(argv)
    parameters = [float(value) for value in args.parameters.split(",") if value.strip()]
    completed = _completed_runs(args.root)
    while args.wait_for_runs and len(completed) < args.wait_for_runs:
        print(
            f"等待实验完成：{len(completed)}/{args.wait_for_runs}，"
            f"{args.poll_seconds} 秒后复查。",
            flush=True,
        )
        time.sleep(max(5, args.poll_seconds))
        completed = _completed_runs(args.root)
    if not completed:
        raise FileNotFoundError(f"没有找到已完成运行：{args.root}")
    if args.report_output and not args.aggregate_only:
        from cl_pinn.experiments.report_results import generate

        generate(
            args.root,
            args.report_output,
            ["MSE", "L2相对误差", "最大绝对误差"],
        )
        print(f"过程图已生成：{args.report_output}", flush=True)
    if not args.aggregate_only:
        for index, run_dir in enumerate(completed, 1):
            print(f"[{index}/{len(completed)}] {run_dir}", flush=True)
            visualize_run(run_dir, parameters)
        print(f"已为 {len(completed)} 次运行生成代表参数图。")
    aggregate_output = args.report_output or args.root / "代表参数汇总"
    _aggregate(completed, aggregate_output)
    print(f"代表参数汇总已生成：{aggregate_output}")


if __name__ == "__main__":
    main()
