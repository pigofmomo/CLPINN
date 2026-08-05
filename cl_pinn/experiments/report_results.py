"""汇总 CL-PINN 实验，并生成可审计的中文报告与基础图形。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cl_pinn.visualization import configure_publication_style, save_publication_figure
from cl_pinn.experiments.parameter_metrics import (
    export_parameter_metrics,
    load_training_parameters,
    summarize_tree,
)


configure_publication_style()


RUN_PATTERN = re.compile(r"run_(?P<run>\d+)_seed_(?P<seed>-?\d+)$")
CONFIG_KEYS = (
    "random_seed",
    "bayesian_search_mode",
    "bayesian_random_state",
    "bayesian_kappa",
    "bayesian_n_iter",
    "bayesian_length_scale",
    "exp_coeff",
    "exp_coeff_dynamic",
    "resample_every",
    "num_params",
    "regularize",
    "layers",
    "adam_iterations",
    "lbfgs_iterations",
)


def _read_json(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _last_numeric_row(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([float(value) for value in line.split()])
        except ValueError:
            continue
    if not rows:
        return []
    return [float(value) for value in rows[-1] if math.isfinite(value)]


def _numeric_rows(path):
    rows = []
    if not path.exists():
        return np.empty((0, 0))
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([float(value) for value in line.split()])
        except ValueError:
            continue
    if not rows:
        return np.empty((0, 0))
    width = min(map(len, rows))
    return np.asarray([row[:width] for row in rows], dtype=np.float32)


def collect(root):
    runs = []
    for run_dir in sorted(path for path in root.rglob("run_*_seed_*") if path.is_dir()):
        match = RUN_PATTERN.match(run_dir.name)
        if match is None:
            continue
        method_dir = run_dir.parent
        case = (
            method_dir.parent.parent.name
            if method_dir.parent.name == "multi_params"
            else root.name
        )
        recording_config = _read_json(run_dir / "recording_config.json", {}) or {}
        config = dict(recording_config.get("experiment", {}))
        config.update(_read_json(run_dir / "config.json", {}) or {})
        search_config = recording_config.get("search", {})
        config.setdefault("bayesian_search_mode", search_config.get("mode"))
        config.setdefault("bayesian_random_state", search_config.get("random_state"))
        config.setdefault("bayesian_kappa", search_config.get("kappa"))
        config.setdefault("bayesian_n_iter", search_config.get("n_iter"))
        record = _read_json(run_dir / "active_search_record.json", {}) or {}
        search_steps = record.get("steps", [])
        trace_path = run_dir / "search_trace.jsonl"
        if not search_steps and trace_path.exists():
            search_steps = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        complete = bool(
            (run_dir / "config.json").exists()
            and (run_dir / "test_errors.txt").exists()
            and any(run_dir.glob("model-*.pt"))
        )
        runs.append(
            {
                "case": case,
                "method": method_dir.name,
                "run": int(match.group("run")),
                "seed": int(match.group("seed")),
                "path": run_dir,
                "config": config,
                "metrics": _last_numeric_row(run_dir / "test_errors.txt"),
                "search_steps": search_steps,
                "recording_config": recording_config,
                "training_parameters": load_training_parameters(run_dir),
                "complete": complete,
            }
        )
    return runs


def summarize(runs, metric_names):
    grouped = defaultdict(list)
    for run in runs:
        grouped[(run["case"], run["method"])].append(run)
    rows = []
    for (case, method), method_runs in sorted(grouped.items()):
        width = max((len(run["metrics"]) for run in method_runs), default=0)
        for index in range(width):
            values = [
                run["metrics"][index]
                for run in method_runs
                if index < len(run["metrics"]) and math.isfinite(run["metrics"][index])
            ]
            if not values:
                continue
            values_array = np.asarray(values, dtype=np.float32)
            mean = float(np.mean(values_array))
            std = float(np.std(values_array))
            rows.append(
                {
                    "case": case,
                    "method": method,
                    "metric_index": index,
                    "metric": metric_names[index] if index < len(metric_names) else f"metric_{index}",
                    "count": len(values),
                    "mean": mean,
                    "std": std,
                    "cv": std / mean if mean != 0 else None,
                    "min": float(np.min(values_array)),
                    "max": float(np.max(values_array)),
                    "std_gt_mean": bool(mean > 0 and std > mean),
                }
            )
    return rows


def _write_csv(path, rows, fieldnames=None):
    if not rows and not fieldnames:
        return
    fieldnames = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_rows(runs):
    rows = []
    for run in runs:
        row = {
            "case": run["case"],
            "method": run["method"],
            "run": run["run"],
            "seed": run["seed"],
            "complete": run["complete"],
            "metrics": json.dumps(run["metrics"], separators=(",", ":")),
            "search_step_count": len(run["search_steps"]),
            "relative_path": str(run["path"]),
        }
        for key in CONFIG_KEYS:
            row[key] = json.dumps(run["config"].get(key), separators=(",", ":"))
        rows.append(row)
    return rows


def _plot_metrics(summary, output):
    by_metric = defaultdict(list)
    for row in summary:
        by_metric[(row["metric_index"], row["metric"])].append(row)
    for (index, name), rows in by_metric.items():
        rows.sort(key=lambda row: (row["case"], row["method"]))
        means = np.asarray([row["mean"] for row in rows])
        stds = np.asarray([row["std"] for row in rows])
        fig, ax = plt.subplots(
            figsize=(max(8.5, len(rows) * 1.05), 5.4), constrained_layout=True
        )
        ax.errorbar(
            range(len(rows)), means, yerr=stds, fmt="o", capsize=5, capthick=1.4
        )
        labels = [f"{row['case']}/{row['method']}" for row in rows]
        plot_name = name if name.isascii() else f"metric_{index}"
        ax.set_xticks(range(len(rows)), labels, rotation=35, ha="right")
        ax.set_ylabel(plot_name)
        ax.set_title(f"Mean ± std: {plot_name}")
        if np.all(means > 0):
            ax.set_yscale("log")
        ax.grid(True, alpha=0.22, linewidth=0.7)
        save_publication_figure(fig, output / f"指标_{index:02d}_{name}.png")


def _plot_training(run, output):
    data = _numeric_rows(run["path"] / "loss.dat")
    if data.shape[1] < 2:
        return
    recording = run.get("recording_config", {})
    training_stages = recording.get("training_stages", [])
    compile_stages = recording.get("compile_stages", [])
    loss_count = 0
    for stage in training_stages:
        loss_count = max(loss_count, len(stage.get("final_train_loss_components", [])))
    metric_names = []
    for stage in compile_stages:
        if stage.get("metrics"):
            metric_names = list(stage["metrics"])
            break

    # loss.dat: step | loss_train components | loss_test components | metrics_test
    remaining = data.shape[1] - 1
    if loss_count <= 0:
        loss_count = max(1, (remaining - len(metric_names)) // 2)
    metric_count = max(0, remaining - 2 * loss_count)
    if len(metric_names) < metric_count:
        metric_names.extend(
            f"metric_{index + 1}" for index in range(len(metric_names), metric_count)
        )
    metric_names = metric_names[:metric_count]

    steps = data[:, 0]
    train_loss = np.sum(data[:, 1 : 1 + loss_count], axis=1)
    test_loss = np.sum(data[:, 1 + loss_count : 1 + 2 * loss_count], axis=1)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    for values, label, color in (
        (train_loss, "Train loss", "#2878B5"),
        (test_loss, "Test loss", "#D95319"),
    ):
        mask = np.isfinite(values) & (values > 0)
        if np.any(mask):
            ax.plot(steps[mask], values[mask], label=label, color=color)
    for transition in recording.get("optimizer_transitions", []):
        iteration = transition.get("iteration")
        if iteration is not None:
            ax.axvline(float(iteration), color="#777777", linestyle="--", linewidth=1.0)
            ax.annotate(
                "L-BFGS",
                (float(iteration), 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=10,
                color="#555555",
            )
    ax.set_yscale("log")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss history: {run['case']}/{run['method']} seed={run['seed']}")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    save_publication_figure(
        fig, output / f"损失变化_{run['case']}_{run['method']}_seed{run['seed']}.png"
    )

    if metric_count <= 0:
        return
    columns = min(3, metric_count)
    rows = math.ceil(metric_count / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(8.2, 3.15 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    metric_start = 1 + 2 * loss_count
    for index, (axis, name) in enumerate(zip(axes.flat, metric_names)):
        values = data[:, metric_start + index]
        mask = np.isfinite(values)
        axis.plot(steps[mask], values[mask], color="#2878B5")
        positive = values[mask & (values > 0)]
        if positive.size == np.count_nonzero(mask) and _use_log_scale(positive):
            axis.set_yscale("log")
        axis.set_xlabel("Training step")
        axis.set_ylabel(name)
        axis.set_title(name)
        axis.grid(True, alpha=0.22, linewidth=0.7)
    for axis in axes.flat[metric_count:]:
        axis.set_visible(False)
    fig.suptitle(
        f"Test metrics: {run['case']}/{run['method']} seed={run['seed']}"
    )
    save_publication_figure(
        fig, output / f"指标变化_{run['case']}_{run['method']}_seed{run['seed']}.png"
    )


def _plot_static_parameters(run, output):
    """UNI/FIX 只画最终固定的训练参数集。"""
    parameters = np.asarray(run.get("training_parameters"), dtype=np.float32)
    if parameters.size == 0:
        return
    if parameters.ndim == 1:
        parameters = parameters[:, None]
    dimension = parameters.shape[1]
    if dimension == 1:
        fig, ax = plt.subplots(figsize=(8.2, 2.8), constrained_layout=True)
        ax.scatter(parameters[:, 0], np.ones(len(parameters)), s=45, color="#2878B5")
        ax.set_xlabel(r"Parameter $\theta_1$")
        ax.set_yticks([])
        ax.set_ylim(0.92, 1.08)
        if _use_log_scale(parameters[:, 0]):
            ax.set_xscale("log")
        ax.grid(axis="x", alpha=0.22, linewidth=0.7)
    elif dimension == 2:
        fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
        ax.scatter(parameters[:, 0], parameters[:, 1], s=42, color="#2878B5")
        ax.set_xlabel(r"Parameter $\theta_1$")
        ax.set_ylabel(r"Parameter $\theta_2$")
        if _use_log_scale(parameters[:, 0]):
            ax.set_xscale("log")
        if _use_log_scale(parameters[:, 1]):
            ax.set_yscale("log")
        ax.grid(True, alpha=0.22, linewidth=0.7)
    else:
        return
    ax.set_title(
        f"Fixed training parameters: {run['case']}/{run['method']} seed={run['seed']}"
    )
    save_publication_figure(
        fig, output / f"固定参数分布_{run['case']}_{run['method']}_seed{run['seed']}.png"
    )


def _parameter_set(item):
    """读取某次搜索后的完整参数集。"""
    parameters = item.get("parameters")
    if not parameters:
        parameters = [entry.get("parameter") for entry in item.get("sample_counts", [])]
    parameters = [value for value in (parameters or []) if value is not None]
    if not parameters:
        return np.empty((0, 0), dtype=np.float32)
    values = np.asarray(parameters, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    return values


def _parameter_vector(value):
    if value is None:
        return None
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _parameter_key(value):
    """用搜索记录的四位科学计数精度对齐参数。"""
    return tuple(f"{float(component):.4e}" for component in value)


def _sample_count_map(item):
    result = {}
    for entry in item.get("sample_counts", []):
        parameter = _parameter_vector(entry.get("parameter"))
        if parameter is not None:
            result[_parameter_key(parameter)] = int(entry.get("count", 0))
    return result


def _initial_parameters(first_item, first_parameters):
    """首条记录已包含首个新点，反推 step=0 的初始角点。"""
    selected = first_item.get("search", {}).get("selection", {}).get("new", {})
    new_parameter = _parameter_vector(selected.get("parameter"))
    if new_parameter is None or first_parameters.size == 0:
        return first_parameters.copy()
    removed = False
    corners = []
    for parameter in first_parameters:
        if not removed and _parameter_key(parameter) == _parameter_key(new_parameter):
            removed = True
            continue
        corners.append(parameter)
    if not corners:
        return np.empty((0, first_parameters.shape[1]), dtype=np.float32)
    return np.asarray(corners, dtype=np.float32)


def _parameter_events(steps):
    """仅保留参数新增或稠密/稀疏回放状态发生变化的时刻。"""
    first_parameters = _parameter_set(steps[0])
    if first_parameters.size == 0:
        return [], np.empty((0, 0), dtype=np.float32)
    corners = _initial_parameters(steps[0], first_parameters)
    events = [{"step": 0, "parameters": corners, "replayed": []}]
    previous_keys = {_parameter_key(value) for value in corners}
    previous_counts = {
        key: count
        for key, count in _sample_count_map(steps[0]).items()
        if key in previous_keys
    }

    for item in steps:
        parameters = _parameter_set(item)
        if parameters.size == 0:
            continue
        keys = {_parameter_key(value) for value in parameters}
        counts = _sample_count_map(item)
        replayed = [
            parameter
            for parameter in parameters
            if _parameter_key(parameter) in previous_counts
            and counts.get(_parameter_key(parameter), 0)
            > previous_counts[_parameter_key(parameter)]
        ]
        parameters_changed = keys != previous_keys
        replay_changed = bool(replayed)

        # 兼容没有 sample_counts 的旧记录：按 ReplayBuffer 的决策条件推断。
        if not counts and not parameters_changed:
            selection = item.get("search", {}).get("selection", {})
            new = selection.get("new", {})
            replay = selection.get("replayed", {})
            replaceable = selection.get("replaceable", {})
            replay_parameter = _parameter_vector(replay.get("parameter"))
            if (
                replay_parameter is not None
                and replay.get("score") is not None
                and replaceable.get("score") is not None
                and float(replay["score"]) > float(replaceable["score"])
                and float(replay["score"]) >= float(new.get("score", -np.inf))
            ):
                replayed = [replay_parameter]
                replay_changed = True

        if parameters_changed or replay_changed:
            events.append(
                {
                    "step": int(item.get("step", 0)),
                    "parameters": parameters,
                    "replayed": replayed,
                }
            )
        previous_keys = keys
        previous_counts = counts
    return events, corners


def _use_log_scale(values):
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    return bool(values.size and np.all(values > 0) and values.max() / values.min() >= 100)


def _plot_parameter_events_1d(run, output, events, corners):
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    corner_keys = {_parameter_key(value) for value in corners}
    all_values = []
    for event in events:
        step = event["step"]
        parameters = event["parameters"]
        all_values.extend(parameters[:, 0].tolist())
        ax.axvline(step, color="#D5D9DE", linewidth=0.8, zorder=0)
        regular = [value[0] for value in parameters if _parameter_key(value) not in corner_keys]
        corner_values = [value[0] for value in parameters if _parameter_key(value) in corner_keys]
        if regular:
            ax.scatter([step] * len(regular), regular, s=28, color="#2878B5", zorder=2)
        if corner_values:
            ax.scatter(
                [step] * len(corner_values), corner_values, s=42, marker="s",
                facecolors="white", edgecolors="#333333", linewidths=1.2, zorder=3,
            )
        if event["replayed"]:
            replay_values = [value[0] for value in event["replayed"]]
            ax.scatter(
                [step] * len(replay_values), replay_values, s=52, marker="D",
                color="#D95319", edgecolors="white", linewidths=0.6, zorder=4,
            )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Parameter value")
    ax.set_title(f"Parameter-space evolution: {run['case']}/{run['method']} seed={run['seed']}")
    if _use_log_scale(all_values):
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    legend_handles = [
            Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor="#333333", label="Initial corner"),
            Line2D([], [], marker="o", linestyle="", color="#2878B5", label="Active parameter"),
    ]
    if any(event["replayed"] for event in events):
        legend_handles.append(
            Line2D([], [], marker="D", linestyle="", color="#D95319", label="Replayed parameter")
        )
    fig.legend(
        handles=legend_handles,
        loc="outside lower center", ncol=len(legend_handles), frameon=False,
    )
    save_publication_figure(
        fig, output / f"参数选择顺序_{run['case']}_{run['method']}_seed{run['seed']}.png"
    )


def _plot_parameter_events_2d(run, output, events, corners):
    """二维参数每次变更画一张参数空间快照，每页最多 9 个子图。"""
    page_size = 9
    corner_keys = {_parameter_key(value) for value in corners}
    combined = np.vstack([event["parameters"] for event in events if event["parameters"].size])
    x_log = _use_log_scale(combined[:, 0])
    y_log = _use_log_scale(combined[:, 1])
    page_count = math.ceil(len(events) / page_size)
    for page_index in range(page_count):
        page = events[page_index * page_size : (page_index + 1) * page_size]
        columns = 3
        rows = math.ceil(len(page) / columns)
        fig, axes = plt.subplots(
            rows, columns, figsize=(8.2, 2.75 * rows), squeeze=False,
            sharex=True, sharey=True, constrained_layout=True,
        )
        for axis, event in zip(axes.flat, page):
            parameters = event["parameters"]
            regular = np.asarray(
                [value for value in parameters if _parameter_key(value) not in corner_keys],
                dtype=np.float32,
            )
            corner_values = np.asarray(
                [value for value in parameters if _parameter_key(value) in corner_keys],
                dtype=np.float32,
            )
            if regular.size:
                axis.scatter(regular[:, 0], regular[:, 1], s=25, color="#2878B5", zorder=2)
            if corner_values.size:
                axis.scatter(
                    corner_values[:, 0], corner_values[:, 1], s=38, marker="s",
                    facecolors="white", edgecolors="#333333", linewidths=1.1, zorder=3,
                )
            replayed = np.asarray(event["replayed"], dtype=np.float32)
            if replayed.size:
                replayed = replayed.reshape(-1, 2)
                axis.scatter(
                    replayed[:, 0], replayed[:, 1], s=48, marker="D",
                    color="#D95319", edgecolors="white", linewidths=0.6, zorder=4,
                )
            axis.set_title(f"Step {event['step']}", fontsize=12)
            axis.grid(True, alpha=0.18, linewidth=0.6)
            if x_log:
                axis.set_xscale("log")
            if y_log:
                axis.set_yscale("log")
            axis.set_xlabel(r"Parameter $\theta_1$")
            axis.set_ylabel(r"Parameter $\theta_2$")
        for axis in axes.flat[len(page) :]:
            axis.set_visible(False)
        fig.suptitle(
            f"Parameter-space snapshots: {run['case']}/{run['method']} seed={run['seed']}"
        )
        legend_handles = [
                Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor="#333333", label="Initial corner"),
                Line2D([], [], marker="o", linestyle="", color="#2878B5", label="Active parameter"),
        ]
        if any(event["replayed"] for event in page):
            legend_handles.append(
                Line2D([], [], marker="D", linestyle="", color="#D95319", label="Replayed parameter")
            )
        fig.legend(
            handles=legend_handles,
            loc="outside lower center", ncol=len(legend_handles), frameon=False,
        )
        suffix = "" if page_count == 1 else f"_第{page_index + 1:02d}页"
        save_publication_figure(
            fig,
            output / f"参数选择顺序_{run['case']}_{run['method']}_seed{run['seed']}{suffix}.png",
        )


def _plot_search(run, output):
    steps = run["search_steps"]
    if not steps:
        return
    x, score, mean, std = [], [], [], []
    for item in steps:
        selected = item.get("search", {}).get("selection", {}).get("new", {})
        parameter = selected.get("parameter")
        if parameter is None:
            continue
        x.append(item["step"])
        score.append(selected.get("score", np.nan))
        candidate = next(
            (
                value
                for value in item.get("search", {}).get("candidates", [])
                if value.get("parameter") == parameter
            ),
            {},
        )
        mean.append(candidate.get("mean", np.nan))
        std.append(candidate.get("std", np.nan))
    if not x:
        return

    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    ax.plot(x, score, "o-", label="selected score")
    if np.any(np.isfinite(mean)):
        ax.plot(x, mean, "s--", label="GP mean")
    if np.any(np.isfinite(std)):
        ax.plot(x, std, "^--", label="GP std")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Search diagnostic")
    ax.set_title(f"Search: {run['case']}/{run['method']} seed={run['seed']}")
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False)
    save_publication_figure(
        fig, output / f"搜索诊断_{run['case']}_{run['method']}_seed{run['seed']}.png"
    )

    events, corners = _parameter_events(steps)
    if not events:
        return
    dimension = events[0]["parameters"].shape[1]
    if dimension == 1:
        _plot_parameter_events_1d(run, output, events, corners)
    elif dimension == 2:
        _plot_parameter_events_2d(run, output, events, corners)


def _write_markdown(path, runs, summary):
    unstable = [row for row in summary if row["std_gt_mean"]]
    complete = [run for run in runs if run["complete"]]
    incomplete = [run for run in runs if not run["complete"]]
    lines = [
        "# 实验结果汇总",
        "",
        f"- 发现运行目录：{len(runs)}",
        f"- 完整运行数：{len(complete)}",
        f"- 不完整运行数：{len(incomplete)}",
        f"- 案例-方法组合数：{len(set((run['case'], run['method']) for run in runs))}",
        f"- `std > mean` 的指标数：{len(unstable)}",
        "- 所有统计均由逐运行 `test_errors.txt` 重新计算，不读取旧的 `summarize_result.json`。",
        "",
        "## 数据完整性",
        "",
        *(
            [f"- `{run['case']}/{run['method']}/{run['path'].name}`：缺少配置、模型或测试结果。" for run in incomplete]
            or ["- 所有运行目录均完整。"]
        ),
        "",
        "## 运行与参数",
        "",
        "| 案例 | 方法 | run | seed | 搜索步骤 | BO 模式 | kappa | n_iter | BO random_state |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for run in runs:
        config = run["config"]
        lines.append(
            f"| {run['case']} | {run['method']} | {run['run']} | {run['seed']} | {len(run['search_steps'])} | "
            f"{config.get('bayesian_search_mode', '')} | {config.get('bayesian_kappa', '')} | "
            f"{config.get('bayesian_n_iter', '')} | {config.get('bayesian_random_state', '')} |"
        )
    lines.extend(
        [
            "",
            "## 指标统计",
            "",
            "| 案例 | 方法 | 指标 | n | mean | std | std/mean | std>mean |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary:
        cv = "" if row["cv"] is None else f"{row['cv']:.4g}"
        lines.append(
            f"| {row['case']} | {row['method']} | {row['metric']} | {row['count']} | "
            f"{row['mean']:.6g} | {row['std']:.6g} | {cv} | "
            f"{'是' if row['std_gt_mean'] else '否'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate(root, output, metric_names):
    runs = collect(root)
    if not runs:
        raise FileNotFoundError(f"没有找到运行目录：{root}")
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(runs, metric_names)
    run_rows = _run_rows(runs)
    _write_csv(output / "运行明细.csv", run_rows)
    _write_csv(output / "指标统计.csv", summary)
    (output / "实验汇总.json").write_text(
        json.dumps({"runs": run_rows, "metrics": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown(output / "实验汇总.md", runs, summary)
    _plot_metrics(summary, output)
    for run in runs:
        export_parameter_metrics(run["path"])
        _plot_training(run, output)
        if run["method"] in {"uniform", "fixed"}:
            _plot_static_parameters(run, output)
        else:
            _plot_search(run, output)
    summarize_tree(root, output)
    return runs, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="实验根目录")
    parser.add_argument("--output", type=Path, help="报告输出目录，默认 ROOT/report")
    parser.add_argument(
        "--metric-names",
        default="",
        help="按 test_errors.txt 有效列顺序给出逗号分隔名称",
    )
    args = parser.parse_args(argv)
    output = args.output or args.root / "report"
    names = [name.strip() for name in args.metric_names.split(",") if name.strip()]
    runs, summary = generate(args.root, output, names)
    print(f"已汇总 {len(runs)} 次运行、{len(summary)} 行指标：{output}")


if __name__ == "__main__":
    main()
