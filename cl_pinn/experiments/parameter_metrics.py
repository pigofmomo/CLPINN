"""将完整参数网格误差拆分为“训练参数”和“未见测试参数”。"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np


def _parameter_key(parameter):
    return tuple(f"{float(value):.4e}" for value in parameter)


def _metric_columns(source, metric_count):
    header = source.read_text(encoding="utf-8", errors="replace").splitlines()[0].lower()
    common = []
    if "mse" in header:
        common.append("MSE")
    if "l2 relative error" in header:
        common.append("L2相对误差")
    if "max absolute error" in header:
        common.append("最大绝对误差")
    if "mean_residue" in header or "mean residue" in header:
        common.append("平均残差")
    if len(common) == metric_count:
        return common
    return [f"指标_{index + 1}" for index in range(metric_count)]


def load_training_parameters(run_dir):
    """优先读最终参数集，并兼容旧运行的 recording_config。"""
    run_dir = Path(run_dir)
    parameter_set = run_dir / "parameter_set.json"
    if parameter_set.exists():
        payload = json.loads(parameter_set.read_text(encoding="utf-8"))
        return np.asarray(payload.get("parameters", []), dtype=np.float32)

    recording_path = run_dir / "recording_config.json"
    if recording_path.exists():
        payload = json.loads(recording_path.read_text(encoding="utf-8"))
        parameters = payload.get("model", {}).get("initial_parameters")
        if parameters:
            return np.asarray(parameters, dtype=np.float32)

    active_path = run_dir / "active_search_record.json"
    if active_path.exists():
        steps = json.loads(active_path.read_text(encoding="utf-8")).get("steps", [])
        if steps:
            return np.asarray(steps[-1].get("parameters", []), dtype=np.float32)
    return np.empty((0, 0), dtype=np.float32)


def export_parameter_metrics(run_dir, *, force=False):
    """从旧格式 test_errors.txt 生成可审计的逐参数误差表。"""
    run_dir = Path(run_dir)
    source = run_dir / "test_errors.txt"
    output = run_dir / "逐参数误差.csv"
    summary_path = run_dir / "逐参数误差汇总.json"
    if not source.exists():
        return None
    if output.exists() and not force and output.stat().st_mtime >= source.stat().st_mtime:
        return output

    training_parameters = load_training_parameters(run_dir)
    if training_parameters.size == 0:
        return None
    if training_parameters.ndim == 1:
        training_parameters = training_parameters[:, None]
    parameter_dimension = training_parameters.shape[1]
    data = np.loadtxt(source, comments="#", ndmin=2).astype(np.float32, copy=False)
    if data.shape[1] <= parameter_dimension:
        return None
    # 旧文件末行是平均值，其参数列为 NaN。
    data = data[np.all(np.isfinite(data[:, :parameter_dimension]), axis=1)]
    training_keys = {_parameter_key(parameter) for parameter in training_parameters}
    parameter_columns = [f"参数_{index + 1}" for index in range(parameter_dimension)]
    metric_count = data.shape[1] - parameter_dimension
    metric_columns = _metric_columns(source, metric_count)
    fieldnames = ["角色", *parameter_columns, *metric_columns]
    rows = []
    for values in data:
        parameter = values[:parameter_dimension]
        row = {
            "角色": "训练参数" if _parameter_key(parameter) in training_keys else "测试参数"
        }
        row.update(zip(parameter_columns, map(float, parameter)))
        row.update(zip(metric_columns, map(float, values[parameter_dimension:])))
        rows.append(row)

    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "schema_version": 1,
        "source": source.name,
        "parameter_dimension": parameter_dimension,
        "selected_parameter_count": len(training_parameters),
        "unique_training_parameter_count": len(training_keys),
        "evaluated_parameter_count": len(rows),
        "metric_columns": metric_columns,
        "groups": {},
    }
    for role in ("训练参数", "测试参数"):
        selected = [row for row in rows if row["角色"] == role]
        role_summary = {"count": len(selected), "metrics": {}}
        for metric in metric_columns:
            values = np.asarray([row[metric] for row in selected], dtype=np.float32)
            values = values[np.isfinite(values)]
            role_summary["metrics"][metric] = {
                "mean": float(np.mean(values)) if values.size else None,
                "std": float(np.std(values)) if values.size else None,
                "max": float(np.max(values)) if values.size else None,
            }
        summary["groups"][role] = role_summary
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output


def export_tree(root, *, force=False):
    outputs = []
    for source in Path(root).rglob("test_errors.txt"):
        output = export_parameter_metrics(source.parent, force=force)
        if output is not None:
            outputs.append(output)
    return outputs


def summarize_tree(root, output_directory=None):
    """将各次运行的训练/测试参数误差跨种子汇总。"""
    root = Path(root)
    grouped = {}
    run_pattern = re.compile(r"run_(\d+)_seed_(-?\d+)$")
    for path in root.rglob("逐参数误差汇总.json"):
        match = run_pattern.match(path.parent.name)
        if match is None:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        method = path.parent.parent.name
        case = path.parent.parent.parent.parent.name
        for role, role_summary in payload.get("groups", {}).items():
            for metric, values in role_summary.get("metrics", {}).items():
                mean = values.get("mean")
                if mean is not None:
                    grouped.setdefault((case, method, role, metric), []).append(float(mean))

    rows = []
    for (case, method, role, metric), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float32)
        rows.append(
            {
                "案例": case,
                "方法": method,
                "参数角色": role,
                "指标": metric,
                "运行数": len(array),
                "跨种子均值": float(np.mean(array)),
                "跨种子标准差": float(np.std(array)),
            }
        )
    output_directory = Path(output_directory or root / "report")
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "训练与测试参数误差汇总.csv"
    fields = ["案例", "方法", "参数角色", "指标", "运行数", "跨种子均值", "跨种子标准差"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "# 训练与测试参数误差汇总",
        "",
        "| 案例 | 方法 | 参数角色 | 指标 | n | mean | std |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['案例']} | {row['方法']} | {row['参数角色']} | {row['指标']} | "
            f"{row['运行数']} | {row['跨种子均值']:.6g} | {row['跨种子标准差']:.6g} |"
        )
    md_path = output_directory / "训练与测试参数误差汇总.md"
    md_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return csv_path, md_path
