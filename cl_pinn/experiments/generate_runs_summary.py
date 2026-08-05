"""从统一 runs 目录自动生成论文风格表格、CSV/JSON 和中文 Markdown。"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np

from cl_pinn.paths import RUNS_ROOT


EQUATIONS = {
    "schaffer": {"title": "Schaffer 连续函数", "param_dim": 1, "metrics": [(0, "MSE", 1e4), (1, "L2-rel", 1e2)]},
    "burgers": {"title": "Burgers 方程", "param_dim": 1, "metrics": [(0, "MSE", 1e4), (1, "L2-rel", 1e2)]},
    "allen_cahn": {"title": "Allen--Cahn 方程", "param_dim": 2, "metrics": [(0, "MSE", 1e4), (1, "L2-rel", 1e2)]},
    "kovasznay": {
        "title": "Kovasznay 流动", "param_dim": 1,
        "metrics": [(0, "MSE-u", 1e4), (1, "MSE-v", 1e4), (2, "MSE-p", 1e4), (3, "L2-u", 1e2), (4, "L2-v", 1e2), (5, "L2-p", 1e2)],
    },
    "poisson_boltzmann": {"title": "Poisson--Boltzmann 方程", "param_dim": 4, "metrics": [(0, "MSE", 1e4), (1, "L2-rel", 1e2)]},
}
METHODS = {
    "single_param": "PINN", "uni": "UNI", "fix": "FIX", "ag": "AG",
    "ac": "AC", "acr": "ACR", "acr2": "ACR2",
}
RUN_PATTERN = re.compile(r"run_(\d+)_seed_(-?\d+)$")


def _image_reference(label, relative_path):
    """尖括号可防止旧图片文件名中的括号截断 Markdown 链接。"""
    return f"![{label}](<{relative_path}>)"


def _groups(source: Path):
    groups = {}
    if not source.exists():
        return groups
    for result in source.rglob("test_errors.txt"):
        match = RUN_PATTERN.match(result.parent.name)
        if match is None:
            continue
        relative = result.relative_to(source)
        group = "." if relative.parts[0].startswith("run_") else relative.parts[0]
        groups.setdefault(group, []).append(result.parent)
    return groups


def _best_group(source: Path):
    groups = _groups(source)
    if not groups:
        return None, []
    name, runs = max(
        groups.items(),
        key=lambda item: (len(item[1]), max(path.stat().st_mtime for path in item[1])),
    )
    return name, sorted(runs)


def _select_runs(method_root: Path):
    new_group, new_runs = _best_group(method_root / "新版复现")
    old_group, old_runs = _best_group(method_root / "投稿历史")
    if len(new_runs) >= 3:
        return "新版复现", new_group, new_runs, new_runs, old_runs
    if old_runs:
        return "投稿历史", old_group, old_runs, new_runs, old_runs
    return "新版复现", new_group, new_runs, new_runs, old_runs


def _summarize_runs(runs, spec):
    values, seeds, times = [], [], []
    for run in runs:
        data = np.loadtxt(run / "test_errors.txt", comments="#", ndmin=2)
        aggregate = data[-1, spec["param_dim"] :]
        values.append(aggregate)
        match = RUN_PATTERN.match(run.name)
        seeds.append(int(match.group(2)) if match else None)
        config_path = run / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            adam, lbfgs = config.get("train_time_adam"), config.get("train_time_lbfgs")
            if adam is not None and lbfgs is not None:
                times.append(float(adam) + float(lbfgs))
    array = np.asarray(values, dtype=np.float64)
    metrics = {}
    for index, name, scale in spec["metrics"]:
        if index < array.shape[1]:
            scaled = array[:, index] * scale
            metrics[name] = {
                "mean": float(np.mean(scaled)), "std": float(np.std(scaled)),
                "scale": scale,
            }
    return {
        "count": len(runs), "seeds": seeds, "metrics": metrics,
        "time_mean_seconds": float(np.mean(times)) if times else None,
        "time_std_seconds": float(np.std(times)) if times else None,
    }


def _empty_result():
    return {"count": 0, "seeds": [], "metrics": {}}


def _table_rows(results, spec, *, include_source=False):
    rows = []
    for method, display in METHODS.items():
        if method == "single_param":
            continue
        result = results.get(method, _empty_result())
        row = {"方法": display, "n": result["count"], "seeds": json.dumps(result["seeds"])}
        if include_source:
            row["数据源"] = result.get("source", "")
        time_mean = result.get("time_mean_seconds")
        time_std = result.get("time_std_seconds")
        row["单次训练耗时(s)"] = (
            ""
            if time_mean is None
            else f"{time_mean:.1f} ± {(time_std or 0.0):.1f}"
        )
        for metric, values in result["metrics"].items():
            row[metric] = f"{values['mean']:.3f} ± {values['std']:.3f}"
        rows.append(row)
    fields = ["方法"]
    if include_source:
        fields.append("数据源")
    fields.extend(["n", "seeds", "单次训练耗时(s)", *[name for _, name, _ in spec["metrics"]]])
    return rows, fields


def _append_markdown_table(lines, title, rows, fields, empty_message):
    lines.extend([f"## {title}", ""])
    populated = [row for row in rows if int(row.get("n", 0)) > 0]
    if not populated:
        lines.extend([f"- {empty_message}", ""])
        return
    lines.extend([
        "| " + " | ".join(fields) + " |",
        "|" + "|".join(["---"] * len(fields)) + "|",
    ])
    for row in populated:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    lines.append("")


def _representative_images(equation_root: Path, output: Path, limit=4):
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_file():
            path.unlink()
    selected = []
    for method in ("single_param", "acr2", "acr", "ag", "ac"):
        candidates = sorted(
            path for path in (equation_root / method).rglob("*.png")
            if "loss" not in path.name.lower()
        )
        if not candidates:
            continue
        priorities = sorted(
            candidates,
            key=lambda path: (
                "error" not in path.name.lower(),
                "run_0" not in str(path),
                len(path.name),
            ),
        )
        source = priorities[0]
        destination = output / f"{method}_{source.name}"
        if not destination.exists():
            shutil.copy2(source, destination)
        selected.append(destination)
        if len(selected) >= limit:
            break
    return selected


def generate_equation(equation_root: Path, equation: str):
    spec = EQUATIONS[equation]
    summary_root = equation_root / "汇总"
    summary_root.mkdir(parents=True, exist_ok=True)
    payload = {"equation": equation, "title": spec["title"], "methods": {}}
    current_results, historical_results, new_results = {}, {}, {}
    for method, display in METHODS.items():
        method_root = equation_root / method
        if method == "single_param":
            historical_count = len(list((method_root / "投稿历史").rglob("config.json")))
            new_count = len(list((method_root / "新版复现").rglob("config.json")))
            payload["methods"][method] = {"historical_count": historical_count, "new_count": new_count}
            continue
        source, batch, runs, new_runs, old_runs = _select_runs(method_root)
        result = _summarize_runs(runs, spec) if runs else _empty_result()
        historical = _summarize_runs(old_runs, spec) if old_runs else _empty_result()
        reproduced = _summarize_runs(new_runs, spec) if new_runs else _empty_result()
        result.update({"source": source, "batch": batch, "new_run_count": len(new_runs), "historical_run_count": len(old_runs)})
        result["historical"] = historical
        result["new"] = reproduced
        payload["methods"][method] = result
        current_results[method] = result
        historical_results[method] = historical
        new_results[method] = reproduced

    rows, fields = _table_rows(current_results, spec, include_source=True)
    historical_rows, historical_fields = _table_rows(historical_results, spec)
    new_rows, new_fields = _table_rows(new_results, spec)
    with (summary_root / "结果统计.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (summary_root / "结果统计.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    images = _representative_images(equation_root, summary_root / "代表性图片")
    single = payload["methods"]["single_param"]
    lines = [
        f"# {spec['title']}实验结果汇总", "",
        "## 数据口径", "",
        "- 主表优先采用至少 3 次的新版复现；新版不足 3 次时使用投稿历史结果。",
        "- 论文旧表始终只读取投稿历史，新版复现表始终只读取重构后的实验，两者不混算。",
        f"- Single-parameter PINN：投稿历史 {single['historical_count']} 组，新版复现 {single['new_count']} 组。",
        "- MSE 按论文表格乘以 `10⁴`，L2 relative error 乘以 `10²`。", "",
        "- 单次训练耗时为 `train_time_adam + train_time_lbfgs` 的均值与标准差；同卡并行批次仅用于估算，不作为正式测速。", "",
    ]
    _append_markdown_table(
        lines, "论文旧表（投稿历史）", historical_rows, historical_fields,
        "没有找到投稿历史结果。",
    )
    _append_markdown_table(
        lines, "新版复现表", new_rows, new_fields,
        "尚未运行新版复现实验。",
    )
    _append_markdown_table(
        lines, "当前主表（用于返修）", rows, fields,
        "暂无可用结果。",
    )
    diagnostic = summary_root / "AC_ACR_ACR2复现差异诊断.md"
    if equation == "schaffer" and diagnostic.exists():
        lines.extend([
            "## 专项诊断", "",
            "- [查看 AC、ACR、ACR2 复现差异诊断](AC_ACR_ACR2复现差异诊断.md)", "",
        ])
    lines.extend(["## 代表性图片", ""])
    if images:
        for image in images:
            lines.extend([
                f"### {image.stem}", "",
                _image_reference(image.stem, f"代表性图片/{image.name}"), "",
            ])
    else:
        lines.append("- 暂无可用图片。")
    (summary_root / "结果汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload, images


def generate_all(runs_root: Path):
    root_lines = ["# 五个案例实验总汇总", "", "本文档由 `generate_runs_summary.py` 自动生成。", ""]
    main_results = runs_root / "main_results"
    root_images = main_results / "代表性图片"
    root_images.mkdir(parents=True, exist_ok=True)
    for path in root_images.iterdir():
        if path.is_file():
            path.unlink()
    for equation, spec in EQUATIONS.items():
        payload, images = generate_equation(main_results / equation, equation)
        root_lines.extend([
            f"## {spec['title']}", "",
            f"- [查看详细结果]({equation}/汇总/结果汇总.md)", "",
        ])
        compact_metrics = [name for _, name, _ in spec["metrics"][:2]]
        compact_fields = ["方法", "数据源", "n", "单次训练耗时(s)", *compact_metrics]
        root_lines.extend([
            "| " + " | ".join(compact_fields) + " |",
            "|" + "|".join(["---"] * len(compact_fields)) + "|",
        ])
        for method, display in METHODS.items():
            if method == "single_param":
                continue
            result = payload["methods"][method]
            time_mean = result.get("time_mean_seconds")
            time_std = result.get("time_std_seconds")
            time_text = (
                ""
                if time_mean is None
                else f"{time_mean:.1f} ± {(time_std or 0.0):.1f}"
            )
            values = [display, result.get("source", ""), str(result.get("count", 0)), time_text]
            for metric in compact_metrics:
                item = result.get("metrics", {}).get(metric)
                values.append(
                    "" if item is None else f"{item['mean']:.3f} ± {item['std']:.3f}"
                )
            root_lines.append("| " + " | ".join(values) + " |")
        root_lines.append("")
        if images:
            representative = next(
                (image for image in images if image.name.startswith("acr2_")), images[0]
            )
            destination = root_images / f"{equation}_{representative.name}"
            if not destination.exists():
                shutil.copy2(representative, destination)
            root_lines.extend([
                _image_reference(spec["title"], f"代表性图片/{destination.name}"), "",
            ])
    destination = main_results / "总结果汇总.md"
    destination.write_text("\n".join(root_lines) + "\n", encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    args = parser.parse_args(argv)
    print(generate_all(args.runs_root.resolve()))


if __name__ == "__main__":
    main()
