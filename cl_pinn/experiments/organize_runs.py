"""一次性旧结果整理器；按当前五类布局幂等补齐五方程历史入口。"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


EQUATIONS = {
    "schaffer": "continuous_function",
    "burgers": "Burgers",
    "allen_cahn": "Allen-Cahn",
    "kovasznay": "Kovasznay",
    "poisson_boltzmann": "Poisson",
}
METHODS = {
    "single_param": "single_param",
    "uni": "uniform",
    "fix": "fixed",
    "ag": "active_greedy",
    "ac": "active_cl",
    "acr": "active_cl_replay",
    "acr2": "active_cl_replay_regularize",
}


def _copy_archive_tree(source: Path, destination: Path):
    """以硬链接文件复制目录树，同时保留原始归档且不创建软链接。"""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "README.md").write_text(
            "# 待补实验\n\n归档中未找到该类实验结果，后续运行后放入本目录。\n",
            encoding="utf-8",
        )
        return
    shutil.copytree(source, destination, copy_function=os.link, symlinks=False)


def _hardlink_tree(source: Path, destination: Path):
    """对新版复现建立独立目录项，不重复占用模型文件空间。"""
    if destination.exists() or not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, copy_function=os.link, symlinks=False)


def organize(project_root: Path):
    project_root = project_root.resolve()
    runs = project_root / "results" / "runs"
    main_results = runs / "main_results"
    archive = (
        project_root
        / "archive"
        / "experiment_archives"
        / "legacy_experiment_results_20260713"
        / "param_pde_legacy_20260713"
        / "payload"
    )
    reproduction_archive = (
        runs
        / "historical_snapshots"
        / "历史批次"
        / "reproduction"
    )
    reproduction = reproduction_archive

    # 为新版复现建立硬链接入口；当前布局中原始复现已经位于 historical_snapshots/。
    current = reproduction / "continuous_deterministic_20260714" / "continuous_function" / "multi_params"
    for method, legacy_name in METHODS.items():
        if method == "single_param":
            continue
        _hardlink_tree(current / legacy_name, main_results / "schaffer" / method / "新版复现")

    _hardlink_tree(
        reproduction / "fastest_three_20260714" / "burgers" / "multi_params" / "active_cl",
        main_results / "burgers" / "ac" / "新版复现" / "discrete_seed0",
    )
    _hardlink_tree(
        reproduction / "fastest_three_20260714" / "burgers" / "multi_params" / "active_cl_replay",
        main_results / "burgers" / "acr" / "新版复现" / "discrete_seed0",
    )
    _hardlink_tree(
        reproduction / "fastest_three_legacy_seed0_20260714" / "burgers" / "multi_params" / "active_cl",
        main_results / "burgers" / "ac" / "新版复现" / "legacy_seed0",
    )
    _hardlink_tree(
        reproduction / "fastest_three_legacy_seed0_20260714" / "allen_cahn" / "multi_params" / "active_cl",
        main_results / "allen_cahn" / "ac" / "新版复现" / "legacy_seed0",
    )

    for equation, archive_name in EQUATIONS.items():
        equation_root = main_results / equation
        for method, legacy_name in METHODS.items():
            source = (
                archive / archive_name / "single_param"
                if method == "single_param"
                else archive / archive_name / "multi_params" / legacy_name
            )
            _copy_archive_tree(source, equation_root / method / "投稿历史")
            (equation_root / method / "新版复现").mkdir(parents=True, exist_ok=True)
        (equation_root / "汇总" / "代表性图片").mkdir(parents=True, exist_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    organize(args.project_root)


if __name__ == "__main__":
    main()
