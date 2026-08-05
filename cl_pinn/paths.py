"""项目内可迁移路径。

所有路径都由本文件所在位置推导。代码不依赖当前工作目录，也不需要用软链接
把 ``data/`` 或 ``results/`` 暴露到 Python 包目录中。
"""

from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data"
CASE_DATA_ROOT = DATA_ROOT / "cases"
REFERENCE_TRUTH_ROOT = DATA_ROOT / "reference_truth"
RESULTS_ROOT = PROJECT_ROOT / "results"
RUNS_ROOT = RESULTS_ROOT / "runs"

_CASE_DATA_NAMES = {
    "allen-cahn": "allen_cahn",
    "allen_cahn": "allen_cahn",
    "burgers": "burgers",
    "poisson": "poisson",
}


def project_path(*parts: str) -> Path:
    """返回相对于项目根目录的路径。"""
    return PROJECT_ROOT.joinpath(*parts)


def case_data_dir(case: str) -> Path | None:
    """返回案例数据目录；解析型真值案例返回 ``None``。"""
    name = _CASE_DATA_NAMES.get(case.strip().lower())
    return None if name is None else CASE_DATA_ROOT / name


def case_data_path(case: str, *parts: str) -> Path:
    """返回指定案例的数据文件路径。"""
    directory = case_data_dir(case)
    if directory is None:
        raise ValueError(f"案例 {case!r} 没有登记预计算数据目录")
    return directory.joinpath(*parts)


def project_relative(path: str | Path) -> str:
    """项目内路径以相对形式记录，项目外路径保持原样。"""
    candidate = Path(path)
    absolute = candidate if candidate.is_absolute() else Path.cwd() / candidate
    try:
        return absolute.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(candidate)
