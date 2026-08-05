"""Create an auditable summary of legacy parameterized-PDE experiment runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


RUN_PATTERN = re.compile(r"run_(?P<run>\d+)_seed_(?P<seed>[^/]+)$")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _last_numeric_row(path: Path):
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([float(value) for value in line.split()])
        except ValueError:
            continue
    return rows[-1] if rows else None


def _seed_value(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def collect(source: Path):
    runs = []
    methods = []
    for case_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        multi = case_dir / "multi_params"
        if not multi.is_dir():
            continue
        for method_dir in sorted(path for path in multi.iterdir() if path.is_dir()):
            method_runs = []
            for run_dir in sorted(path for path in method_dir.iterdir() if path.is_dir()):
                match = RUN_PATTERN.match(run_dir.name)
                config_path = run_dir / "config.json"
                if not match or not config_path.exists():
                    continue
                config = _json(config_path)
                seed_dir = _seed_value(match.group("seed"))
                seed_config = config.get("random_seed")
                metrics = _last_numeric_row(run_dir / "test_errors.txt")
                record = {
                    "case": case_dir.name,
                    "method": method_dir.name,
                    "run": int(match.group("run")),
                    "seed_directory": seed_dir,
                    "seed_config": seed_config,
                    "seed_recorded_in_config": seed_config is not None,
                    "seed_mismatch": seed_config is not None and seed_config != seed_dir,
                    "adam_iterations": config.get("adam_iterations"),
                    "lbfgs_iterations": config.get("lbfgs_iterations"),
                    "train_time_adam_seconds": config.get("train_time_adam"),
                    "train_time_lbfgs_seconds": config.get("train_time_lbfgs"),
                    "num_params": config.get("num_params"),
                    "num_domain": config.get("num_domain"),
                    "num_boundary": config.get("num_boundary"),
                    "num_initial": config.get("num_initial"),
                    "num_train": config.get("num_train"),
                    "num_test": config.get("num_test"),
                    "resample_every": config.get("resample_every"),
                    "layers": json.dumps(config.get("layers"), separators=(",", ":")),
                    "regularize": config.get("regularize"),
                    "cuda_device_name": config.get("cuda_device_name"),
                    "test_summary_row": json.dumps(metrics, separators=(",", ":")),
                    "relative_path": str(run_dir.relative_to(source)),
                }
                runs.append(record)
                method_runs.append(record)

            summary_path = method_dir / "summarize_result.json"
            summary = _json(summary_path) if summary_path.exists() else {}
            methods.append(
                {
                    "case": case_dir.name,
                    "method": method_dir.name,
                    "run_count": len(method_runs),
                    "seeds": json.dumps(
                        [item["seed_directory"] for item in method_runs],
                        separators=(",", ":"),
                    ),
                    "runs_missing_test_errors": sum(
                        item["test_summary_row"] == "null" for item in method_runs
                    ),
                    "summary_test_error_mean": json.dumps(
                        (summary.get("test_error") or [None])[0], separators=(",", ":")
                    ),
                    "summary_test_error_std": json.dumps(
                        (summary.get("test_error") or [None, None])[1],
                        separators=(",", ":"),
                    ),
                    "adam_time_mean_seconds": (summary.get("train_time_adam") or [None])[0],
                    "adam_time_std_seconds": (summary.get("train_time_adam") or [None, None])[1],
                    "lbfgs_time_mean_seconds": (summary.get("train_time_lbfgs") or [None])[0],
                    "lbfgs_time_std_seconds": (summary.get("train_time_lbfgs") or [None, None])[1],
                    "relative_path": str(method_dir.relative_to(source)),
                }
            )
    return runs, methods


def _write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(source: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    runs, methods = collect(source)
    _write_csv(output / "runs.csv", runs)
    _write_csv(output / "methods.csv", methods)

    cases = Counter(item["case"] for item in runs)
    devices = Counter(item["cuda_device_name"] or "unrecorded" for item in runs)
    incomplete = [
        f'{item["case"]}/{item["method"]}'
        for item in methods
        if item["run_count"] != 3 or item["runs_missing_test_errors"]
    ]
    inventory = {
        "source": str(source),
        "run_count": len(runs),
        "method_count": len(methods),
        "runs_by_case": dict(sorted(cases.items())),
        "devices": dict(sorted(devices.items())),
        "seed_recorded_in_config": sum(item["seed_recorded_in_config"] for item in runs),
        "seed_only_in_directory_name": sum(
            not item["seed_recorded_in_config"] for item in runs
        ),
        "seed_mismatches": sum(item["seed_mismatch"] for item in runs),
        "incomplete_methods": incomplete,
    }
    (output / "inventory.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# Legacy Param-PDE experiment inventory",
        "",
        f"- Multi-parameter runs: {len(runs)}",
        f"- Method summaries: {len(methods)}",
        f"- Seeds stored inside config.json: {inventory['seed_recorded_in_config']}",
        f"- Seeds recoverable only from directory names: {inventory['seed_only_in_directory_name']}",
        f"- Config/directory seed mismatches: {inventory['seed_mismatches']}",
        f"- Incomplete method groups: {len(incomplete)}",
        "",
        "## Runs by case",
        "",
        "| Case | Runs |",
        "|---|---:|",
    ]
    lines.extend(f"| {case} | {count} |" for case, count in sorted(cases.items()))
    lines.extend(["", "## Recorded devices", "", "| Device | Runs |", "|---|---:|"])
    lines.extend(f"| {device} | {count} |" for device, count in sorted(devices.items()))
    lines.extend(
        [
            "",
            "## Important limitations",
            "",
            "The legacy config files do not consistently record random seeds and do not",
            "record Bayesian-search hyperparameters. Directory seed suffixes and the",
            "archived source snapshot are therefore part of the reproducibility record.",
            "`test_summary_row` in `runs.csv` preserves the final aggregate row from each",
            "available `test_errors.txt`; its column semantics are case-specific.",
            "",
            "## Incomplete groups",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in incomplete)
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(write_report(args.source, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
