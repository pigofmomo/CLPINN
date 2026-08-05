from __future__ import annotations

"""Validate paper-fidelity artifacts before their numbers enter README."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


EXTERNAL_ROOT = Path(__file__).resolve().parents[2]
PAPER_RESULTS = EXTERNAL_ROOT / "results" / "new_runs" / "paper_fidelity"
DEFAULT_HYPER_ROOT = (
    PAPER_RESULTS / "hyperpinn_tune_seed0_20260726_stable"
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--p2-dir",
        default=str(PAPER_RESULTS / "p2inn_official_checkpoint_seed0"),
    )
    parser.add_argument(
        "--hyper-dir",
        default=str(DEFAULT_HYPER_ROOT / "hyper_resume15k_lr1e-4_w10_best"),
    )
    parser.add_argument(
        "--controls-dir",
        default=str(DEFAULT_HYPER_ROOT / "concat_controls_30k_lr3e-4_w10_best"),
    )
    parser.add_argument(
        "--latency-dir",
        default=str(
            DEFAULT_HYPER_ROOT
            / "inference_benchmark_v100_materialized_verified"
        ),
    )
    parser.add_argument("--meta-dir", required=True)
    parser.add_argument(
        "--output",
        default=str(PAPER_RESULTS / "validation_report.json"),
    )
    return parser.parse_args()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = arguments()
    issues: list[dict[str, str]] = []
    checks: dict[str, object] = {}

    def issue(severity: str, name: str, evidence: str) -> None:
        issues.append(
            {"severity": severity, "name": name, "evidence": evidence}
        )

    def inside_external(path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(EXTERNAL_ROOT):
            issue("high", "artifact outside external_baselines", str(resolved))
        return resolved

    p2_dir = inside_external(Path(args.p2_dir))
    hyper_dir = inside_external(Path(args.hyper_dir))
    controls_dir = inside_external(Path(args.controls_dir))
    latency_dir = inside_external(Path(args.latency_dir))
    meta_dir = inside_external(Path(args.meta_dir))
    output = inside_external(Path(args.output))

    p2 = json.loads((p2_dir / "summary.json").read_text(encoding="utf-8"))
    p2_ratios = [
        value[ratio]
        for value in p2["aggregates"].values()
        for ratio in (
            "absolute_error_ratio_to_paper",
            "relative_l2_ratio_to_paper",
        )
    ]
    if len(p2["aggregates"]) != 6 or not all(
        0.99 <= ratio <= 1.01 for ratio in p2_ratios
    ):
        issue("high", "P2INN official checkpoint mismatch", repr(p2_ratios))
    checks["p2inn"] = {
        "equation_types": len(p2["aggregates"]),
        "min_ratio_to_paper": min(p2_ratios),
        "max_ratio_to_paper": max(p2_ratios),
    }

    hyper = json.loads((hyper_dir / "summary.json").read_text(encoding="utf-8"))
    controls = json.loads(
        (controls_dir / "summary.json").read_text(encoding="utf-8")
    )
    hyper_config = hyper["config"]
    controls_config = controls["config"]
    validation = set(map(float, hyper_config["validation_nus"]))
    testing = set(map(float, hyper_config["test_nus"]))
    if validation & testing:
        issue("high", "HyperPINN validation/test leakage", repr(validation & testing))
    if (
        validation != set(map(float, controls_config["validation_nus"]))
        or testing != set(map(float, controls_config["test_nus"]))
    ):
        issue("high", "HyperPINN/control parameter split mismatch", "config mismatch")
    hyper_rows = rows(hyper_dir / "test_metrics.csv")
    control_rows = rows(controls_dir / "test_metrics.csv")
    keys = [
        (row["method"], int(row["seed"]), float(row["nu"]))
        for row in [*hyper_rows, *control_rows]
    ]
    if len(keys) != len(set(keys)) or len(hyper_rows) != 5 or len(control_rows) != 10:
        issue("high", "HyperPINN metric grain/duplicate failure", repr(keys))
    numeric = [
        float(row[field])
        for row in [*hyper_rows, *control_rows]
        for field in ("mse", "relative_l2")
    ]
    if not np.isfinite(numeric).all():
        issue("high", "HyperPINN non-finite metric", "test_metrics.csv")
    mse = {
        "hyperpinn": float(hyper["aggregates"]["hyperpinn"]["mean_mse"]),
        "small_pinn": float(
            controls["aggregates"]["small_pinn"]["mean_mse"]
        ),
        "large_pinn": float(
            controls["aggregates"]["large_pinn"]["mean_mse"]
        ),
    }
    if not mse["hyperpinn"] < mse["large_pinn"] < mse["small_pinn"]:
        issue("medium", "HyperPINN paper ordering not reproduced", repr(mse))
    expected_parameters = {
        "hyperpinn": 9385,
        "small_pinn": 401,
        "large_pinn": 9665,
    }
    actual_parameters = {
        "hyperpinn": hyper["run_metadata"]["hyperpinn"]["parameters"],
        "small_pinn": controls["run_metadata"]["small_pinn"]["parameters"],
        "large_pinn": controls["run_metadata"]["large_pinn"]["parameters"],
    }
    if actual_parameters != expected_parameters:
        issue("high", "HyperPINN architecture mismatch", repr(actual_parameters))
    checks["hyperpinn"] = {
        "validation_test_disjoint": not bool(validation & testing),
        "test_rows": len(hyper_rows) + len(control_rows),
        "mean_mse": mse,
        "parameters": actual_parameters,
    }

    latency = json.loads(
        (latency_dir / "latency.json").read_text(encoding="utf-8")
    )
    measurements = latency["measurements"]
    latency_order = {
        "target": measurements["hyper_target_materialized_single"][
            "median_microseconds"
        ],
        "small": measurements["small_pinn_single"]["median_microseconds"],
        "large": measurements["large_pinn_single"]["median_microseconds"],
    }
    if not latency_order["target"] < latency_order["small"] < latency_order["large"]:
        issue("medium", "HyperPINN latency ordering not reproduced", repr(latency_order))
    if latency["materialization_max_abs_difference"] > 1e-6:
        issue(
            "high",
            "materialized Hyper target changes predictions",
            repr(latency["materialization_max_abs_difference"]),
        )
    checks["hyperpinn_latency"] = {
        "median_microseconds": latency_order,
        "materialization_max_abs_difference": latency[
            "materialization_max_abs_difference"
        ],
    }

    meta_config = json.loads(
        (meta_dir / "config.json").read_text(encoding="utf-8")
    )
    expected_meta = {
        "paper_fidelity": True,
        "support_count": 16,
        "support_sampling": "latin_hypercube",
        "surrogate_includes_center": False,
        "n_interior": 10000,
        "n_boundary": 100,
        "adapt_adam_steps": 500,
        "adapt_lbfgs_steps": 1000,
        "eval_nx": 256,
        "eval_nt": 100,
        "fixed_lhs_points": True,
    }
    mismatches = {
        key: {"expected": expected, "actual": meta_config.get(key)}
        for key, expected in expected_meta.items()
        if meta_config.get(key) != expected
    }
    if mismatches:
        issue("high", "Meta-PINN paper config mismatch", repr(mismatches))
    with np.load(meta_dir / "support.npz") as support:
        support_nus = np.asarray(support["nu"])
    if support_nus.size != 16 or np.unique(support_nus).size != 16:
        issue("high", "Meta-PINN support grain mismatch", repr(support_nus))
    meta_rows = rows(meta_dir / "summary.csv")
    meta_keys = [
        (row["method"], float(row["nu"])) for row in meta_rows
    ]
    if len(meta_rows) != 96 or len(meta_keys) != len(set(meta_keys)):
        issue("high", "Meta-PINN metric grain/duplicate failure", repr(meta_keys))
    meta_numeric = [
        float(row[field])
        for row in meta_rows
        for field in (
            "initial_relative_l2",
            "final_relative_l2",
            "final_physics_loss",
            "adapt_seconds",
        )
    ]
    if not np.isfinite(meta_numeric).all():
        issue("high", "Meta-PINN non-finite metric", "summary.csv")
    meta_summary = json.loads(
        (meta_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    checks["metapinn"] = {
        "test_rows": len(meta_rows),
        "support_count": int(support_nus.size),
        "aggregates": meta_summary["aggregates"],
        "config_mismatches": mismatches,
    }

    high_issues = [item for item in issues if item["severity"] == "high"]
    assessment = "needs revision" if high_issues else (
        "share with caveats" if issues else "ready to share"
    )
    report = {
        "assessment": assessment,
        "artifact_root": str(PAPER_RESULTS),
        "checks": checks,
        "issues": issues,
        "required_caveats": [
            "HyperPINN paper omits full optimizer/collocation/test-set budget, so absolute MSE is not directly reproducible.",
            "Paper-fidelity tasks demonstrate implementation quality; CL-PINN ranking must use the separate common protocol.",
            "Meta-PINN and HyperPINN paper-fidelity results are seed0 gates until explicitly expanded.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if high_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
