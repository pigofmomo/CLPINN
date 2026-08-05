"""Run archived experiment entry points in an isolated reproduction directory."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import platform
from pathlib import Path
import sys
import time

import numpy as np
import sklearn
import torch

from cl_pinn.paths import case_data_dir, project_relative


CASES = {
    "continuous_function": (
        "cl_pinn.experiments.param_pde.continuous_function.Schaffer_param",
        "run_Schaffer",
    ),
    "burgers": (
        "cl_pinn.experiments.param_pde.Burgers.Burgers_param",
        "run_Burgers",
    ),
    "allen_cahn": (
        "cl_pinn.experiments.param_pde.Allen-Cahn.Allen_Cahn_param",
        "run_Allen_Cahn",
    ),
    "kovasznay": (
        "cl_pinn.experiments.param_pde.Kovasznay.Kovasznay_flow_param",
        "run_Kovasznay_flow",
    ),
    "beltrami": (
        "cl_pinn.experiments.param_pde.Beltrami.Beltrami_flow_param",
        "run_Beltrami_flow",
    ),
    "poisson": (
        "cl_pinn.experiments.param_pde.Poisson.poisson2d_param",
        "run_Poisson2d",
    ),
}

TEST_METRIC_NAMES = {
    "continuous_function": ["MSE", "L2相对误差", "最大绝对误差"],
}


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(case, method, times, module, output_root):
    source_path = Path(module.__file__).resolve()
    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parent
    deepxde_model = project_root / "deepxde" / "model.py"
    cuda = torch.cuda.is_available()
    tracked_code = {
        "case_entry": source_path,
        "training_controller": package_root / "training" / "param_model.py",
        "iteration_configured_model": package_root
        / "training" / "iteration_configured_model.py",
        "discrete_search": package_root / "search" / "bayesian.py",
        "legacy_search": package_root / "search" / "legacy_bayesian.py",
        "experiment_config": package_root / "experiment_config.py",
        "reviewer_replay_sampling": package_root
        / "experiments" / "reviewer_ablations" / "replay_sampling.py",
        "reviewer_weight_only": package_root
        / "experiments" / "reviewer_ablations" / "weight_only.py",
        "reviewer_subnetwork": package_root
        / "experiments" / "reviewer_ablations" / "subnetwork.py",
        "deepxde_model": deepxde_model,
    }
    return {
        "case": case,
        "method": method,
        "times": times,
        "output_root": project_relative(output_root),
        "source_file": project_relative(source_path),
        "source_sha256": _sha256(source_path),
        "deepxde_model_sha256": _sha256(deepxde_model),
        "code_sha256": {
            name: _sha256(path) for name, path in tracked_code.items() if path.exists()
        },
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_available": cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
        "started_unix": time.time(),
        "status": "running",
    }


def _prepare_case_resources(module, output_root):
    """登记项目数据位置，不在实验输出目录中创建软链接。"""
    del output_root
    source = case_data_dir(Path(module.__file__).resolve().parent.name)
    if source is None or not source.is_dir():
        return None
    return {"source": project_relative(source), "kind": "project_relative"}


def _parse_layers_json(value):
    """Parse an opt-in architecture override without changing case defaults."""
    if value is None:
        return None
    try:
        layers = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid --layers-json: {exc.msg}") from exc
    if not isinstance(layers, list) or not layers:
        raise argparse.ArgumentTypeError("--layers-json must decode to a non-empty list")
    return layers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--times", type=int, default=3)
    parser.add_argument("--run-index", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--search-mode",
        choices=("discrete", "legacy_continuous"),
        default="legacy_continuous",
    )
    parser.add_argument("--bayesian-random-state", type=int)
    parser.add_argument("--bayesian-kappa", type=float)
    parser.add_argument("--bayesian-length-scale", type=float)
    parser.add_argument("--bayesian-n-iter", type=int)
    parser.add_argument(
        "--bayesian-proposal-mode",
        choices=("best_observed", "final_ucb"),
    )
    parser.add_argument("--bayesian-diversity-strength", type=float)
    parser.add_argument("--bayesian-diversity-radius", type=float)
    parser.add_argument("--bayesian-grid-coverage-weight", type=float)
    parser.add_argument("--exclude-corners-from-coverage", action="store_true")
    parser.add_argument(
        "--loss-transform-policy",
        choices=("data_flag", "always"),
    )
    parser.add_argument("--exp-coeff", type=float)
    parser.add_argument("--exp-coeff-dynamic", type=float)
    parser.add_argument("--balance-exponent", type=float)
    parser.add_argument("--loss-balance-exponent", type=float)
    parser.add_argument("--search-balance-exponent", type=float)
    training_balance_group = parser.add_mutually_exclusive_group()
    training_balance_group.add_argument(
        "--training-balance",
        dest="training_balance",
        action="store_true",
        help="Enable per-parameter training loss weighting.",
    )
    training_balance_group.add_argument(
        "--no-training-balance",
        dest="training_balance",
        action="store_false",
        help="Disable per-parameter training loss weighting.",
    )
    training_balance_group.set_defaults(training_balance=None)
    search_balance_group = parser.add_mutually_exclusive_group()
    search_balance_group.add_argument(
        "--search-balance",
        dest="search_balance",
        action="store_true",
        help="Enable the equation's existing BO search weighting.",
    )
    search_balance_group.add_argument(
        "--no-search-balance",
        dest="search_balance",
        action="store_false",
        help="Disable BO search weighting.",
    )
    search_balance_group.set_defaults(search_balance=None)
    pde_loss_group = parser.add_mutually_exclusive_group()
    pde_loss_group.add_argument(
        "--use-pde-loss",
        dest="use_pde_loss",
        action="store_true",
        help="Use PDE loss only when evaluating parameter difficulty.",
    )
    pde_loss_group.add_argument(
        "--no-use-pde-loss",
        dest="use_pde_loss",
        action="store_false",
        help="Use the full configured loss when evaluating parameter difficulty.",
    )
    pde_loss_group.set_defaults(use_pde_loss=None)
    parser.add_argument(
        "--search-space-transform",
        choices=("none", "log10"),
    )
    parser.add_argument("--adam-iterations", type=int)
    parser.add_argument("--lbfgs-iterations", type=int)
    parser.add_argument("--resample-every", type=int)
    parser.add_argument(
        "--layers-json",
        type=_parse_layers_json,
        help="Reviewer-only JSON architecture override, for example '[34,34,34,34]'.",
    )
    parser.add_argument("--regularize", type=float)
    parser.add_argument("--optimizer-regularize-param", type=float)
    parser.add_argument(
        "--optimizer-regularize-adam-only",
        action="store_true",
        help=(
            "Reviewer-only: apply parameter-branch weight decay during Adam "
            "but train the full network during L-BFGS."
        ),
    )
    parser.add_argument("--freeze-parameter-branch-lbfgs", action="store_true")
    parser.add_argument("--max-replay-num-params", type=int)
    parser.add_argument(
        "--replay-sample-mode",
        choices=("legacy_sparse", "zero", "full"),
    )
    parser.add_argument("--use-observed-selected-loss", action="store_true")
    parser.add_argument("--replay-explore-first", action="store_true")
    args = parser.parse_args(argv)
    if args.times <= 0:
        raise SystemExit("--times must be positive")
    if args.run_index is not None and args.run_index < 0:
        raise SystemExit("--run-index must be non-negative")

    module_name, function_name = CASES[args.case]
    module = importlib.import_module(module_name)
    run = getattr(module, function_name)
    output_root = args.output_root.resolve()
    target = output_root / "multi_params" / args.method
    if target.exists() and any(target.iterdir()) and not args.resume:
        raise SystemExit(f"Refusing to overwrite existing reproduction: {target}")
    output_root.mkdir(parents=True, exist_ok=True)
    metadata_path = output_root / f"reproduction_{args.case}_{args.method}.json"
    metadata = _metadata(args.case, args.method, args.times, module, output_root)
    metadata["case_resources"] = _prepare_case_resources(module, output_root)
    supports_search_mode = "search_mode" in inspect.signature(run).parameters
    metadata["search"] = {
        "requested_mode": args.search_mode,
        "requested_bayesian_random_state": args.bayesian_random_state,
        "entry_point_supports_mode": supports_search_mode,
        "effective_mode": args.search_mode if supports_search_mode else "legacy_continuous",
        "effective_bayesian_random_state": (
            args.bayesian_random_state if supports_search_mode else None
        ),
    }
    tuning_overrides = {
        key: value
        for key, value in {
            "adam_iterations": args.adam_iterations,
            "lbfgs_iterations": args.lbfgs_iterations,
            "resample_every": args.resample_every,
            "layers": args.layers_json,
            "regularize": args.regularize,
            "optimizer_regularize_param": args.optimizer_regularize_param,
            "optimizer_regularize_adam_only": (
                True if args.optimizer_regularize_adam_only else None
            ),
            "freeze_parameter_branch_lbfgs": (
                True if args.freeze_parameter_branch_lbfgs else None
            ),
            "replay_sample_mode": args.replay_sample_mode,
        }.items()
        if value is not None
    }
    search_overrides = {
        key: value
        for key, value in {
            "bayesian_kappa": args.bayesian_kappa,
            "bayesian_length_scale": args.bayesian_length_scale,
            "bayesian_n_iter": args.bayesian_n_iter,
            "bayesian_proposal_mode": args.bayesian_proposal_mode,
            "bayesian_diversity_strength": args.bayesian_diversity_strength,
            "bayesian_diversity_radius": args.bayesian_diversity_radius,
            "bayesian_grid_coverage_weight": args.bayesian_grid_coverage_weight,
            "coverage_include_corners": (
                False if args.exclude_corners_from_coverage else None
            ),
            "loss_transform_policy": args.loss_transform_policy,
            "exp_coeff": args.exp_coeff,
            "exp_coeff_dynamic": args.exp_coeff_dynamic,
            "balance_exponent": args.balance_exponent,
            "loss_balance_exponent": args.loss_balance_exponent,
            "search_balance_exponent": args.search_balance_exponent,
            "apply_training_balance": args.training_balance,
            "apply_search_balance": args.search_balance,
            "use_pde_loss": args.use_pde_loss,
            "search_space_transform": args.search_space_transform,
            "bayesian_use_observed_selected_loss": (
                True if args.use_observed_selected_loss else None
            ),
            "replay_explore_first": True if args.replay_explore_first else None,
        }.items()
        if value is not None
    }
    metadata["tuning"] = {
        "config_overrides": tuning_overrides,
        "search_overrides": search_overrides,
        "max_replay_num_params_override": args.max_replay_num_params,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    previous_cwd = Path.cwd()
    try:
        os.chdir(output_root)
        run_kwargs = {
            "times": args.times,
            "train": True,
            "test": not args.no_test,
            "post_process": False,
        }
        if args.run_index is not None:
            if "run_indices" not in inspect.signature(run).parameters:
                raise SystemExit(f"{args.case} does not support selecting one run index")
            run_kwargs["run_indices"] = [args.run_index]
        if "resume" in inspect.signature(run).parameters:
            run_kwargs["resume"] = args.resume
        if supports_search_mode:
            run_kwargs["search_mode"] = args.search_mode
            run_kwargs["bayesian_random_state"] = args.bayesian_random_state
        if tuning_overrides:
            if "config_overrides" not in inspect.signature(run).parameters:
                raise SystemExit(f"{args.case} does not support config overrides")
            run_kwargs["config_overrides"] = tuning_overrides
        if search_overrides:
            if "search_overrides" not in inspect.signature(run).parameters:
                raise SystemExit(f"{args.case} does not support search overrides")
            run_kwargs["search_overrides"] = search_overrides
        if args.max_replay_num_params is not None:
            if "max_replay_num_params_override" not in inspect.signature(run).parameters:
                raise SystemExit(f"{args.case} does not support replay-capacity overrides")
            run_kwargs["max_replay_num_params_override"] = args.max_replay_num_params
        run(args.method, **run_kwargs)
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        raise
    else:
        metadata["status"] = "completed"
        from cl_pinn.experiments.parameter_metrics import export_tree
        from cl_pinn.experiments.report_results import generate

        metadata["parameter_metric_files"] = len(export_tree(target))
        # 每个方法写入独立目录，允许 AC/ACR/ACR2 多 GPU 并行收尾而不互相覆盖。
        report_output = output_root / "report" / args.method
        try:
            runs, summary = generate(
                target,
                report_output,
                TEST_METRIC_NAMES.get(args.case, []),
            )
            metadata["report"] = {
                "status": "completed",
                "output": project_relative(report_output),
                "run_count": len(runs),
                "metric_row_count": len(summary),
            }
        except Exception as exc:  # 绘图失败不应抹掉已经完成的昂贵训练。
            metadata["report"] = {
                "status": "failed",
                "output": project_relative(report_output),
                "error": f"{type(exc).__name__}: {exc}",
            }
    finally:
        os.chdir(previous_cwd)
        metadata["finished_unix"] = time.time()
        metadata["wall_time_seconds"] = metadata["finished_unix"] - metadata["started_unix"]
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
