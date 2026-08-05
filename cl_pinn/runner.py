"""Safe command-line runner for refactor and revision experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .configuration import (
    ExperimentConfig,
    NetworkConfig,
    OptimizerConfig,
    SamplingConfig,
)
from .experiment_config import reset_global_config


SUPPORTED_CASES = ("burgers",)
SUPPORTED_METHODS = (
    "uniform",
    "fixed",
    "fixed_random",
    "active_greedy",
    "active_greedy_replay",
    "active_cl",
    "active_cl_replay",
)


def build_smoke_config(case, method, seed, output_dir):
    if case not in SUPPORTED_CASES:
        raise ValueError(f"Unsupported case: {case}")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method: {method}")
    return ExperimentConfig(
        case=case,
        method=method,
        seed=seed,
        output_dir=str(output_dir),
        network=NetworkConfig(layers=[8]),
        sampling=SamplingConfig(
            strategy=method,
            num_params=3 if method not in {"uniform", "fixed"} else 2,
            num_domain=10,
            num_boundary=4,
            num_initial=4,
            resample_every=1 if method.startswith("active_") else None,
            max_replay_num_params=4 if method.endswith("_replay") else None,
        ),
        optimizer=OptimizerConfig(adam_iterations=2, lbfgs_iterations=0),
    ).validate()


def run_burgers(config: ExperimentConfig):
    from cl_pinn.experiments.param_pde.Burgers.Burgers_param import get_model

    sampling = config.sampling
    model_config = {
        "num_domain": sampling.num_domain,
        "num_boundary": sampling.num_boundary,
        "num_initial": sampling.num_initial,
        "num_params": sampling.num_params,
        "layers": config.network.layers,
        "adam_iterations": config.optimizer.adam_iterations,
        "lbfgs_iterations": config.optimizer.lbfgs_iterations,
    }
    fixed = None
    if config.method == "fixed":
        fixed = np.asarray([[0.01], [1.0]], dtype=np.float32)
    elif config.method == "fixed_random":
        fixed = np.asarray([[0.01]], dtype=np.float32)

    model = get_model(
        model_config,
        x_params_fixed=fixed,
        param_selected_strategy=config.method,
        max_replay_num_params=sampling.max_replay_num_params,
    )
    model.compile("adam", lr=config.optimizer.adam_learning_rate, loss_weights=[1, 1, 5])
    history, state = model.train(
        iterations=config.optimizer.adam_iterations,
        display_every=max(1, config.optimizer.adam_iterations),
        resample_every=sampling.resample_every,
    )
    return {
        "steps": list(map(int, history.steps)),
        "final_loss_train": np.asarray(state.loss_train, dtype=np.float32).tolist(),
        "best_loss_train": float(state.best_loss_train),
        "parameters": model.data.x_params.tolist(),
        "train_shape": list(model.data.train_x.shape),
    }


def run_experiment(config: ExperimentConfig):
    config.validate()
    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.json")
    reset_global_config(config.seed)
    started = time.perf_counter()
    if config.case.lower() == "burgers":
        metrics = run_burgers(config)
    else:
        raise ValueError(f"Unsupported case: {config.case}")
    metrics["wall_time_seconds"] = time.perf_counter() - started
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SUPPORTED_CASES, required=True)
    parser.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.smoke:
        raise SystemExit(
            "Only --smoke is enabled in the safe runner. Full revision configs "
            "must be reviewed and loaded explicitly."
        )
    output_dir = args.output_dir or Path("cl_pinn") / "runs" / "smoke" / args.case / args.method / f"seed_{args.seed}"
    config = build_smoke_config(args.case, args.method, args.seed, output_dir)
    metrics = run_experiment(config)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
