"""Opt-in parameter-subnetwork ablations for reviewer experiments."""

from __future__ import annotations

import torch


def configure_acr2_defaults(config: dict, regularize_param: float) -> dict:
    """Set the author-confirmed ACR2 subnetwork optimization defaults.

    ``regularize`` selects ParamFNN in the legacy case scripts.  The same
    positive value is also passed to the optimizer: Adam applies decay only to
    the parameter branch, and L-BFGS excludes that branch, thereby freezing it.
    Explicit experiment overrides may still isolate either effect.
    """
    value = float(regularize_param)
    if value <= 0:
        raise ValueError("ACR2 regularize_param must be positive")
    config["regularize"] = value
    config["optimizer_regularize_param"] = value
    config["optimizer_regularize_adam_only"] = False
    config["acr2_subnetwork_policy"] = (
        "ParamFNN + parameter-branch Adam decay + L-BFGS branch freeze"
    )
    return config


def resolve_parameter_regularization_stages(
    regularize_param: float | None,
    *,
    adam_only: bool = False,
) -> tuple[float | None, float | None]:
    """Return Adam/L-BFGS branch settings for an isolated reviewer ablation.

    In ``ParamModel``, passing ``regularize_param`` to Adam applies branch
    weight decay, while passing it to L-BFGS excludes that branch from the
    optimizer.  ``adam_only=True`` therefore isolates weight decay from the
    later-stage freeze without changing the legacy default.
    """
    adam_value = None if regularize_param is None else float(regularize_param)
    lbfgs_value = None if adam_only else adam_value
    return adam_value, lbfgs_value


def freeze_parameter_branch(network) -> int:
    """Freeze a ParamFNN branch even if DeepXDE re-enables ``requires_grad``.

    DeepXDE temporarily toggles the whole network during metric evaluation and
    then calls ``network.requires_grad_()``.  Persistent zero-gradient hooks
    keep this reviewer ablation frozen across that framework-level toggle.
    """
    branch = getattr(network, "linears_params", None)
    if branch is None:
        raise ValueError("parameter-branch freezing requires a ParamFNN-like network")
    existing = getattr(network, "_reviewer_parameter_freeze_hooks", None)
    if existing:
        return sum(parameter.numel() for parameter in branch.parameters())
    hooks = []
    count = 0
    for parameter in branch.parameters():
        parameter.requires_grad_(True)
        hooks.append(parameter.register_hook(lambda gradient: torch.zeros_like(gradient)))
        parameter.requires_grad_(False)
        count += parameter.numel()
    network._reviewer_parameter_freeze_hooks = hooks
    return count
