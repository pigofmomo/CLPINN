"""Build compact, fixed truth panels for periodic evaluation during training."""

from __future__ import annotations

import numpy as np

from cl_pinn.training.reference_metrics import (
    ReferenceBlock,
    ReferencePanel,
    evenly_spaced_indices,
    select_parameter_panel,
)


MONITOR_CONFIG_KEYS = {
    "reference_eval_enabled",
    "reference_eval_every",
    "reference_eval_max_parameters",
    "reference_eval_points_per_parameter",
    "reference_eval_batch_size",
}


def _settings(config, default_parameter_count):
    return {
        "enabled": bool(config.get("reference_eval_enabled", True)),
        "every_steps": int(config.get("reference_eval_every", 2000)),
        "maximum_parameters": int(
            config.get("reference_eval_max_parameters", default_parameter_count)
        ),
        "points_per_parameter": int(
            config.get("reference_eval_points_per_parameter", 2048)
        ),
        "batch_size": int(config.get("reference_eval_batch_size", 16384)),
    }


def _as_targets(values):
    values = np.asarray(values, dtype=np.float32)
    return values[:, None] if values.ndim == 1 else values


def configure_structured_scalar_monitor(
    config,
    model,
    output_directory,
    *,
    parameter_grid,
    parameter_names,
    spatial_inputs,
    truth_loader,
    source,
    default_parameter_count=9,
):
    """Configure a panel for scalar truth stored on a common structured grid."""

    settings = _settings(config, default_parameter_count)
    if not settings["enabled"]:
        return None
    parameters = select_parameter_panel(
        parameter_grid, settings["maximum_parameters"]
    )
    spatial_inputs = np.asarray(spatial_inputs, dtype=np.float32)
    indices = evenly_spaced_indices(
        len(spatial_inputs), settings["points_per_parameter"]
    )
    sampled_spatial_inputs = spatial_inputs[indices]
    blocks = []
    for parameter in parameters:
        parameter = np.asarray(parameter, dtype=np.float32)
        parameter_columns = np.tile(parameter, (len(indices), 1))
        inputs = np.hstack((sampled_spatial_inputs, parameter_columns))
        truth = np.asarray(truth_loader(parameter), dtype=np.float32).reshape(-1)
        blocks.append(
            ReferenceBlock(
                tuple(map(float, parameter)),
                inputs,
                truth[indices, None],
            )
        )
    panel = ReferencePanel(
        tuple(parameter_names),
        ("solution",),
        tuple(blocks),
        "precomputed_simulation",
        source,
    )
    return model.configure_reference_metrics(
        panel,
        output_directory,
        every_steps=settings["every_steps"],
        batch_size=settings["batch_size"],
    )


def configure_analytic_monitor(
    config,
    model,
    output_directory,
    *,
    parameter_grid,
    parameter_names,
    spatial_inputs,
    truth_function,
    output_names,
    source,
    default_parameter_count=9,
):
    """Configure a panel whose truth is evaluated once from an analytic expression."""

    settings = _settings(config, default_parameter_count)
    if not settings["enabled"]:
        return None
    parameters = select_parameter_panel(
        parameter_grid, settings["maximum_parameters"]
    )
    spatial_inputs = np.asarray(spatial_inputs, dtype=np.float32)
    indices = evenly_spaced_indices(
        len(spatial_inputs), settings["points_per_parameter"]
    )
    sampled_spatial_inputs = spatial_inputs[indices]
    blocks = []
    for parameter in parameters:
        parameter = np.asarray(parameter, dtype=np.float32)
        parameter_columns = np.tile(parameter, (len(indices), 1))
        inputs = np.hstack((sampled_spatial_inputs, parameter_columns))
        targets = _as_targets(truth_function(inputs))
        blocks.append(
            ReferenceBlock(tuple(map(float, parameter)), inputs, targets)
        )
    panel = ReferencePanel(
        tuple(parameter_names),
        tuple(output_names),
        tuple(blocks),
        "analytic",
        source,
    )
    return model.configure_reference_metrics(
        panel,
        output_directory,
        every_steps=settings["every_steps"],
        batch_size=settings["batch_size"],
    )


def configure_scattered_scalar_monitor(
    config,
    model,
    output_directory,
    *,
    parameter_grid,
    parameter_names,
    truth_loader,
    source,
    default_parameter_count=16,
):
    """Configure a scalar panel from per-parameter scattered simulation files."""

    settings = _settings(config, default_parameter_count)
    if not settings["enabled"]:
        return None
    parameters = select_parameter_panel(
        parameter_grid, settings["maximum_parameters"]
    )
    blocks = []
    for parameter in parameters:
        parameter = np.asarray(parameter, dtype=np.float32)
        spatial_inputs, truth = truth_loader(parameter)
        spatial_inputs = np.asarray(spatial_inputs, dtype=np.float32)
        truth = np.asarray(truth, dtype=np.float32).reshape(-1)
        indices = evenly_spaced_indices(
            len(spatial_inputs), settings["points_per_parameter"]
        )
        parameter_columns = np.tile(parameter, (len(indices), 1))
        inputs = np.hstack((spatial_inputs[indices], parameter_columns))
        blocks.append(
            ReferenceBlock(
                tuple(map(float, parameter)),
                inputs,
                truth[indices, None],
            )
        )
    panel = ReferencePanel(
        tuple(parameter_names),
        ("solution",),
        tuple(blocks),
        "precomputed_simulation",
        source,
    )
    return model.configure_reference_metrics(
        panel,
        output_directory,
        every_steps=settings["every_steps"],
        batch_size=settings["batch_size"],
    )
