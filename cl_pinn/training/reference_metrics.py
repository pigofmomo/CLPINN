"""Fixed-reference evaluation that is strictly separated from PINN training loss."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deepxde.callbacks import Callback


@dataclass(frozen=True)
class ReferenceBlock:
    """Truth values for one fixed parameter point."""

    parameter: tuple[float, ...]
    inputs: np.ndarray
    targets: np.ndarray


@dataclass(frozen=True)
class ReferencePanel:
    """A deterministic monitoring panel that remains unchanged during training."""

    parameter_names: tuple[str, ...]
    output_names: tuple[str, ...]
    blocks: tuple[ReferenceBlock, ...]
    source_kind: str
    source: str

    def validate(self) -> None:
        if not self.blocks:
            raise ValueError("ReferencePanel requires at least one parameter block.")
        if not self.output_names:
            raise ValueError("ReferencePanel requires at least one output name.")
        for block in self.blocks:
            inputs = np.asarray(block.inputs)
            targets = np.asarray(block.targets)
            if inputs.ndim != 2:
                raise ValueError("Reference inputs must be a two-dimensional array.")
            if targets.ndim == 1:
                targets = targets[:, None]
            if targets.ndim != 2 or len(inputs) != len(targets):
                raise ValueError("Reference inputs and targets must have matching rows.")
            if targets.shape[1] != len(self.output_names):
                raise ValueError(
                    "Reference target columns must match ReferencePanel.output_names."
                )
            if len(block.parameter) != len(self.parameter_names):
                raise ValueError(
                    "Reference parameter values must match ReferencePanel.parameter_names."
                )

    def metadata(self) -> dict:
        return {
            "schema_version": 1,
            "purpose": "truth_metric_monitoring_only",
            "affects_training": False,
            "source_kind": self.source_kind,
            "source": self.source,
            "parameter_names": list(self.parameter_names),
            "output_names": list(self.output_names),
            "parameter_count": len(self.blocks),
            "point_count": int(sum(len(block.inputs) for block in self.blocks)),
            "parameters": [list(block.parameter) for block in self.blocks],
        }


def select_parameter_panel(grid, maximum: int) -> np.ndarray:
    """Select a deterministic, space-filling subset from a parameter grid."""

    values = np.asarray(grid, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if maximum <= 0:
        raise ValueError("maximum must be positive.")
    if len(values) <= maximum:
        return values.copy()

    order = np.lexsort(tuple(values[:, index] for index in reversed(range(values.shape[1]))))
    values = values[order]
    lower = np.min(values, axis=0)
    span = np.max(values, axis=0) - lower
    span[span == 0] = 1.0
    normalized = (values - lower) / span

    selected = [0]
    if maximum > 1:
        selected.append(len(values) - 1)
    while len(selected) < maximum:
        distances = np.min(
            np.sum(
                (normalized[:, None, :] - normalized[np.asarray(selected)][None, :, :])
                ** 2,
                axis=2,
            ),
            axis=1,
        )
        distances[np.asarray(selected)] = -1
        selected.append(int(np.argmax(distances)))
    return values[np.asarray(selected)]


def evenly_spaced_indices(size: int, maximum: int) -> np.ndarray:
    """Return stable indices spanning the complete spatial/time grid."""

    if size <= 0 or maximum <= 0:
        raise ValueError("size and maximum must be positive.")
    if size <= maximum:
        return np.arange(size, dtype=int)
    return np.unique(np.linspace(0, size - 1, maximum, dtype=int))


class FixedReferenceMetricCallback(Callback):
    """Periodically record truth-based metrics without feeding them into training."""

    SUMMARY_FILE = "reference_metric_history.csv"
    DETAIL_FILE = "reference_metric_by_parameter_history.csv"
    CONFIG_FILE = "reference_metric_config.json"

    def __init__(
        self,
        panel: ReferencePanel,
        output_directory,
        *,
        every_steps: int,
        batch_size: int = 16384,
    ):
        super().__init__()
        panel.validate()
        if every_steps <= 0:
            raise ValueError("every_steps must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.panel = panel
        self.output_directory = Path(output_directory)
        self.every_steps = int(every_steps)
        self.batch_size = int(batch_size)
        self.last_step = None
        self.recorded_steps = self._load_recorded_steps()
        self._write_config()

    def _load_recorded_steps(self) -> set[int]:
        path = self.output_directory / self.SUMMARY_FILE
        if not path.exists():
            return set()
        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return {
                    int(row["training_step"])
                    for row in csv.DictReader(handle)
                    if row.get("training_step")
                }
        except (OSError, KeyError, ValueError):
            return set()

    def describe(self) -> dict:
        metadata = self.panel.metadata()
        metadata.update(
            {
                "every_steps": self.every_steps,
                "prediction_batch_size": self.batch_size,
                "summary_file": self.SUMMARY_FILE,
                "detail_file": self.DETAIL_FILE,
                "metric_definitions": {
                    "mse": "mean((prediction - truth)^2)",
                    "l2_relative": "||prediction - truth||_2 / ||truth||_2",
                    "max_absolute": "max(abs(prediction - truth))",
                    "macro": "unweighted mean over parameter-output pairs",
                    "worst_l2_relative": "maximum over parameter-output pairs",
                },
            }
        )
        return metadata

    def _write_config(self) -> None:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        (self.output_directory / self.CONFIG_FILE).write_text(
            json.dumps(self.describe(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def on_train_begin(self):
        self._evaluate_if_due(force=not self.recorded_steps)

    def on_epoch_end(self):
        self._evaluate_if_due(force=False)

    def on_train_end(self):
        self._evaluate_if_due(force=True)

    def _evaluate_if_due(self, *, force: bool) -> None:
        step = int(self.model.train_state.step)
        if step in self.recorded_steps:
            self.last_step = step
            return
        if not force:
            anchor = self.last_step
            if anchor is None and self.recorded_steps:
                anchor = max(self.recorded_steps)
            if anchor is not None and step - anchor < self.every_steps:
                return
            if anchor is None and step % self.every_steps != 0:
                return
        self.evaluate(step)

    def _predict(self, inputs: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(inputs), self.batch_size):
            outputs.append(
                np.asarray(
                    self.model.predict(inputs[start : start + self.batch_size])
                )
            )
        result = np.concatenate(outputs, axis=0)
        if result.ndim == 1:
            result = result[:, None]
        return result

    @staticmethod
    def _metrics(target: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
        difference = prediction - target
        mse = float(np.mean(np.square(difference)))
        denominator = float(np.linalg.norm(target))
        relative_l2 = (
            float(np.linalg.norm(difference) / denominator)
            if denominator > 0
            else float("nan")
        )
        maximum = float(np.max(np.abs(difference)))
        return mse, relative_l2, maximum

    @staticmethod
    def _append_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()

    def evaluate(self, step: int) -> None:
        started = time.perf_counter()
        detail_rows = []
        metric_values = []
        parameter_fields = list(self.panel.parameter_names)
        optimizer_name = str(getattr(self.model, "opt_name", "unknown"))

        for parameter_index, block in enumerate(self.panel.blocks):
            targets = np.asarray(block.targets)
            if targets.ndim == 1:
                targets = targets[:, None]
            predictions = self._predict(np.asarray(block.inputs))
            if predictions.shape != targets.shape:
                raise ValueError(
                    "Reference prediction shape does not match the fixed truth panel: "
                    f"{predictions.shape} != {targets.shape}."
                )
            for output_index, output_name in enumerate(self.panel.output_names):
                mse, relative_l2, maximum = self._metrics(
                    targets[:, output_index], predictions[:, output_index]
                )
                metric_values.append((mse, relative_l2, maximum))
                row = {
                    "training_step": step,
                    "optimizer": optimizer_name,
                    "parameter_index": parameter_index,
                    "output": output_name,
                    "point_count": len(targets),
                    "mse": mse,
                    "l2_relative": relative_l2,
                    "max_absolute": maximum,
                }
                row.update(zip(parameter_fields, block.parameter))
                detail_rows.append(row)

        values = np.asarray(metric_values, dtype=np.float64)
        elapsed = time.perf_counter() - started
        summary_row = {
            "training_step": step,
            "optimizer": optimizer_name,
            "parameter_count": len(self.panel.blocks),
            "parameter_output_count": len(metric_values),
            "point_count": int(sum(len(block.inputs) for block in self.panel.blocks)),
            "macro_mse": float(np.nanmean(values[:, 0])),
            "macro_l2_relative": float(np.nanmean(values[:, 1])),
            "worst_l2_relative": float(np.nanmax(values[:, 1])),
            "macro_max_absolute": float(np.nanmean(values[:, 2])),
            "evaluation_seconds": elapsed,
        }
        self._append_rows(
            self.output_directory / self.SUMMARY_FILE,
            list(summary_row),
            [summary_row],
        )
        self._append_rows(
            self.output_directory / self.DETAIL_FILE,
            [
                "training_step",
                "optimizer",
                "parameter_index",
                *parameter_fields,
                "output",
                "point_count",
                "mse",
                "l2_relative",
                "max_absolute",
            ],
            detail_rows,
        )
        self.recorded_steps.add(step)
        self.last_step = step
        print(
            "Reference metrics at step "
            f"{step}: MSE={summary_row['macro_mse']:.3e}, "
            f"L2-rel={summary_row['macro_l2_relative']:.3e}, "
            f"worst L2-rel={summary_row['worst_l2_relative']:.3e}"
        )
