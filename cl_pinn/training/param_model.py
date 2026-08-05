"""Thin parameterized training controller built on upstream DeepXDE."""

from __future__ import annotations

import copy
import time
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from deepxde import optimizers
from deepxde.utils import get_num_args

from cl_pinn.data.utils import tuple2np
from cl_pinn.data.samplers import FixedSampler
from cl_pinn.metrics import get as get_project_metric
from cl_pinn.search import (
    BayesianGridSearch,
    GreedySearch,
    LegacyContinuousBayesianSearch,
)
from cl_pinn.data.loss_weighting import DynamicLossWeighter
from cl_pinn.training.iteration_configured_model import IterationConfiguredModel


@dataclass
class ActiveSearchRecord:
    """按搜索时刻保存参数集合、loss、采样量、权重与决策轨迹。"""

    schema_version: int = 3
    params_record: dict = field(default_factory=dict)
    loss_record: dict = field(default_factory=dict)
    params_sample_num_record: dict = field(default_factory=dict)
    params_loss_weight_record: dict = field(default_factory=dict)
    parameter_state_record: dict = field(default_factory=dict)
    search_record: dict = field(default_factory=dict)
    training_record: dict = field(default_factory=dict)


class ParamModel(IterationConfiguredModel):
    """DeepXDE model with parameter-search orchestration.

    Standard training, prediction, checkpointing, callbacks, and optimizers are
    delegated to the vendored upstream ``deepxde.Model``. This class owns only
    CL-PINN-specific search and resampling behavior.
    """

    def __init__(self, data, net):
        super().__init__(data, net)
        self.active_search_record = ActiveSearchRecord()
        self.time_cost = None
        self._resample_every = None
        self._greedy_search = GreedySearch()
        self._loss_transform = None
        self._loss_transform_policy = "data_flag"
        self._use_pde_loss = False
        self._bayesian_search = BayesianGridSearch()
        self._record_directory = None
        self._experiment_record_config = {}
        self._compile_history = []
        self._train_history = []
        self._optimizer_transitions = []
        self._reference_metric_callback = None
        self._best_test_inputs = None
        self._best_test_targets = None
        self._best_test_aux_vars = None
        self._best_test_step = None
        self._last_parameter_event_signature = None
        initial_parameters = getattr(self.data, "x_params", None)
        self._previous_parameter_snapshot = self._parameter_set(initial_parameters)
        self._initial_parameter_snapshot = self._jsonable(
            np.asarray(initial_parameters).copy()
            if initial_parameters is not None
            else []
        )
        self._previous_replay_snapshot = self._parameter_set(
            getattr(self.data, "x_param_replay", None)
        )
        self._search_configuration = {
            "mode": "discrete",
            "kappa": 2.576,
            "length_scale": 1.0,
            "random_state": 0,
        }

    @classmethod
    def _copy_state_value(cls, value):
        """复制动态训练状态，避免后续重采样原地改写 best-state 配套数据。"""
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, list):
            return [cls._copy_state_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._copy_state_value(item) for item in value)
        return copy.deepcopy(value)

    def _test(self, verbose=1):
        """让 best prediction 始终保存其对应的动态测试坐标与真值。"""
        previous_best = self.train_state.best_loss_train
        super()._test(verbose=verbose)
        if self.train_state.best_loss_train < previous_best:
            self._best_test_inputs = self._copy_state_value(
                self.train_state.X_test
            )
            self._best_test_targets = self._copy_state_value(
                self.train_state.y_test
            )
            self._best_test_aux_vars = self._copy_state_value(
                self.train_state.test_aux_vars
            )
            self._best_test_step = int(self.train_state.best_step)

    def saveplot(
        self,
        loss_history,
        train_state=None,
        *,
        issave=True,
        isplot=False,
        output_dir=None,
    ):
        """用与 ``best_y`` 同一时刻的数据安全导出动态参数训练结果。"""
        from deepxde import utils as dde_utils

        state = copy.copy(train_state or self.train_state)
        used_best_inputs = self._best_test_inputs is not None
        if used_best_inputs:
            state.X_test = self._copy_state_value(self._best_test_inputs)
            state.y_test = self._copy_state_value(self._best_test_targets)
            state.test_aux_vars = self._copy_state_value(
                self._best_test_aux_vars
            )
        dde_utils.saveplot(
            loss_history,
            state,
            issave=issave,
            isplot=isplot,
            output_dir=output_dir,
        )
        if issave:
            destination = Path(output_dir) if output_dir is not None else Path.cwd()
            payload = {
                "best_step": self._best_test_step,
                "used_matching_best_test_inputs": used_best_inputs,
                "best_test_input_shape": (
                    None
                    if state.X_test is None
                    else list(np.asarray(state.X_test).shape)
                ),
                "current_test_input_shape": (
                    None
                    if self.train_state.X_test is None
                    else list(np.asarray(self.train_state.X_test).shape)
                ),
            }
            (destination / "best_state_export.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return state

    @staticmethod
    def _jsonable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, tuple):
            return [ParamModel._jsonable(item) for item in value]
        if isinstance(value, list):
            return [ParamModel._jsonable(item) for item in value]
        if isinstance(value, dict):
            return {
                str(key): ParamModel._jsonable(item) for key, item in value.items()
            }
        return value

    @staticmethod
    def _parameter(parameter):
        if parameter is None:
            return None
        return [float(value) for value in parameter]

    @classmethod
    def _parameter_set(cls, parameters):
        if parameters is None:
            return set()
        return {
            tuple(float(component) for component in parameter)
            for parameter in parameters
        }

    @classmethod
    def _sorted_parameters(cls, parameters):
        return [
            cls._parameter(parameter)
            for parameter in sorted(parameters, key=lambda value: tuple(value))
        ]

    @classmethod
    def _mapping_entries(cls, mapping, value_name):
        return [
            {"parameter": cls._parameter(parameter), value_name: cls._jsonable(value)}
            for parameter, value in mapping.items()
        ]

    def configure_recording(self, output_directory, experiment_config=None):
        """Enable crash-tolerant JSONL recording for a training run."""
        self._record_directory = Path(output_directory)
        self._record_directory.mkdir(parents=True, exist_ok=True)
        self._experiment_record_config = dict(experiment_config or {})
        # 训练开始前就落盘配置；即使中途异常退出，也能确认实际运行口径。
        self._write_recording_config()
        return self

    def _recording_payload(self):
        grid = getattr(getattr(self.data, "paramdomain", None), "grid_points", None)
        grid_array = None if grid is None else np.asarray(grid, dtype=np.float32)
        model = {
            "model_class": type(self).__name__,
            "data_class": type(self.data).__name__,
            "network_class": type(self.net).__name__,
            "trainable_parameter_count": int(
                sum(parameter.numel() for parameter in self.net.parameters())
            ),
            "network_parameter_dtypes": sorted(
                {str(parameter.dtype) for parameter in self.net.parameters()}
            ),
            "parameter_selection_strategy": getattr(
                self.data, "param_select_strategy", None
            ),
            "max_replay_num_params": getattr(
                self.data, "max_replay_num_params", None
            ),
            "replay_sample_mode": getattr(
                self.data, "replay_sample_mode", "legacy_sparse"
            ),
            "initial_parameters": self._initial_parameter_snapshot,
            "current_parameters_at_last_recording": self._jsonable(
                getattr(self.data, "x_params", None)
            ),
        }
        if grid_array is not None and grid_array.size:
            model["parameter_grid"] = {
                "shape": list(grid_array.shape),
                "min": np.min(grid_array, axis=0).tolist(),
                "max": np.max(grid_array, axis=0).tolist(),
            }
        return {
            "schema_version": self.active_search_record.schema_version,
            "search": self._jsonable(self._search_configuration),
            "reference_metrics": (
                self._reference_metric_callback.describe()
                if self._reference_metric_callback is not None
                else {"enabled": False}
            ),
            "experiment": self._jsonable(self._experiment_record_config),
            "model": model,
            "compile_stages": self._jsonable(self._compile_history),
            "training_stages": self._jsonable(self._train_history),
            "optimizer_transitions": self._jsonable(self._optimizer_transitions),
        }

    def _write_recording_config(self):
        if self._record_directory is None:
            return
        (self._record_directory / "recording_config.json").write_text(
            json.dumps(self._recording_payload(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def compile(self, *args, regularize_param=None, **kwargs):
        metrics = kwargs.get("metrics")
        if metrics:
            kwargs["metrics"] = [
                get_project_metric(metric)
                if metric == "max absolute error"
                else metric
                for metric in metrics
            ]
        optimizer = args[0] if args else kwargs.get("optimizer")
        optimizer_requested = optimizer
        if optimizer == "L-BFGS-B":
            # 历史脚本使用 L-BFGS-B 名称；PyTorch 后端实际统一走 DeepXDE 的 L-BFGS。
            if args:
                args = ("L-BFGS", *args[1:])
            else:
                kwargs["optimizer"] = "L-BFGS"
            optimizer = "L-BFGS"
        learning_rate = kwargs.get("lr")
        if learning_rate is None and len(args) > 1:
            learning_rate = args[1]
        # 先让 DeepXDE 构建 loss/outputs，再按需替换为参数分支专用 optimizer。
        result = super().compile(*args, **kwargs)

        self._compile_history.append(
            {
                "stage": len(self._compile_history),
                "optimizer_requested": str(optimizer_requested),
                "optimizer_effective": str(optimizer),
                "learning_rate": learning_rate,
                "metrics": [
                    metric if isinstance(metric, str) else getattr(metric, "__name__", str(metric))
                    for metric in (metrics or [])
                ],
                "loss": self._jsonable(kwargs.get("loss")),
                "loss_weights": self._jsonable(kwargs.get("loss_weights")),
                "regularize_param": regularize_param,
            }
        )
        self._write_recording_config()

        if regularize_param:
            if not hasattr(self.net, "get_regularized_parameters"):
                raise TypeError(
                    "regularize_param requires a network implementing "
                    "get_regularized_parameters()."
                )
            regularized, unregularized = self.net.get_regularized_parameters()
            if optimizer == "adam":
                # Adam 阶段：只有 ParamFNN 参数分支使用 weight decay，其余参数不正则。
                self.opt = torch.optim.Adam(
                    [
                        {"params": regularized, "weight_decay": regularize_param},
                        {"params": unregularized},
                    ],
                    lr=learning_rate,
                )
            elif optimizer == "L-BFGS":
                from deepxde.optimizers.config import LBFGS_options

                # L-BFGS 阶段：optimizer 只接收非参数分支，参数分支仍在网络中前向计算，
                # 但不会被更新，因此实现“冻结参数分支”。
                self.opt = torch.optim.LBFGS(
                    unregularized,
                    lr=1,
                    max_iter=LBFGS_options["iter_per_step"],
                    max_eval=LBFGS_options["fun_per_step"],
                    tolerance_grad=LBFGS_options["gtol"],
                    tolerance_change=LBFGS_options["ftol"],
                    history_size=LBFGS_options["maxcor"],
                    line_search_fn=None,
                )
            else:
                raise NotImplementedError(
                    f"Parameter-branch regularization is unsupported for {optimizer}."
                )
            self.lr_scheduler = None
        return result

    def configure_reference_metrics(
        self,
        panel,
        output_directory,
        *,
        every_steps=2000,
        batch_size=16384,
    ):
        """Attach a truth-based monitoring callback that cannot affect optimization."""

        from cl_pinn.training.reference_metrics import FixedReferenceMetricCallback

        self._reference_metric_callback = FixedReferenceMetricCallback(
            panel,
            output_directory,
            every_steps=every_steps,
            batch_size=batch_size,
        )
        self._write_recording_config()
        return self._reference_metric_callback

    def train(self, *args, resample_every=None, **kwargs):
        self._resample_every = resample_every
        if self._reference_metric_callback is not None:
            callbacks = list(kwargs.get("callbacks") or [])
            if all(
                callback is not self._reference_metric_callback
                for callback in callbacks
            ):
                callbacks.append(self._reference_metric_callback)
            kwargs["callbacks"] = callbacks
        start = time.perf_counter()
        result = super().train(*args, **kwargs)
        self.time_cost = int(time.perf_counter() - start)
        iterations = kwargs.get("iterations")
        if iterations is None and args:
            iterations = args[0]
        self._train_history.append(
            {
                "stage": len(self._train_history),
                "compile_stage": max(0, len(self._compile_history) - 1),
                "requested_iterations": iterations,
                "resample_every": resample_every,
                "display_every": kwargs.get("display_every"),
                "batch_size": kwargs.get("batch_size"),
                "time_seconds": self.time_cost,
                "final_step": int(self.train_state.step),
                "final_train_loss_components": np.asarray(
                    self.train_state.loss_train, dtype=np.float32
                ).tolist(),
                # DeepXDE 的 loss_test 是固定/重采样配点上的 physics/约束 loss，
                # 不是相对于解析解或仿真真值的测试误差。
                "final_physics_train_loss_components": np.asarray(
                    self.train_state.loss_train, dtype=np.float32
                ).tolist(),
                "final_physics_validation_loss_components": np.asarray(
                    self.train_state.loss_test, dtype=np.float32
                ).tolist(),
                "final_test_loss_components": np.asarray(
                    self.train_state.loss_test, dtype=np.float32
                ).tolist(),
                "final_metrics_test": self._jsonable(self.train_state.metrics_test),
                "lbfgs": self._jsonable(self.last_lbfgs_run),
            }
        )
        self._write_recording_config()
        return result

    def get_time_cost(self):
        return self.time_cost

    def save(self, save_path, *args, **kwargs):
        """Preserve the submitted convention that a directory stores model files."""
        destination = Path(save_path)
        output_directory = destination if destination.is_dir() else destination.parent
        if destination.is_dir() or str(save_path).endswith(("/", "\\")):
            destination.mkdir(parents=True, exist_ok=True)
            save_path = str(destination / "model")
            output_directory = destination
        saved_model = super().save(save_path, *args, **kwargs)
        parameters = getattr(self.data, "x_params", None)
        if parameters is not None:
            output_directory.mkdir(parents=True, exist_ok=True)
            (output_directory / "parameter_set.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "strategy": getattr(self.data, "param_select_strategy", None),
                        "parameters": self._jsonable(
                            np.asarray(parameters, dtype=np.float32)
                        ),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        if self.active_search_record.params_record:
            # 二进制记录用于兼容旧分析；同时导出 JSON/CSV 供人工审计和跨环境读取。
            output_directory.mkdir(parents=True, exist_ok=True)
            torch.save(
                self.active_search_record,
                output_directory
                / f"active_search_record-{self.train_state.iteration}.pt",
            )
            self._write_active_search_exports(output_directory)
        return saved_model

    def _step_payload(self, step):
        search = self.active_search_record.search_record.get(step, {})
        parameter_states = getattr(
            self.active_search_record, "parameter_state_record", {}
        )
        return {
            "step": int(step),
            "parameters": self.active_search_record.params_record.get(step, []),
            "parameter_states": parameter_states.get(step, {}),
            "parameter_losses": self._mapping_entries(
                self.active_search_record.loss_record.get(step, {}), "loss"
            ),
            "sample_counts": self._mapping_entries(
                self.active_search_record.params_sample_num_record.get(step, {}),
                "count",
            ),
            "loss_weights": self._mapping_entries(
                self.active_search_record.params_loss_weight_record.get(step, {}),
                "weight",
            ),
            "training": self.active_search_record.training_record.get(step, {}),
            "search": search,
        }

    def _write_active_search_exports(self, output_directory):
        steps = [
            self._step_payload(step)
            for step in sorted(self.active_search_record.params_record)
        ]
        payload = {
            "schema_version": self.active_search_record.schema_version,
            "search_configuration": self._search_configuration,
            "steps": steps,
        }
        (output_directory / "active_search_record.json").write_text(
            json.dumps(self._jsonable(payload), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        with (output_directory / "search_steps.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fieldnames = [
                "step", "mode", "new_parameter", "new_score",
                "replayed_parameter", "replayed_score",
                "replaceable_parameter", "replaceable_score",
                "dense_parameters", "replay_parameters",
                "added_parameters", "entered_replay_parameters",
                "restored_dense_parameters",
                "train_loss_total", "test_loss_total", "metrics_test",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in steps:
                selection = item["search"].get("selection", {})
                training = item["training"]
                row = {"step": item["step"], "mode": item["search"].get("mode")}
                for name in ("new", "replayed", "replaceable"):
                    candidate = selection.get(name, {})
                    row[f"{name}_parameter"] = json.dumps(
                        self._jsonable(candidate.get("parameter")), separators=(",", ":")
                    )
                    row[f"{name}_score"] = candidate.get("score")
                states = item.get("parameter_states", {})
                for name in (
                    "dense_parameters",
                    "replay_parameters",
                    "added_parameters",
                    "entered_replay_parameters",
                    "restored_dense_parameters",
                ):
                    row[name] = json.dumps(
                        self._jsonable(states.get(name, [])),
                        separators=(",", ":"),
                    )
                row["train_loss_total"] = training.get("train_loss_total")
                row["test_loss_total"] = training.get("test_loss_total")
                row["metrics_test"] = json.dumps(
                    self._jsonable(training.get("metrics_test", [])), separators=(",", ":")
                )
                writer.writerow(row)

        with (output_directory / "parameter_state_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            parameter_dimension = max(
                (
                    len(parameter)
                    for item in steps
                    for parameter in item.get("parameters", [])
                ),
                default=0,
            )
            parameter_fields = [
                f"parameter_{index + 1}"
                for index in range(parameter_dimension)
            ]
            fieldnames = [
                "step",
                *parameter_fields,
                "state_after_step",
                "transition_at_step",
                "sample_count",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in steps:
                states = item.get("parameter_states", {})
                replay = {
                    tuple(float(component) for component in parameter)
                    for parameter in states.get("replay_parameters", [])
                }
                added = {
                    tuple(float(component) for component in parameter)
                    for parameter in states.get("added_parameters", [])
                }
                entered = {
                    tuple(float(component) for component in parameter)
                    for parameter in states.get("entered_replay_parameters", [])
                }
                restored = {
                    tuple(float(component) for component in parameter)
                    for parameter in states.get("restored_dense_parameters", [])
                }
                sample_counts = {
                    tuple(
                        float(component)
                        for component in (entry.get("parameter") or [])
                    ): entry.get("count")
                    for entry in item.get("sample_counts", [])
                }
                for parameter_value in item.get("parameters", []):
                    parameter = tuple(
                        float(component) for component in parameter_value
                    )
                    if parameter in added:
                        transition = "new"
                    elif parameter in entered:
                        transition = "entered_replay"
                    elif parameter in restored:
                        transition = "restored_dense"
                    else:
                        transition = "unchanged"
                    row = {
                        "step": item["step"],
                        "state_after_step": (
                            "replay" if parameter in replay else "dense"
                        ),
                        "transition_at_step": transition,
                        "sample_count": sample_counts.get(parameter),
                    }
                    row.update(
                        {
                            name: (
                                parameter[index]
                                if index < len(parameter)
                                else None
                            )
                            for index, name in enumerate(parameter_fields)
                        }
                    )
                    writer.writerow(row)

        parameter_dimension = max(
            (
                len(loss_item.get("parameter") or [])
                for item in steps
                for loss_item in item.get("parameter_losses", [])
            ),
            default=0,
        )
        parameter_fields = [
            f"parameter_{index + 1}" for index in range(parameter_dimension)
        ]
        with (output_directory / "parameter_test_loss_history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fieldnames = [
                "step",
                *parameter_fields,
                "raw_parameter_test_loss",
                "in_current_training_set",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in steps:
                trained_parameters = {
                    tuple(float(component) for component in parameter)
                    for parameter in item.get("parameters", [])
                }
                for loss_item in item.get("parameter_losses", []):
                    parameter = [
                        float(component)
                        for component in (loss_item.get("parameter") or [])
                    ]
                    row = {
                        "step": item["step"],
                        "raw_parameter_test_loss": loss_item.get("loss"),
                        "in_current_training_set": (
                            tuple(parameter) in trained_parameters
                        ),
                    }
                    row.update(
                        {
                            name: (
                                parameter[index]
                                if index < len(parameter)
                                else None
                            )
                            for index, name in enumerate(parameter_fields)
                        }
                    )
                    writer.writerow(row)

        with (output_directory / "search_candidates.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fieldnames = ["step", "rank", "parameter", "mean", "std", "acquisition", "selected"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for item in steps:
                selected = item["search"].get("selection", {}).get("new", {}).get("parameter")
                candidates = sorted(
                    item["search"].get("candidates", []),
                    key=lambda candidate: candidate.get("acquisition", float("-inf")),
                    reverse=True,
                )
                for rank, candidate in enumerate(candidates, start=1):
                    writer.writerow(
                        {
                            "step": item["step"],
                            "rank": rank,
                            "parameter": json.dumps(candidate.get("parameter"), separators=(",", ":")),
                            "mean": candidate.get("mean"),
                            "std": candidate.get("std"),
                            "acquisition": candidate.get("acquisition"),
                            "selected": candidate.get("parameter") == selected,
                        }
                    )

    def restore(self, save_path, device=None, verbose=0):
        """Allow legacy inference scripts to restore an uncompiled PyTorch model."""
        if self.opt is None and str(save_path).endswith(".pt"):
            # Upstream DeepXDE builds ``outputs`` during compile. The submitted
            # restore path compiled automatically before prediction, so retain
            # that behavior without loading an incompatible saved optimizer.
            self.compile("adam", lr=1e-3)
            map_location = torch.device(device) if device is not None else None
            checkpoint = torch.load(
                save_path, map_location=map_location, weights_only=True
            )
            self.net.load_state_dict(checkpoint["model_state_dict"])
            return None
        return super().restore(save_path, device=device, verbose=verbose)

    def get_param_residue(self, parameter):
        """计算搜索阶段某一参数点的难度观测量。"""

        coords = self.data.x_corrds
        original_num_bcs = None
        if hasattr(self.data, "x_bc") and self.data.bcs:
            original_num_bcs = self.data.num_bcs
            coords = np.vstack([*self.data.x_bc, coords])
            self.data.num_bcs = self.data.num_bcs_single

        value = tuple2np(parameter)[None, :]
        inputs = self.data.combine_corrds_with_params(coords, value)
        targets = self.data.soln(inputs) if self.data.soln else None
        try:
            if self._use_pde_loss:
                # True：只看 PDE operator residual 的平均绝对值，不含 BC/IC。
                residual = self.predict(inputs, operator=self.data.pde)
                return float(np.mean(np.abs(residual)))
            # False：使用该参数在测试坐标上的 physics-informed loss 分量之和，
            # 包含案例实际定义的 PDE、BC 和 IC；这里不应用训练逐参数权重。
            losses = self._outputs_losses(
                False, inputs, targets, self.train_state.train_aux_vars
            )[1]
            return float(np.sum(losses))
        finally:
            if original_num_bcs is not None:
                self.data.num_bcs = original_num_bcs

    def set_loss_dict_greedy(self):
        transform = self._loss_transform
        # data_flag 沿用数据集的历史阶段开关；always 则从首次搜索起就应用分数变换。
        if self._loss_transform_policy == "data_flag" and not self.data.loss_transform:
            transform = None
        history, result = self._greedy_search.search(
            self.data.paramdomain.grid_points,
            self.data.paramdomain.get_corner_points(),
            self.data.x_param_coords_dict,
            self.data.x_param_replay,
            self.data.x_param_loss_dict,
            self.get_param_residue,
            loss_transform=transform,
        )
        return history, result.as_legacy_list()

    def set_loss_dict_bayesian(self):
        transform = self._loss_transform
        # 搜索分数变换只影响点的比较顺序，搜索历史仍保存原始参数 loss。
        if self._loss_transform_policy == "data_flag" and not self.data.loss_transform:
            transform = None
        history, result = self._bayesian_search.search(
            self.data.paramdomain.grid_points,
            self.data.paramdomain.get_corner_points(),
            self.data.x_param_coords_dict,
            self.data.x_param_replay,
            self.data.x_param_loss_dict,
            self.get_param_residue,
            loss_transform=transform,
        )
        return history, result.as_legacy_list()

    def configure_search(
        self,
        *,
        kappa=2.576,
        length_scale=1.0,
        mode="legacy_continuous",
        n_iter=10,
        transform=None,
        inverse_transform=None,
        random_state=None,
        proposal_mode="best_observed",
        diversity_strength=0.0,
        diversity_radius=0.1,
        grid_coverage_weight=0.0,
        coverage_include_corners=True,
        use_observed_selected_loss=False,
        replay_explore_first=False,
        loss_transform=None,
        loss_transform_policy="data_flag",
        exp_coeff=0.0,
        exp_coeff_dynamic=0.0,
        base_weight=None,
        use_pde_loss=False,
    ):
        # mode 只选择 BO 的实现方式；权重、参数空间变换和 use_pde_loss
        # 在下方分别配置，不能根据方法名隐式推断。
        if mode == "discrete":
            self._bayesian_search = BayesianGridSearch(
                kappa,
                length_scale,
                transform,
                random_state=0 if random_state is None else random_state,
            )
        elif mode == "legacy_continuous":
            self._bayesian_search = LegacyContinuousBayesianSearch(
                kappa=kappa,
                length_scale=length_scale,
                n_iter=n_iter,
                transform=transform,
                inverse_transform=inverse_transform,
                random_state=random_state,
                proposal_mode=proposal_mode,
                diversity_strength=diversity_strength,
                diversity_radius=diversity_radius,
                grid_coverage_weight=grid_coverage_weight,
                coverage_include_corners=coverage_include_corners,
                use_observed_selected_loss=use_observed_selected_loss,
            )
        else:
            raise ValueError(f"Unknown Bayesian search mode: {mode}")
        self._search_configuration = {
            "mode": mode,
            "kappa": kappa,
            "length_scale": length_scale,
            "n_iter": n_iter,
            "random_state": 0 if random_state is None else random_state,
            "proposal_mode": proposal_mode,
            "diversity_strength": diversity_strength,
            "diversity_radius": diversity_radius,
            "grid_coverage_weight": grid_coverage_weight,
            "coverage_include_corners": coverage_include_corners,
            "use_observed_selected_loss": use_observed_selected_loss,
            "replay_explore_first": replay_explore_first,
            "loss_transform_policy": loss_transform_policy,
            "use_pde_loss": use_pde_loss,
            "exp_coeff": exp_coeff,
            "exp_coeff_dynamic": exp_coeff_dynamic,
            "has_parameter_transform": transform is not None,
            "has_inverse_transform": inverse_transform is not None,
            "has_loss_transform": loss_transform is not None,
            "has_base_weight": base_weight is not None,
        }
        if loss_transform_policy not in {"data_flag", "always"}:
            raise ValueError(f"Unknown loss transform policy: {loss_transform_policy}")
        self._loss_transform = loss_transform
        self._loss_transform_policy = loss_transform_policy
        self._use_pde_loss = use_pde_loss
        # 训练逐参数权重与 BO 分数变换是两个对象；允许消融时单独开关。
        self.data.loss_weighter = DynamicLossWeighter(
            exp_coeff, exp_coeff_dynamic, base_weight
        )
        self.data.replay_buffer.explore_new_before_replay = bool(replay_explore_first)
        self._write_recording_config()
        return self

    def _train_sgd(self, iterations, display_every, verbose=1):
        # Adam 每步仍委托 DeepXDE 完成梯度更新；本层只在固定周期插入
        # “评估参数 -> 搜索 -> 更新参数/回放 -> 重采样 -> 记录”的 CL-PINN 流程。
        for index in range(iterations):
            self.callbacks.on_epoch_begin()
            self.callbacks.on_batch_begin()
            self.train_state.set_data_train(
                *self.data.train_next_batch(self.batch_size)
            )
            self._train_step(
                self.train_state.X_train,
                self.train_state.y_train,
                self.train_state.train_aux_vars,
            )
            self.train_state.iteration += 1
            self.train_state.step += 1
            if self.train_state.step % display_every == 0 or index + 1 == iterations:
                self._test(verbose=verbose)

            if (
                self._resample_every
                and self.train_state.step % self._resample_every == 0
                and self.data.param_select_strategy
                in {
                    "active_greedy",
                    "active_greedy_replay",
                    "active_cl",
                    "active_cl_replay",
                }
            ):
                # 搜索发生在当前训练步完成之后，新参数从下一批训练数据开始生效。
                if self.data.param_select_strategy.startswith("active_cl"):
                    history, result = self.set_loss_dict_bayesian()
                else:
                    history, result = self.set_loss_dict_greedy()
                self.data.x_param_loss_dict = history
                self.data.active_search_result = result
                self.data.resample_train_points()
                self._record_active_search()

            self.callbacks.on_batch_end()
            self.callbacks.on_epoch_end()
            if self.stop_training:
                break

    @staticmethod
    def _weight_statistics(weights):
        values = np.asarray(list(weights.values()), dtype=np.float64)
        if values.size == 0:
            return {"count": 0, "min": None, "max": None, "max_min_ratio": None}
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        return {
            "count": int(values.size),
            "min": minimum,
            "max": maximum,
            "max_min_ratio": maximum / minimum if minimum > 0 else None,
        }

    def _prepare_lbfgs_loss_weights(self):
        """恢复投稿代码在 Adam→L-BFGS 边界执行的权重阶段切换。"""
        if not getattr(self.data, "param_select_strategy", "").startswith("active_cl"):
            return
        if not getattr(self.data, "x_param_loss_dict", None):
            return

        weighter = self.data.loss_weighter
        before = dict(getattr(self.data, "x_param_loss_weight_dict", {}))
        previous_exp_coeff = float(weighter.exp_coeff)
        previous_exp_coeff_dynamic = float(weighter.exp_coeff_dynamic)
        # L-BFGS 阶段关闭依赖当前 loss 和下降率的动态指数项，但保留方程的 base_weight。
        weighter.exp_coeff = 0.0
        weighter.exp_coeff_dynamic = 0.0

        refresh = getattr(self.data, "refresh_parameter_loss_weights", None)
        if refresh is None:
            raise TypeError(
                "Active CL data must implement refresh_parameter_loss_weights()."
            )
        # 只刷新现有样本的权重，不改变参数集合、回放状态或坐标采样。
        refresh()
        after = dict(self.data.x_param_loss_weight_dict)
        self._optimizer_transitions.append(
            {
                "transition": "adam_to_lbfgs",
                "iteration": int(self.train_state.iteration),
                "exp_coeff_before": previous_exp_coeff,
                "exp_coeff_dynamic_before": previous_exp_coeff_dynamic,
                "exp_coeff_after": 0.0,
                "exp_coeff_dynamic_after": 0.0,
                "weights_before": self._weight_statistics(before),
                "weights_after": self._weight_statistics(after),
            }
        )
        self._write_recording_config()

    def _train_pytorch_lbfgs(self, verbose=1):
        self._prepare_lbfgs_loss_weights()
        return super()._train_pytorch_lbfgs(verbose=verbose)

    def _record_active_search(self):
        step = self.train_state.step
        if not hasattr(self.active_search_record, "parameter_state_record"):
            # 兼容从 schema-v2 二进制记录恢复的 dataclass 实例。
            self.active_search_record.parameter_state_record = {}
        current_parameters = self._parameter_set(self.data.x_params)
        current_replay = self._parameter_set(
            getattr(self.data, "x_param_replay", None)
        )
        current_replay.intersection_update(current_parameters)
        current_dense = current_parameters - current_replay
        added = current_parameters - self._previous_parameter_snapshot
        entered_replay = current_replay - self._previous_replay_snapshot
        restored_dense = (
            self._previous_replay_snapshot - current_replay
        ) & current_parameters
        self.active_search_record.parameter_state_record[step] = {
            "source": "direct_runtime_snapshot",
            "dense_parameters": self._sorted_parameters(current_dense),
            "replay_parameters": self._sorted_parameters(current_replay),
            "added_parameters": self._sorted_parameters(added),
            "entered_replay_parameters": self._sorted_parameters(
                entered_replay
            ),
            "restored_dense_parameters": self._sorted_parameters(
                restored_dense
            ),
        }
        self._previous_parameter_snapshot = current_parameters
        self._previous_replay_snapshot = current_replay
        # loss_record 保存 raw 参数 loss；search_record 另存变换后的比较分数和 GP 轨迹。
        self.active_search_record.loss_record[step] = {
            parameter: losses[-1]
            for parameter, losses in self.data.x_param_loss_dict.items()
        }
        self.active_search_record.params_record[step] = self.data.x_params.tolist()
        self.active_search_record.params_sample_num_record[step] = (
            self.data.get_param_sample_num_dict()
        )
        self.active_search_record.params_loss_weight_record[step] = dict(
            self.data.x_param_loss_weight_dict
        )
        self.active_search_record.search_record[step] = self._jsonable(
            getattr(self._bayesian_search, "last_trace", None) or {
                "mode": "greedy",
                "selection": {
                    "new": {
                        "parameter": self.data.active_search_result[0][0],
                        "score": self.data.active_search_result[0][1],
                    },
                    "replayed": {
                        "parameter": self.data.active_search_result[1][0],
                        "score": self.data.active_search_result[1][1],
                    },
                    "replaceable": {
                        "parameter": self.data.active_search_result[2][0],
                        "score": self.data.active_search_result[2][1],
                    },
                },
            }
        )
        loss_train = np.asarray(self.train_state.loss_train, dtype=np.float32)
        loss_test = np.asarray(self.train_state.loss_test, dtype=np.float32)
        self.active_search_record.training_record[step] = {
            "train_loss_components": loss_train.tolist(),
            "train_loss_total": float(np.sum(loss_train)),
            "test_loss_components": loss_test.tolist(),
            "test_loss_total": float(np.sum(loss_test)),
            "physics_train_loss_components": loss_train.tolist(),
            "physics_train_loss_total": float(np.sum(loss_train)),
            "physics_validation_loss_components": loss_test.tolist(),
            "physics_validation_loss_total": float(np.sum(loss_test)),
            "metrics_test": self._jsonable(self.train_state.metrics_test),
            "best_loss_train": float(self.train_state.best_loss_train),
            "iteration": int(self.train_state.iteration),
        }
        if self._record_directory is not None:
            payload = self._jsonable(self._step_payload(step))
            with (self._record_directory / "search_trace.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

            # 完整搜索轨迹用于审计；参数事件只在集合或回放稀疏状态变化时记录。
            event_signature = (
                tuple(
                    tuple(f"{float(component):.4e}" for component in parameter)
                    for parameter in np.asarray(self.data.x_params, dtype=np.float32)
                ),
                tuple(
                    sorted(
                        (
                            tuple(str(component) for component in parameter),
                            int(count),
                        )
                        for parameter, count in self.data.get_param_sample_num_dict().items()
                    )
                ),
                tuple(
                    sorted(
                        tuple(float(component) for component in parameter)
                        for parameter in getattr(
                            self.data, "x_param_replay", set()
                        )
                    )
                ),
            )
            if event_signature != self._last_parameter_event_signature:
                with (self._record_directory / "parameter_events.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._last_parameter_event_signature = event_signature

    def test_param(self, finetune_param):
        # 临时把数据切换到单一固定参数，只用于评估/微调，不再触发主动搜索。
        self.data.param_select_strategy = "fixed"
        self.data.parameter_sampler = FixedSampler()
        self.data.x_params_fixed = np.asarray(finetune_param, dtype=np.float32)
        self.data.resample_train_points()
        self.train_state.set_data_train(*self.data.train_next_batch(self.batch_size))
        self._test()
