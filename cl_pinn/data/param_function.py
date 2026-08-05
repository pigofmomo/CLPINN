"""Parameterized continuous-function dataset."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from deepxde import config
from deepxde.data.data import Data
from deepxde.utils import run_if_any_none, run_if_all_none

from .loss_weighting import DynamicLossWeighter
from .replay import ReplayBuffer
from .samplers import STATELESS_STRATEGIES, get_parameter_sampler
from .utils import np2tuple, tuple2np


ACTIVE_STRATEGIES = {
    "active_greedy",
    "active_greedy_replay",
    "active_cl",
    "active_cl_replay",
}


class ParamFunction(Data):
    """把坐标与参数拼成网络输入，并维护主动采样、回放和逐参数权重。"""

    def __init__(
        self,
        geometry,
        paramdomain,
        param_function,
        num_train,
        num_test,
        num_params,
        train_distribution="uniform",
        online=False,
        x_params_fixed=None,
        param_select_strategy="fixed",
        max_replay_num_params=None,
    ):
        if param_select_strategy not in STATELESS_STRATEGIES | ACTIVE_STRATEGIES:
            raise ValueError(f"Unknown parameter strategy: {param_select_strategy}")
        self.geom = geometry
        self.paramdomain = paramdomain
        self.func = param_function
        self.num_train = num_train
        self.num_test = num_test
        self.num_params = num_params
        self.dist_train = train_distribution
        self.online = online
        self.param_select_strategy = param_select_strategy
        self.max_replay_num_params = max_replay_num_params
        self.dtype = config.real(np)
        self.x_params_fixed = (
            None if x_params_fixed is None else np.asarray(x_params_fixed, dtype=self.dtype)
        )
        if param_select_strategy.endswith("_replay") and (
            max_replay_num_params is None or max_replay_num_params < num_params
        ):
            raise ValueError("Replay requires max_replay_num_params >= num_params.")

        sample = (
            geometry.uniform_points
            if train_distribution == "uniform"
            else lambda count, boundary=True: geometry.random_points(
                count, random=train_distribution
            )
        )
        # 稠密坐标用于当前重点参数；回放参数只保留约 1/10 坐标以降低资源占用。
        self.x_corrds = sample(num_train, boundary=True).astype(self.dtype)
        self.x_corrds_sparse = sample(max(1, int(num_train / 10)), boundary=True).astype(
            self.dtype
        )
        self.x_corrds_test = geometry.uniform_points(num_test, boundary=True).astype(
            self.dtype
        )
        self.train_x = self.train_y = None
        self.test_x = self.test_y = None
        self.x_params = None
        self.x_param_loss_dict = {}
        self.x_param_coords_dict = {}
        self.x_param_loss_weight_dict = {}
        self.x_param_loss_weight = None
        self.x_param_replay = set()
        # 参数域角点提供边界覆盖，回放过程中始终保持稠密，不能成为被替换点。
        protected_parameters = {
            np2tuple(point) for point in self.paramdomain.get_corner_points()
        }
        self.replay_buffer = ReplayBuffer(
            sparse_parameters=self.x_param_replay,
            protected_parameters=protected_parameters,
        )
        self.active_search_result = None
        self.loss_transform = False
        self.loss_weighter = DynamicLossWeighter()
        self.parameter_sampler = (
            get_parameter_sampler(param_select_strategy)
            if param_select_strategy in STATELESS_STRATEGIES
            else None
        )

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None, add_weight=False):
        # 测试 loss 保持原始尺度；只有训练 loss 展开并应用逐样本参数权重。
        if not add_weight or np.all(self.x_param_loss_weight == 1):
            return loss_fn(targets, outputs)
        weights = torch.as_tensor(self.x_param_loss_weight, dtype=outputs.dtype)
        return torch.mean(torch.square(targets - outputs) * weights)

    def losses_train(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return self.losses(targets, outputs, loss_fn, inputs, model, aux, True)

    def losses_test(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return self.losses(targets, outputs, loss_fn, inputs, model, aux, False)

    @staticmethod
    def combine_corrds_with_params(coords, params):
        return np.vstack(
            [np.hstack((coords, np.tile(param, (len(coords), 1)))) for param in params]
        )

    def _assemble(self):
        # 字典保存“参数 -> 坐标/权重”，这里展开成 DeepXDE 所需的逐样本矩阵：
        # 每行输入为 [坐标, 参数]，同一参数的所有坐标共享一个动态权重。
        points, weights = [], []
        for parameter, coords in self.x_param_coords_dict.items():
            value = tuple2np(parameter)[None, :]
            points.append(np.hstack((coords, np.tile(value, (len(coords), 1)))))
            weights.append(
                np.ones((len(coords), 1), dtype=self.dtype)
                * self.x_param_loss_weight_dict.get(parameter, 1.0)
            )
        self.x_param_loss_weight = np.vstack(weights)
        return np.vstack(points)

    @run_if_all_none("train_x", "train_y")
    def train_next_batch(self, batch_size=None):
        if self.parameter_sampler is not None:
            # UNI/FIX/FIX_RANDOM 是无状态策略，每次重建时由 sampler 给出完整参数集。
            self.x_params = self.parameter_sampler.select(
                self.paramdomain, self.num_params, self.x_params_fixed
            ).astype(self.dtype)
            self.x_param_coords_dict = {}
            add = self.x_params
        elif self.x_params is None:
            # 动态方法从角点开始，先保证整个参数域的边界被覆盖。
            self.x_params = self.paramdomain.get_corner_points().astype(self.dtype)
            self.x_param_coords_dict = {}
            add = self.x_params
        elif self.param_select_strategy in {"active_greedy", "active_cl"}:
            # 不带 replay 的动态方法只追加搜索得到的新点，达到稠密上限后停止扩张。
            add = []
            if len(self.x_params) < self.num_params and self.active_search_result:
                key = self.active_search_result[0][0]
                if key is not None:
                    value = tuple2np(key)[None, :]
                    self.x_params = np.vstack((self.x_params, value))
                    add = value
        else:
            # replay 方法还需在“新增、稀疏化、恢复稠密”三种状态之间作决策。
            add = self._update_replay()

        for parameter in add:
            key = np2tuple(parameter)
            self.x_param_coords_dict[key] = self.x_corrds
            self.x_param_loss_weight_dict[key] = 1.0
        if self.param_select_strategy.startswith("active_cl") and self.x_param_loss_dict:
            # 搜索完成后用最新参数 loss 刷新训练权重；AG 不启用这一机制。
            self.x_param_loss_weight_dict = self.loss_weighter.compute(
                self.x_params, self.x_param_loss_dict
            )
        self.train_x = self._assemble()
        self.train_y = self.func(self.train_x)
        return self.train_x, self.train_y

    def _update_replay(self):
        if not self.active_search_result:
            return []
        if len(self.x_params) < self.num_params:
            # 稠密槽位尚未占满时直接加入新点，不需要牺牲已有参数的采样密度。
            key = self.active_search_result[0][0]
            if key is None:
                return []
            value = tuple2np(key)[None, :]
            self.x_params = np.vstack((self.x_params, value))
            return value
        if len(self.x_params) >= self.max_replay_num_params:
            # 总参数数达到 replay 上限后仍可继续训练，但不再扩大参数集合。
            return []
        result = SimpleNamespace(
            new=SimpleNamespace(parameter=self.active_search_result[0][0], loss=self.active_search_result[0][1]),
            replayed=SimpleNamespace(parameter=self.active_search_result[1][0], loss=self.active_search_result[1][1]),
            replaceable=SimpleNamespace(parameter=self.active_search_result[2][0], loss=self.active_search_result[2][1]),
        )
        decision = self.replay_buffer.decide(result)
        # 决策对象只描述状态变化；本数据类负责同步实际坐标和逐参数权重。
        if decision.add_parameter is not None:
            value = tuple2np(decision.add_parameter)[None, :]
            self.x_params = np.vstack((self.x_params, value))
            self.x_param_coords_dict[decision.add_parameter] = self.x_corrds
            self.x_param_loss_weight_dict[decision.add_parameter] = 1.0
        if decision.make_sparse is not None:
            # 被认为已训练较好的点转为稀疏回放，保留少量样本以减轻遗忘。
            self.x_param_coords_dict[decision.make_sparse] = self.x_corrds_sparse
        if decision.make_dense is not None:
            # 回放点再次变难时恢复完整坐标，使其重新获得主要训练容量。
            self.x_param_coords_dict[decision.make_dense] = self.x_corrds
        self.replay_buffer.apply(decision)
        self.x_param_replay = self.replay_buffer.sparse_parameters
        return []

    @run_if_any_none("test_x", "test_y")
    def test(self):
        self.test_x = self.combine_corrds_with_params(self.x_corrds_test, self.x_params)
        self.test_y = self.func(self.test_x)
        return self.test_x, self.test_y

    def set_x_param_loss_weight(self):
        """重新计算参数权重，不改变当前参数集合或回放状态。"""
        self.x_param_loss_weight_dict = self.loss_weighter.compute(
            self.x_params, self.x_param_loss_dict
        )

    def refresh_parameter_loss_weights(self):
        """刷新训练损失实际读取的逐样本权重。"""
        self.set_x_param_loss_weight()
        # ``losses_train`` 读取展开后的数组；只重建数组，不触发参数重采样。
        self._assemble()

    def resample_train_points(self):
        self.train_x = self.train_y = None
        self.train_next_batch()
        self.test_x = self.test_y = None
        self.test()

    def soln(self, inputs):
        return self.func(inputs)

    def get_param_sample_num_dict(self):
        return {key: len(value) for key, value in self.x_param_coords_dict.items()}
