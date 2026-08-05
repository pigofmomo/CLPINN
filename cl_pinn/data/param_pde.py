"""Parameterized PDE datasets and continual-learning sampling strategies."""

from __future__ import annotations

import numpy as np
import torch
from types import SimpleNamespace

from deepxde import backend as bkd
from deepxde.data.data import Data
from deepxde.utils import get_num_args, run_if_all_none

from .samplers import STATELESS_STRATEGIES, get_parameter_sampler
from .replay import ReplayBuffer
from .loss_weighting import DynamicLossWeighter
from .utils import np2tuple, tuple2np

SUPPORTED_STRATEGIES = STATELESS_STRATEGIES | {
    "active_greedy",
    "active_greedy_replay",
    "active_cl",
    "active_cl_replay",
}


def _strategy_from_call(args, kwargs, position, default):
    if "param_select_strategy" in kwargs:
        return kwargs["param_select_strategy"]
    return args[position] if len(args) > position else default


class ParamPDE(Data):
    """参数化 PDE 数据集，统一管理 PDE/BC loss、参数采样、权重和回放状态。"""

    def __init__(
        self,
        geometry,
        paramdomain,
        param_pde,
        bcs,
        num_domain=0,
        num_boundary=0,
        num_test=None,
        num_params=None,
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        auxiliary_var_function=None,
        x_params_fixed=None,
        param_select_strategy="fixed",
        max_replay_num_params=None,
    ):
        if param_select_strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Independent ParamPDE does not support {param_select_strategy!r}."
            )
        if param_select_strategy in {"fixed", "fixed_random"} and x_params_fixed is None:
            raise ValueError(
                f"x_params_fixed is required for the {param_select_strategy} strategy."
            )
        if num_params is None or num_params <= 0:
            raise ValueError("num_params must be a positive integer.")
        if (
            param_select_strategy.endswith("_replay")
            and (max_replay_num_params is None or max_replay_num_params < num_params)
        ):
            raise ValueError(
                "max_replay_num_params must be at least num_params for replay."
            )

        self.max_replay_num_params = max_replay_num_params
        self.geom = geometry
        self.paramdomain = paramdomain
        self.dtype = np.asarray(paramdomain.grid_points).dtype
        self.pde = param_pde
        self.bcs = bcs if isinstance(bcs, (list, tuple)) else [bcs]
        self.num_domain = num_domain
        self.num_boundary = num_boundary
        self.num_test = num_test
        self.num_params = num_params
        self.train_distribution = train_distribution
        self.anchors = None if anchors is None else anchors.astype(self.dtype)
        self.exclusions = exclusions
        self.soln = solution
        self.auxiliary_var_fn = auxiliary_var_function
        self.x_params_fixed = (
            None if x_params_fixed is None else x_params_fixed.astype(self.dtype)
        )
        self.param_select_strategy = param_select_strategy
        self.parameter_sampler = (
            get_parameter_sampler(param_select_strategy)
            if param_select_strategy in STATELESS_STRATEGIES
            else None
        )

        self.train_x_all = None
        self.train_x_bc = None
        self.num_bcs = []
        self.num_bcs_single = []
        self.train_x = self.train_y = None
        self.test_x = self.test_y = None
        self.train_aux_vars = self.test_aux_vars = None

        self.x_params = None
        self.x_param_loss_dict = {}
        self.x_param_coords_dict = {}
        self.x_param_bcs_dict = {}
        self.x_param_loss_weight_dict = {}
        self.x_param_replay = set()
        # 角点代表参数域边界，始终作为稠密锚点保留，不能被 replay 稀疏化。
        protected_parameters = {
            np2tuple(point) for point in self.paramdomain.get_corner_points()
        }
        self.replay_buffer = ReplayBuffer(
            sparse_parameters=self.x_param_replay,
            protected_parameters=protected_parameters,
        )
        self.active_search_result = None
        self.loss_transform = False
        self.kdtree = None
        self.x_coords_loss_weight = None
        self.x_bcs_loss_weight = None
        self.x_all_loss_weight = None
        self.loss_weighter = DynamicLossWeighter()

        if self.num_domain > 0:
            # 先临时把采样预算缩到 1/10，生成 replay 专用稀疏 PDE/BC 点；
            # 随后恢复原预算生成普通稠密点，两套坐标在训练过程中只做引用切换。
            original_num_domain = self.num_domain
            self.num_domain = int(self.num_domain / 10)
            self.x_corrds_sparse = self.train_points()
            self.num_domain = original_num_domain
            if self.num_boundary > 0:
                original_num_boundary = self.num_boundary
                self.num_boundary = int(self.num_boundary / 10)
                self.x_bc_sparse = self.bc_points()
                self.num_boundary = original_num_boundary

        self.train_x_all = None
        self.train_x_bc = None
        if self.num_domain > 0:
            self.x_corrds = self.train_points()
            if self.num_boundary > 0:
                self.x_bc = self.bc_points()
                self.num_bcs_single = list(map(len, self.x_bc))

        self.train_next_batch()
        self.test()

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None, add_weight=False):
        # residuals 只包含 PDE operator 输出；BC/IC 由各约束对象随后单独计算。
        residuals = []
        if self.pde is not None:
            if get_num_args(self.pde) == 2:
                residuals = self.pde(inputs, outputs)
            elif get_num_args(self.pde) == 3:
                if self.auxiliary_var_fn is None:
                    if aux is None or len(aux) == 1:
                        raise ValueError("Auxiliary variable function not defined.")
                    residuals = self.pde(inputs, outputs, unknowns=aux[1])
                else:
                    residuals = self.pde(inputs, outputs, model.net.auxiliary_vars)
            if not isinstance(residuals, (list, tuple)):
                residuals = [residuals]

        if not isinstance(loss_fn, (list, tuple)):
            loss_fn = [loss_fn] * (len(residuals) + len(self.bcs))
        elif len(loss_fn) != len(residuals) + len(self.bcs):
            raise ValueError(
                f"There are {len(residuals) + len(self.bcs)} errors, "
                f"but only {len(loss_fn)} losses."
            )

        # DeepXDE 的输入顺序是所有 BC/IC 点在前、PDE 点在后；starts 划出每个约束区间。
        starts = list(map(int, np.cumsum([0] + self.num_bcs)))
        pde_errors = [residual[starts[-1] :] for residual in residuals]
        losses = []
        for index, error in enumerate(pde_errors):
            if add_weight:
                # 同一套逐参数权重同时作用于 PDE 与案例实际存在的 BC/IC。
                weights = torch.as_tensor(
                    self.x_all_loss_weight[starts[-1] :], dtype=error.dtype
                )
                losses.append(self._apply_loss(loss_fn[index], error, weights))
            else:
                losses.append(loss_fn[index](bkd.zeros_like(error), error))

        for index, bc in enumerate(self.bcs):
            beg, end = starts[index], starts[index + 1]
            error = bc.error(self.train_x, inputs, outputs, beg, end)
            if add_weight:
                weights = torch.as_tensor(
                    self.x_all_loss_weight[beg:end], dtype=error.dtype
                )
                losses.append(self._apply_loss(loss_fn[len(pde_errors) + index], error, weights))
            else:
                losses.append(
                    loss_fn[len(pde_errors) + index](bkd.zeros_like(error), error)
                )
        return losses

    @staticmethod
    def _apply_loss(loss_function, error, weights):
        zeros = bkd.zeros_like(error)
        if torch.all(weights == 1):
            # Works with both the submitted weighted loss and upstream DeepXDE.
            return loss_function(zeros, error)
        try:
            # 兼容第一次投稿 fork 中支持 sample weight 的 loss 签名。
            return loss_function(zeros, error, weight=weights)
        except TypeError:
            # Upstream DeepXDE's MSE has no sample-weight argument. Parameterized
            # PDE experiments use MSE, so compute its weighted form explicitly.
            return torch.mean(torch.square(error) * weights)

    def losses_train(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return self.losses(targets, outputs, loss_fn, inputs, model, aux, True)

    def losses_test(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return self.losses(targets, outputs, loss_fn, inputs, model, aux, False)

    @run_if_all_none("train_x_all")
    def train_points(self):
        points = np.empty((0, self.geom.dim), dtype=self.dtype)
        if self.num_domain > 0:
            if self.train_distribution == "uniform":
                points = self.geom.uniform_points(self.num_domain, boundary=False)
            else:
                points = self.geom.random_points(
                    self.num_domain, random=self.train_distribution
                )
        if self.num_boundary > 0:
            if self.train_distribution == "uniform":
                boundary = self.geom.uniform_boundary_points(self.num_boundary)
            else:
                boundary = self.geom.random_boundary_points(
                    self.num_boundary, random=self.train_distribution
                )
            points = np.vstack((boundary, points)).astype(self.dtype)
        if self.anchors is not None:
            points = np.vstack((self.anchors, points))
        if self.exclusions is not None:
            points = np.asarray(
                [
                    point
                    for point in points
                    if not any(np.allclose(point, item) for item in self.exclusions)
                ]
            )
        self.train_x_all = points.astype(self.dtype)
        return self.train_x_all

    @run_if_all_none("train_x_bc")
    def bc_points(self):
        self.train_x_bc = [
            bc.collocation_points(self.train_x_all).astype(self.dtype) for bc in self.bcs
        ]
        return self.train_x_bc

    @staticmethod
    def combine_corrds_with_params(coords, params):
        return np.vstack(
            [np.hstack((coords, np.tile(param, (len(coords), 1)))) for param in params]
        )

    def _sum_param_coords(self):
        # 展开为 [空间/时间坐标, PDE 参数]；每个样本继承所属参数点的训练权重。
        points = []
        weights = []
        for parameter, coords in self.x_param_coords_dict.items():
            value = tuple2np(parameter)[None, :].astype(self.dtype)
            points.append(np.hstack((coords, np.tile(value, (len(coords), 1)))))
            weights.append(
                np.ones((len(coords), 1), dtype=self.dtype)
                * self.x_param_loss_weight_dict.get(parameter, 1.0)
            )
        self.x_coords_loss_weight = np.vstack(weights)
        return np.vstack(points)

    def _sum_param_bcs(self):
        # 必须按 BC/IC 类型分组后再拼接，保证 num_bcs 与 DeepXDE 的切片顺序一致。
        bc_points = [[] for _ in self.bcs]
        bc_weights = [[] for _ in self.bcs]
        num_bcs = [0 for _ in self.bcs]
        for parameter, parameter_bcs in self.x_param_bcs_dict.items():
            value = tuple2np(parameter)[None, :].astype(self.dtype)
            for index, points in enumerate(parameter_bcs):
                bc_points[index].append(
                    np.hstack((points, np.tile(value, (len(points), 1))))
                )
                bc_weights[index].append(
                    np.ones((len(points), 1), dtype=self.dtype)
                    * self.x_param_loss_weight_dict.get(parameter, 1.0)
                )
                num_bcs[index] += len(points)
        self.x_bcs_loss_weight = np.vstack(
            [np.vstack(weights) for weights in bc_weights]
        )
        return np.vstack([np.vstack(points) for points in bc_points]), num_bcs

    @run_if_all_none("train_x", "train_y", "train_aux_vars")
    def train_next_batch(self, batch_size=None):
        self.train_x_all = self.train_points()
        self.bc_points()
        if self.parameter_sampler is not None:
            # 无状态方法一次性构造完整参数集。
            self.x_params = self.parameter_sampler.select(
                self.paramdomain, self.num_params, self.x_params_fixed
            ).astype(self.dtype)
            self.x_param_coords_dict = {}
            self.x_param_bcs_dict = {}
            parameters_to_add = self.x_params
        elif self.x_params is None:
            # AG/AC/ACR/ACR2 均从参数域角点启动。
            self.x_params = self.paramdomain.get_corner_points().astype(self.dtype)
            self.x_param_coords_dict = {}
            self.x_param_bcs_dict = {}
            parameters_to_add = self.x_params
        elif self.param_select_strategy in {"active_greedy", "active_cl"}:
            # 无 replay 的动态方法只在未达到 num_params 时追加搜索点。
            parameters_to_add = []
            if len(self.x_params) < self.num_params and self.active_search_result:
                new_parameter = self.active_search_result[0][0]
                if new_parameter is not None:
                    value = tuple2np(new_parameter)[None, :].astype(self.dtype)
                    self.x_params = np.vstack((self.x_params, value))
                    parameters_to_add = value
        else:
            parameters_to_add = self._update_replay_parameters()

        for parameter in parameters_to_add:
            key = np2tuple(parameter)
            self.x_param_coords_dict[key] = self.x_corrds
            if hasattr(self, "x_bc"):
                self.x_param_bcs_dict[key] = self.x_bc
            self.x_param_loss_weight_dict[key] = 1.0

        if self.param_select_strategy.startswith("active_cl") and self.x_param_loss_dict:
            # AC 系列在每次搜索/重采样后根据最新 loss 更新逐参数训练权重。
            self.set_x_param_loss_weight()

        train_x = self._sum_param_coords()
        if self.pde is not None and self.bcs:
            train_x_bcs, self.num_bcs = self._sum_param_bcs()
            train_x = np.vstack((train_x_bcs, train_x))
        # 权重数组的拼接顺序必须与 train_x 完全相同：BC/IC 在前，PDE 点在后。
        self.x_all_loss_weight = (
            np.vstack((self.x_bcs_loss_weight, self.x_coords_loss_weight))
            if self.x_bcs_loss_weight is not None
            else self.x_coords_loss_weight
        )
        self.train_x = train_x
        self.train_y = self.soln(train_x) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.train_aux_vars = self.auxiliary_var_fn(train_x).astype(self.dtype)
        return self.train_x, self.train_y, self.train_aux_vars

    def _update_replay_parameters(self):
        if not self.active_search_result:
            return []
        if len(self.x_params) < self.num_params:
            # 稠密容量未满：直接加入新参数，不触发稀疏/恢复稠密的替换逻辑。
            new_parameter = self.active_search_result[0][0]
            if new_parameter is None:
                return []
            value = tuple2np(new_parameter)[None, :].astype(self.dtype)
            self.x_params = np.vstack((self.x_params, value))
            if len(self.x_params) == self.num_params - 1:
                # 保留投稿实现的阶段开关：接近稠密容量时才允许 data_flag 策略
                # 对搜索比较分数应用 active_search_func。
                self.loss_transform = True
            return value
        if len(self.x_params) >= self.max_replay_num_params:
            return []

        result = SimpleNamespace(
            new=SimpleNamespace(
                parameter=self.active_search_result[0][0],
                loss=self.active_search_result[0][1],
            ),
            replayed=SimpleNamespace(
                parameter=self.active_search_result[1][0],
                loss=self.active_search_result[1][1],
            ),
            replaceable=SimpleNamespace(
                parameter=self.active_search_result[2][0],
                loss=self.active_search_result[2][1],
            ),
        )
        decision = self.replay_buffer.decide(result)
        if not decision.changed:
            return []

        if decision.add_parameter is not None:
            # 新点先以稠密采样加入；释放容量的旧点会在下方切换到稀疏坐标。
            value = tuple2np(decision.add_parameter)[None, :].astype(self.dtype)
            self.x_params = np.vstack((self.x_params, value))
            self.x_param_coords_dict[decision.add_parameter] = self.x_corrds
            if hasattr(self, "x_bc"):
                self.x_param_bcs_dict[decision.add_parameter] = self.x_bc
            self.x_param_loss_weight_dict[decision.add_parameter] = 1.0

        if decision.make_sparse is not None:
            # 已训练较好的可替换点只保留稀疏 PDE/BC 样本，进入回放集合。
            self.x_param_coords_dict[decision.make_sparse] = self.x_corrds_sparse
            if hasattr(self, "x_bc"):
                self.x_param_bcs_dict[decision.make_sparse] = self.x_bc_sparse
        if decision.make_dense is not None:
            # 回放点 loss 重新升高时恢复稠密采样，防止持续遗忘。
            self.x_param_coords_dict[decision.make_dense] = self.x_corrds
            if hasattr(self, "x_bc"):
                self.x_param_bcs_dict[decision.make_dense] = self.x_bc
        self.replay_buffer.apply(decision)
        self.x_param_replay = self.replay_buffer.sparse_parameters
        return []

    @run_if_all_none("test_x", "test_y", "test_aux_vars")
    def test(self):
        if self.num_test is None:
            self.test_x = self.train_x
        else:
            self.test_x = self.combine_corrds_with_params(
                self.test_points(), self.x_params
            )
        self.test_y = self.soln(self.test_x).astype(self.dtype) if self.soln else None
        if self.auxiliary_var_fn is not None:
            self.test_aux_vars = self.auxiliary_var_fn(self.test_x).astype(self.dtype)
        return self.test_x, self.test_y, self.test_aux_vars

    def test_points(self):
        points = self.geom.uniform_points(self.num_test, boundary=False).astype(self.dtype)
        return np.vstack((np.vstack(self.train_x_bc), points))

    def get_param_sample_num_dict(self):
        return {
            parameter: len(coords)
            for parameter, coords in self.x_param_coords_dict.items()
        }

    def set_x_param_loss_weight(self):
        self.x_param_loss_weight_dict = self.loss_weighter.compute(
            self.x_params, self.x_param_loss_dict
        )

    def refresh_parameter_loss_weights(self):
        """刷新逐样本权重，不改变参数集合、采样点或回放状态。"""
        self.set_x_param_loss_weight()
        self._sum_param_coords()
        if self.pde is not None and self.bcs:
            _, self.num_bcs = self._sum_param_bcs()
        self.x_all_loss_weight = (
            np.vstack((self.x_bcs_loss_weight, self.x_coords_loss_weight))
            if self.x_bcs_loss_weight is not None
            else self.x_coords_loss_weight
        )

    def resample_train_points(self, pde_points=True, bc_points=True):
        if pde_points:
            self.train_x_all = None
        if bc_points:
            self.train_x_bc = None
        self.train_x = self.train_y = self.train_aux_vars = None
        self.train_next_batch()
        self.test_x = self.test_y = self.test_aux_vars = None
        self.test()


class ParamTimePDE(ParamPDE):
    """Time-dependent minimal parameterized PDE dataset."""

    def __init__(
        self,
        geometryxtime,
        paramdomain,
        param_pde,
        ic_bcs,
        num_domain=0,
        num_boundary=0,
        num_initial=0,
        num_test=None,
        num_params=0,
        train_distribution="Hammersley",
        anchors=None,
        exclusions=None,
        solution=None,
        auxiliary_var_function=None,
        x_params_fixed=None,
        param_select_strategy="uniform",
        max_replay_num_params=None,
    ):
        self.num_initial = num_initial
        super().__init__(
            geometryxtime,
            paramdomain,
            param_pde,
            ic_bcs,
            num_domain,
            num_boundary,
            num_test=num_test,
            num_params=num_params,
            train_distribution=train_distribution,
            anchors=anchors,
            exclusions=exclusions,
            solution=solution,
            auxiliary_var_function=auxiliary_var_function,
            x_params_fixed=x_params_fixed,
            param_select_strategy=param_select_strategy,
            max_replay_num_params=max_replay_num_params,
        )

    @run_if_all_none("train_x_all")
    def train_points(self):
        points = super().train_points()
        if self.num_initial > 0:
            # 初值点与空间内部/边界点共同属于 physics-informed training loss，
            # 参数权重展开时采用相同的逐参数系数。
            if self.train_distribution == "uniform":
                initial = self.geom.uniform_initial_points(self.num_initial)
            else:
                initial = self.geom.random_initial_points(
                    self.num_initial, random=self.train_distribution
                )
            if self.exclusions is not None:
                initial = np.asarray(
                    [
                        point
                        for point in initial
                        if not any(
                            np.allclose(point, item) for item in self.exclusions
                        )
                    ]
                )
            points = np.vstack((initial, points))
        self.train_x_all = points
        return points
