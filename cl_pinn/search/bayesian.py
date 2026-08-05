"""Stable discrete Gaussian-process UCB search."""

from __future__ import annotations

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from cl_pinn.data.utils import np2tuple

from .base import SearchCandidate, SearchResult


class BayesianGridSearch:
    """Fit a GP to evaluated parameters and rank the discrete candidate grid."""

    def __init__(
        self, kappa=2.576, length_scale=1.0, transform=None, random_state=0
    ):
        self.kappa = kappa
        self.length_scale = length_scale
        self.transform = transform or (lambda values: values)
        self.random_state = random_state
        self.last_trace = None

    def search(
        self,
        grid_points,
        corner_points,
        trained_parameters,
        replayed_parameters,
        loss_history,
        evaluate_loss,
        *,
        loss_transform=None,
    ):
        grid = np.asarray(grid_points, dtype=np.float32)
        trained = set(trained_parameters)
        replayed = set(replayed_parameters)
        corners = {tuple(point) for point in np.asarray(corner_points).tolist()}
        updated = {}
        x_observed, y_observed = [], []
        best_replayed = SearchCandidate(None, 0.0)
        replaceable = SearchCandidate(None, 1e10)

        # 离散 BO 只把已经训练过的参数作为 GP 观测；未训练网格只参与候选排序。
        for point in grid:
            key = np2tuple(point)
            if key not in trained:
                continue
            raw = float(evaluate_loss(key))
            updated[key] = [*loss_history.get(key, []), raw]
            compared = (
                float(loss_transform(raw, point))
                if loss_transform is not None
                else raw
            )
            # loss_transform 只改变搜索比较尺度，历史中仍保存 raw loss。
            x_observed.append(point)
            y_observed.append(compared)
            if key in replayed and compared > best_replayed.loss:
                best_replayed = SearchCandidate(key, compared)
            if key not in replayed and tuple(point.tolist()) not in corners and compared < replaceable.loss:
                replaceable = SearchCandidate(key, compared)

        untrained_indices = [i for i, point in enumerate(grid) if np2tuple(point) not in trained]
        candidate_trace = []
        if not untrained_indices:
            best_new = SearchCandidate(None, 0.0)
        else:
            # 参数变换可用于对数尺度等情况；GP 拟合和候选预测必须处于同一空间。
            x_train = np.asarray(
                self.transform(np.asarray(x_observed)), dtype=np.float32
            )
            x_candidates = np.asarray(
                self.transform(grid[untrained_indices]), dtype=np.float32
            )
            gp = GaussianProcessRegressor(
                kernel=Matern(length_scale=self.length_scale, nu=2.5),
                alpha=1e-10,
                normalize_y=True,
                random_state=self.random_state,
                optimizer=None,
            )
            # 固定 kernel 超参数并关闭内部优化，使不同 seed/环境的搜索更可复现。
            gp.fit(x_train, np.asarray(y_observed))
            mean, std = gp.predict(x_candidates, return_std=True)
            mean = np.asarray(mean, dtype=np.float32)
            std = np.asarray(std, dtype=np.float32)
            # UCB = 预测均值 + kappa × 不确定度，在高 loss 区域和未知区域间折中。
            acquisition = mean + self.kappa * std
            candidate_trace = [
                {
                    "parameter": grid[index].tolist(),
                    "mean": float(mean[local]),
                    "std": float(std[local]),
                    "acquisition": float(acquisition[local]),
                }
                for local, index in enumerate(untrained_indices)
            ]
            local_index = int(np.argmax(acquisition))
            grid_index = untrained_indices[local_index]
            key = np2tuple(grid[grid_index])
            predicted = float((mean + self.kappa * std)[local_index])
            best_new = SearchCandidate(key, predicted)
            # 选择后再真实查询一次，供下一轮 GP 和训练权重使用。
            updated[key] = [float(evaluate_loss(key))]

        result = SearchResult(best_new, best_replayed, replaceable)
        # 保存完整 GP 设定、观测与候选分数，便于复现“为什么选中这个点”。
        self.last_trace = {
            "mode": "discrete",
            "settings": {
                "kappa": float(self.kappa),
                "length_scale": np.asarray(self.length_scale).tolist(),
                "gp_kernel": "Matern(nu=2.5)",
                "gp_alpha": 1e-10,
                "normalize_y": True,
                "optimizer": None,
                "random_state": self.random_state,
                "input_dtype": str(grid.dtype),
                "prediction_dtype": str(mean.dtype) if untrained_indices else None,
            },
            "counts": {
                "grid": int(len(grid)),
                "trained": int(len(trained)),
                "replayed": int(len(replayed)),
                "candidates": int(len(untrained_indices)),
            },
            "observations": [
                {
                    "parameter": np.asarray(point).tolist(),
                    "raw_loss": float(raw),
                    "search_score": float(score),
                }
                for point, raw, score in zip(
                    x_observed,
                    [updated[np2tuple(point)][-1] for point in x_observed],
                    y_observed,
                )
            ],
            "candidates": candidate_trace,
            "selection": {
                "new": {"parameter": best_new.parameter, "score": best_new.loss},
                "replayed": {
                    "parameter": best_replayed.parameter,
                    "score": best_replayed.loss,
                },
                "replaceable": {
                    "parameter": replaceable.parameter,
                    "score": replaceable.loss,
                },
            },
        }
        return updated, result
