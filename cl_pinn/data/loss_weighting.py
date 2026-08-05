"""Dynamic per-parameter loss weighting."""

from __future__ import annotations

import numpy as np

from .utils import np2tuple


class DynamicLossWeighter:
    """按参数点计算训练权重，并把平均权重归一为 1。"""

    def __init__(self, exp_coeff=0.0, exp_coeff_dynamic=0.0, base_weight=None):
        self.exp_coeff = exp_coeff
        self.exp_coeff_dynamic = exp_coeff_dynamic
        self.base_weight = base_weight

    def compute(self, parameters, loss_history):
        parameters = np.asarray(parameters)
        # 每个参数只取最新一次观测；历史序列保留用于计算相邻两次的下降速率。
        current = np.asarray(
            [loss_history[np2tuple(point)][-1] for point in parameters],
            dtype=np.float32,
        )
        total = current.sum()
        # 当前 loss 占比刻画“绝对难度”。全零时不用除法，保持该项不贡献权重。
        normalized = current / total if total > 0 else np.zeros_like(current)
        # base_weight 是方程给出的参数尺度先验，不是由当前训练 loss 学出来的量。
        weights = (
            np.asarray(self.base_weight(parameters), dtype=np.float32).reshape(-1)
            if self.base_weight is not None
            else np.ones(len(parameters), dtype=np.float32)
        )
        has_previous = all(
            len(loss_history[np2tuple(point)]) > 1 for point in parameters
        )
        if has_previous:
            previous = np.asarray(
                [loss_history[np2tuple(point)][-2] for point in parameters],
                dtype=np.float32,
            )
            denominator = previous + current
            # (previous-current)/(previous+current) 与绝对尺度无关：
            # 下降慢或反弹的参数可以通过 exp_coeff_dynamic 获得更高关注。
            rate = np.divide(
                previous - current,
                denominator,
                out=np.zeros_like(current),
                where=denominator != 0,
            )
            weights *= np.exp(self.exp_coeff_dynamic * rate)
        weights *= np.exp(self.exp_coeff * normalized)
        weight_sum = weights.sum()
        if weight_sum <= 0 or not np.isfinite(weight_sum):
            raise ValueError("Dynamic loss weights must have a finite positive sum.")
        # 保持平均权重为 1，避免参数数量变化时整体 loss 尺度跟着漂移。
        weights = weights / weight_sum * len(weights)
        return {
            np2tuple(point): float(weight)
            for point, weight in zip(parameters, weights)
        }
