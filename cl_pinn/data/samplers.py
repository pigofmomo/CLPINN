"""Stateless parameter-selection strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ParameterSampler(ABC):
    """Select parameter points from a discrete parameter domain."""

    name: str

    @abstractmethod
    def select(self, parameter_domain, num_params, fixed_params=None):
        """Return a two-dimensional array of selected parameter points."""


class UniformSampler(ParameterSampler):
    name = "uniform"

    def select(self, parameter_domain, num_params, fixed_params=None):
        if num_params <= 0:
            raise ValueError("num_params must be positive.")
        # “uniform” 指在参数域上尽量均匀覆盖，最终点仍落在离散参数网格。
        return parameter_domain.uniform_grid_points(num_params)


class FixedSampler(ParameterSampler):
    name = "fixed"

    def select(self, parameter_domain, num_params, fixed_params=None):
        if fixed_params is None:
            raise ValueError("fixed_params is required for the fixed strategy.")
        points = np.asarray(fixed_params)
        if points.ndim != 2:
            raise ValueError("fixed_params must be a two-dimensional array.")
        # FIX 完全采用作者给定先验点集，不根据 num_params 再补点或裁剪。
        return points


class FixedRandomSampler(ParameterSampler):
    name = "fixed_random"

    def select(self, parameter_domain, num_params, fixed_params=None):
        if fixed_params is None:
            raise ValueError("fixed_params is required for fixed_random.")
        fixed = np.asarray(fixed_params)
        if fixed.ndim != 2:
            raise ValueError("fixed_params must be a two-dimensional array.")
        random_count = num_params - len(fixed)
        if random_count <= 0:
            raise ValueError(
                "num_params must exceed the number of fixed parameters for "
                "fixed_random."
            )
        # 投稿实现从完整网格采样，并未排除 fixed 中已有的点；为保持数值复现继续保留。
        random_points = parameter_domain.random_grid_points(random_count)
        return np.vstack((fixed, random_points))


_SAMPLERS = {
    sampler.name: sampler
    for sampler in (UniformSampler(), FixedSampler(), FixedRandomSampler())
}


def get_parameter_sampler(name: str) -> ParameterSampler:
    try:
        return _SAMPLERS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown stateless parameter sampler: {name!r}.") from exc


STATELESS_STRATEGIES = frozenset(_SAMPLERS)
