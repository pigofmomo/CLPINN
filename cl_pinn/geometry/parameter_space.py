"""Discrete parameter spaces used by parameterized PINN experiments.

The parameter space is geometrically a box, but parameter selection is limited
to a user-provided grid.  This module depends on the vendored upstream
``deepxde`` package and does not import the historical ``deepxde_old`` fork.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from deepxde import config
from deepxde.geometry import Cuboid, Hypercube, Interval, Rectangle


def align_grid(grid_points: np.ndarray, select_points: np.ndarray) -> np.ndarray:
    """Align every selected point to its nearest point on a discrete grid."""
    grid = np.asarray(grid_points, dtype=config.real(np))
    selected = np.asarray(select_points, dtype=config.real(np))
    if grid.ndim != 2 or selected.ndim != 2:
        raise ValueError("grid_points and select_points must both be 2D arrays.")
    if grid.shape[1] != selected.shape[1]:
        raise ValueError("Grid and selected points must have the same dimension.")
    if grid.shape[0] == 0:
        raise ValueError("Cannot align points to an empty grid.")

    aligned = selected.copy()
    for index, point in enumerate(selected):
        # BO 可以在连续空间提出建议，但实际训练点必须落到预定义离散网格。
        nearest = np.argmin(np.linalg.norm(grid - point, axis=1))
        aligned[index] = grid[nearest]
    return aligned


def _box_corners(xmin: np.ndarray, xmax: np.ndarray) -> np.ndarray:
    """Return corners in the ordering used by the submitted implementation."""
    axes = [
        np.asarray([xmin[i], xmax[i]], dtype=config.real(np))
        for i in range(len(xmin))
    ]
    return np.asarray(np.meshgrid(*axes), dtype=config.real(np)).T.reshape(
        -1, len(axes)
    )


class _GridParameterMixin:
    """Shared grid-selection behavior for DeepXDE box geometries."""

    grid_points: np.ndarray | None = None
    grid_points_list: list[np.ndarray]

    def _set_grid_axes(self, *grid_axes: Iterable[float]) -> None:
        if len(grid_axes) != self.dim:
            raise ValueError(
                f"Expected {self.dim} parameter grid axes, got {len(grid_axes)}."
            )
        # 保留调用方给出的轴形状；旧实验会把这些数组再次传给 align_grid。
        self.grid_points_list = [
            np.asarray(axis, dtype=config.real(np)).copy() for axis in grid_axes
        ]
        if any(axis.size == 0 for axis in self.grid_points_list):
            raise ValueError("A parameter grid axis cannot be empty.")
        # meshgrid 的展开顺序会影响固定参数集合与历史结果的对应关系，不能随意调整。
        self.grid_points = np.asarray(
            np.meshgrid(*self.grid_points_list), dtype=config.real(np)
        ).T.reshape(-1, self.dim)

    def _require_grid(self) -> np.ndarray:
        if self.grid_points is None:
            raise RuntimeError("Call set_grid_points() before sampling the grid.")
        return self.grid_points

    def random_grid_points(self, num_points: int) -> np.ndarray:
        grid = self._require_grid()
        if num_points < 0:
            raise ValueError("num_points must be non-negative.")
        if grid.shape[0] < num_points:
            raise ValueError(
                "The number of requested points exceeds the parameter grid size."
            )
        # replace=False 保证一次采样内不出现重复参数点。
        indices = np.random.choice(grid.shape[0], num_points, replace=False)
        return grid[indices]

    def uniform_grid_points(self, num_points: int) -> np.ndarray:
        if num_points <= 0:
            raise ValueError("num_points must be positive.")
        self._require_grid()
        # 先在连续包围盒的每个轴上等距取点，再分别对齐到用户网格。
        points_per_axis = int(np.ceil(num_points ** (1 / self.dim)))
        aligned_axes = []
        for index in range(self.dim):
            candidates = np.linspace(
                self._selection_min[index],
                self._selection_max[index],
                num=points_per_axis,
            )[:, None]
            axis_grid = self.grid_points_list[index].reshape(-1, 1)
            aligned_axes.append(align_grid(axis_grid, candidates).reshape(-1))
        return np.asarray(
            np.meshgrid(*aligned_axes), dtype=config.real(np)
        ).T.reshape(-1, self.dim)


class ParameterSpace(_GridParameterMixin, Hypercube):
    """A dimension-independent box parameter space with a discrete grid."""

    def __init__(self, parameter_min, parameter_max):
        super().__init__(parameter_min, parameter_max)
        self._selection_min = np.asarray(parameter_min, dtype=np.float32)
        self._selection_max = np.asarray(parameter_max, dtype=np.float32)
        self.grid_points = None
        self.grid_points_list = []

    def set_grid_points(self, *grid_axes: Iterable[float]) -> None:
        self._set_grid_axes(*grid_axes)

    def get_corner_points(self) -> np.ndarray:
        grid = self._require_grid()
        corners = _box_corners(self._selection_min, self._selection_max)
        # 参数上下界不一定恰好出现在离散网格中，因此角点也统一执行最近邻对齐。
        return align_grid(grid, corners)


class Parameter1D(_GridParameterMixin, Interval):
    """Backward-compatible one-dimensional parameter interval."""

    def __init__(self, parameter_min, parameter_max):
        super().__init__(parameter_min, parameter_max)
        self.xmin = np.asarray([parameter_min], dtype=config.real(np))
        self.xmax = np.asarray([parameter_max], dtype=config.real(np))
        self._selection_min = np.asarray([parameter_min], dtype=np.float32)
        self._selection_max = np.asarray([parameter_max], dtype=np.float32)
        self.grid_points = None
        self.grid_points_list = []

    def set_grid_points(self, grid_points: Iterable[float]) -> None:
        grid = np.asarray(grid_points, dtype=config.real(np))
        if grid.size == 0:
            raise ValueError("A parameter grid axis cannot be empty.")
        # Existing experiments pass a column vector and rely on that shape.
        self.grid_points = grid.copy()
        self.grid_points_list = [grid.copy()]

    def get_corner_points(self) -> np.ndarray:
        return np.asarray([[self.l], [self.r]], dtype=config.real(np))

    def uniform_grid_points(self, num_points: int) -> np.ndarray:
        if num_points <= 0:
            raise ValueError("num_points must be positive.")
        grid = self._require_grid()
        candidates = np.linspace(self.l, self.r, num=num_points)[:, None]
        return align_grid(grid.reshape(-1, 1), candidates)


class Parameter2D(_GridParameterMixin, Rectangle):
    """Backward-compatible two-dimensional parameter rectangle."""

    def __init__(self, parameter_min, parameter_max):
        super().__init__(parameter_min, parameter_max)
        self._selection_min = np.asarray(parameter_min, dtype=np.float32)
        self._selection_max = np.asarray(parameter_max, dtype=np.float32)
        self.grid_points = None
        self.grid_points_list = []

    def set_grid_points(self, grid_points1, grid_points2) -> None:
        self._set_grid_axes(grid_points1, grid_points2)

    def get_corner_points(self) -> np.ndarray:
        xmin, xmax = self._selection_min, self._selection_max
        return np.asarray(
            [
                [xmin[0], xmin[1]],
                [xmax[0], xmin[1]],
                [xmin[0], xmax[1]],
                [xmax[0], xmax[1]],
            ],
            dtype=config.real(np),
        )


class Parameter3D(_GridParameterMixin, Cuboid):
    """Backward-compatible three-dimensional parameter cuboid."""

    def __init__(self, parameter_min, parameter_max):
        super().__init__(parameter_min, parameter_max)
        self._selection_min = np.asarray(parameter_min, dtype=np.float32)
        self._selection_max = np.asarray(parameter_max, dtype=np.float32)
        self.grid_points = None
        self.grid_points_list = []

    def set_grid_points(self, grid_points1, grid_points2, grid_points3) -> None:
        self._set_grid_axes(grid_points1, grid_points2, grid_points3)

    def get_corner_points(self) -> np.ndarray:
        xmin, xmax = self._selection_min, self._selection_max
        return np.asarray(
            [
                [xmin[0], xmin[1], xmin[2]],
                [xmax[0], xmin[1], xmin[2]],
                [xmin[0], xmax[1], xmin[2]],
                [xmax[0], xmax[1], xmin[2]],
                [xmin[0], xmin[1], xmax[2]],
                [xmax[0], xmin[1], xmax[2]],
                [xmin[0], xmax[1], xmax[2]],
                [xmax[0], xmax[1], xmax[2]],
            ],
            dtype=config.real(np),
        )


class ParameterND(ParameterSpace):
    """Backward-compatible name for the general parameter space."""
