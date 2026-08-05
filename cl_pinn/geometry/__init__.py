"""Upstream DeepXDE geometry API plus CL-PINN parameter spaces."""

from deepxde.geometry import *  # noqa: F401,F403
from deepxde.geometry import __all__ as _deepxde_geometry_all

from .parameter_space import (
    Parameter1D,
    Parameter2D,
    Parameter3D,
    ParameterND,
    ParameterSpace,
    align_grid,
)

__all__ = [
    *_deepxde_geometry_all,
    "ParameterSpace",
    "Parameter1D",
    "Parameter2D",
    "Parameter3D",
    "ParameterND",
    "align_grid",
]
