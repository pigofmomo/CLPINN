"""Minimal model-aware Meta-PINN reproduction."""

from .burgers import BurgersProblem
from .model import MLP, flatten_parameters, load_flat_parameters
from .surrogate import WeightRBF, WeightSpline

__all__ = [
    "BurgersProblem",
    "MLP",
    "WeightSpline",
    "WeightRBF",
    "flatten_parameters",
    "load_flat_parameters",
]
