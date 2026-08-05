"""CL-PINN extensions beside an unmodified vendored DeepXDE source tree."""

import os

_CACHE_DIR = "/tmp/cl_pinn_cache"
os.makedirs(_CACHE_DIR, exist_ok=True)
_MPLCONFIGDIR = os.path.join(_CACHE_DIR, "matplotlib")
_XDG_CACHE_HOME = os.path.join(_CACHE_DIR, "xdg")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.makedirs(_XDG_CACHE_HOME, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)
os.environ.setdefault("XDG_CACHE_HOME", _XDG_CACHE_HOME)

from deepxde import Model, backend, callbacks, grad, icbc
from deepxde import config as deepxde_config
deepxde_config.set_default_float("float32")
from . import config
from deepxde import (
    DirichletBC,
    IC,
    NeumannBC,
    OperatorBC,
    PeriodicBC,
    PointSetBC,
    PointSetOperatorBC,
    RobinBC,
)
from . import metrics, plot_results, utils
from .utils import saveplot

import importlib
import sys

# Public CL-PINN modules. DeepXDE supplies the upstream framework primitives;
# all project-specific geometry, data, networks, and training code lives here.
geometry = importlib.import_module(".geometry", __name__)
nn = importlib.import_module(".nn", __name__)
data = importlib.import_module(".data", __name__)
training = importlib.import_module(".training", __name__)
ParamModel = training.ParamModel
FinetuneModel = training.FinetuneModel
finetune_pde = training.finetune_pde
from . import configuration

__all__ = [
    "Model",
    "ParamModel",
    "FinetuneModel",
    "finetune_pde",
    "backend",
    "callbacks",
    "config",
    "configuration",
    "data",
    "geometry",
    "grad",
    "icbc",
    "metrics",
    "nn",
    "plot_results",
    "saveplot",
    "utils",
]

_SUBMODULES = {
    "backend": backend,
    "callbacks": callbacks,
    "config": config,
    "data": data,
    "geometry": geometry,
    "grad": grad,
    "icbc": icbc,
    "nn": nn,
    "plot_results": plot_results,
    "utils": utils,
}

for _name, _module in _SUBMODULES.items():
    sys.modules[f"{__name__}.{_name}"] = _module

del _name, _module, _SUBMODULES, _CACHE_DIR, _MPLCONFIGDIR, _XDG_CACHE_HOME, importlib, os, sys
