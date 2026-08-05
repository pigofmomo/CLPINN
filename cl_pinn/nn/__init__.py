"""Upstream neural-network API with CL-PINN networks."""

# Re-export the upstream network API and override the project-specific FNNs.
from deepxde.nn import *  # noqa: F401,F403

from .fnn import FNN
from .param_fnn import ParamFNN

__all__ = ["FNN", "ParamFNN"]
