"""Upstream DeepXDE metrics plus paper-specific metrics."""

from deepxde.metrics import *  # noqa: F401,F403
from deepxde.metrics import get as _upstream_get
import numpy as np


def max_absolute_error(y_true, y_pred):
    return np.amax(np.abs(y_true - y_pred))


def get(identifier):
    if identifier == "max absolute error":
        return max_absolute_error
    return _upstream_get(identifier)

