import numpy as np
from deepxde import config


def np2tuple(values, precision="%.4e"):
    return tuple(precision % value for value in np.asarray(values).tolist())


def tuple2np(values, decimals=6):
    return np.around(np.asarray(values, dtype=config.real(np)), decimals)
