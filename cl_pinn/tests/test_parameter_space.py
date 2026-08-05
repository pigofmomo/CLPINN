import numpy as np
import pytest

from cl_pinn.geometry import ParameterSpace, align_grid


def test_parameter_space_is_general_nd_implementation():
    space = ParameterSpace([0.0, 10.0], [1.0, 20.0])
    space.set_grid_points([0.0, 0.5, 1.0], [10.0, 15.0, 20.0])
    np.testing.assert_allclose(
        space.get_corner_points(),
        [[0.0, 10.0], [0.0, 20.0], [1.0, 10.0], [1.0, 20.0]],
    )


def test_grid_validation_has_clear_errors():
    space = ParameterSpace([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(RuntimeError, match="set_grid_points"):
        space.random_grid_points(1)
    with pytest.raises(ValueError, match="Expected 2"):
        space.set_grid_points([0.0, 1.0])
    with pytest.raises(ValueError, match="same dimension"):
        align_grid(np.zeros((2, 2)), np.zeros((2, 3)))
