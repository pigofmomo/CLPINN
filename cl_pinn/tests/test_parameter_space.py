import numpy as np
import pytest

from cl_pinn.geometry import (
    Parameter1D,
    Parameter2D,
    Parameter3D,
    ParameterND,
    ParameterSpace,
    align_grid,
)
from archive.deepxde_old.geometry import (
    Parameter1D as LegacyParameter1D,
    Parameter2D as LegacyParameter2D,
    Parameter3D as LegacyParameter3D,
    ParameterND as LegacyParameterND,
)


CASES = [
    (
        Parameter1D,
        LegacyParameter1D,
        [0.01],
        [1.0],
        [np.linspace(0.01, 1.0, 11)[:, None]],
        5,
    ),
    (
        Parameter2D,
        LegacyParameter2D,
        [0.1, -1.0],
        [1.0, 1.0],
        [np.linspace(0.1, 1.0, 5)[:, None], np.linspace(-1.0, 1.0, 7)[:, None]],
        9,
    ),
    (
        Parameter3D,
        LegacyParameter3D,
        [0.0, 1.0, 2.0],
        [1.0, 3.0, 5.0],
        [
            np.linspace(0, 1, 3)[:, None],
            np.linspace(1, 3, 4)[:, None],
            np.linspace(2, 5, 5)[:, None],
        ],
        8,
    ),
    (
        ParameterND,
        LegacyParameterND,
        [1.0, 3.0, 5.0, 5.0],
        [2.0, 4.0, 10.0, 15.0],
        [
            np.linspace(1, 2, 3)[:, None],
            np.linspace(3, 4, 4)[:, None],
            np.linspace(5, 10, 5)[:, None],
            np.linspace(5, 15, 6)[:, None],
        ],
        16,
    ),
]


@pytest.mark.parametrize("new_type,old_type,lower,upper,axes,num_points", CASES)
def test_compatibility_with_submitted_parameter_spaces(
    new_type, old_type, lower, upper, axes, num_points
):
    new = new_type(lower[0], upper[0]) if len(lower) == 1 else new_type(lower, upper)
    old = old_type(lower[0], upper[0]) if len(lower) == 1 else old_type(lower, upper)
    new.set_grid_points(*axes)
    old.set_grid_points(*axes)

    np.testing.assert_allclose(new.grid_points, old.grid_points)
    np.testing.assert_allclose(new.get_corner_points(), old.get_corner_points())
    np.testing.assert_allclose(
        new.uniform_grid_points(num_points), old.uniform_grid_points(num_points)
    )

    np.random.seed(1234)
    new_random = new.random_grid_points(num_points)
    np.random.seed(1234)
    old_random = old.random_grid_points(num_points)
    np.testing.assert_allclose(new_random, old_random)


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
