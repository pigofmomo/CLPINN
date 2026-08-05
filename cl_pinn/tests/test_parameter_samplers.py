import numpy as np
import pytest

from cl_pinn.data.samplers import (
    FixedRandomSampler,
    FixedSampler,
    UniformSampler,
    get_parameter_sampler,
)
from cl_pinn.geometry import Parameter1D


def parameter_domain():
    domain = Parameter1D(0.01, 1.0)
    domain.set_grid_points(np.linspace(0.01, 1.0, 100)[:, None])
    return domain


def test_uniform_sampler_delegates_to_grid_uniform_selection():
    domain = parameter_domain()
    expected = domain.uniform_grid_points(4)
    np.testing.assert_array_equal(UniformSampler().select(domain, 4), expected)


def test_fixed_sampler_preserves_input_order():
    fixed = np.asarray([[1.0], [0.01], [0.5]])
    selected = FixedSampler().select(parameter_domain(), 3, fixed)
    np.testing.assert_array_equal(selected, fixed)


def test_fixed_random_matches_submitted_sampling_sequence():
    domain = parameter_domain()
    fixed = np.asarray([[0.01], [1.0]])
    np.random.seed(20260713)
    selected = FixedRandomSampler().select(domain, 4, fixed)
    np.testing.assert_allclose(
        selected, [[0.01], [1.0], [0.15], [0.07]], rtol=0, atol=1e-7
    )


def test_sampler_factory_and_validation():
    assert isinstance(get_parameter_sampler("uniform"), UniformSampler)
    assert isinstance(get_parameter_sampler("fixed"), FixedSampler)
    assert isinstance(get_parameter_sampler("fixed_random"), FixedRandomSampler)
    with pytest.raises(ValueError, match="Unknown"):
        get_parameter_sampler("active")
    with pytest.raises(ValueError, match="must exceed"):
        FixedRandomSampler().select(parameter_domain(), 2, np.ones((2, 1)))
