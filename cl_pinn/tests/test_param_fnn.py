import pytest
import torch

from cl_pinn.nn import ParamFNN


ARCHITECTURE = [[[2, 5, 4], [1, 3, 4]], 6, 2]


def test_regularized_parameter_groups_are_complete_and_disjoint():
    network = ParamFNN(ARCHITECTURE, "sin", "Glorot normal")
    regularized, unregularized = network.get_regularized_parameters()
    regularized_ids = {id(parameter) for parameter in regularized}
    unregularized_ids = {id(parameter) for parameter in unregularized}
    all_ids = {id(parameter) for parameter in network.parameters()}

    assert regularized_ids
    assert regularized_ids.isdisjoint(unregularized_ids)
    assert regularized_ids | unregularized_ids == all_ids
    assert regularized_ids == {id(p) for p in network.linears_params.parameters()}


def test_explicit_float32_is_supported():
    network = ParamFNN(
        [[[2, 3], [1, 3]], 1],
        "tanh",
        "Glorot uniform",
        dtype=torch.float32,
    )
    output = network(torch.ones(2, 3, dtype=torch.float32))
    assert output.dtype == torch.float32


def test_float32_is_the_default():
    network = ParamFNN([[[2, 3], [1, 3]], 1], "tanh", "Glorot uniform")
    assert next(network.parameters()).dtype == torch.float32


@pytest.mark.parametrize(
    "architecture",
    [[], [[[2], [1, 3]], 1], [[[2, 3]], 1], [[[2, 0], [1, 3]], 1]],
)
def test_invalid_architectures_fail_early(architecture):
    with pytest.raises(ValueError):
        ParamFNN(architecture, "sin", "Glorot normal")


def test_wrong_input_dimension_has_clear_error():
    network = ParamFNN(ARCHITECTURE, "sin", "Glorot normal")
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        network(torch.ones(4, 4, dtype=torch.float32))
