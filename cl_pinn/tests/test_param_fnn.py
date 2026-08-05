import numpy as np
import pytest
import torch

from cl_pinn.nn import FNN, ParamFNN
from archive.deepxde_old.nn import FNN as LegacyFNN
from archive.deepxde_old.nn import ParamFNN as LegacyParamFNN


ARCHITECTURE = [[[2, 5, 4], [1, 3, 4]], 6, 2]


def make_pair():
    torch.manual_seed(41)
    legacy = LegacyParamFNN(ARCHITECTURE, "sin", "Glorot normal").float()
    torch.manual_seed(99)
    migrated = ParamFNN(
        ARCHITECTURE, "sin", "Glorot normal", dtype=torch.float32
    )
    migrated.load_state_dict(legacy.state_dict())
    return legacy, migrated


def test_state_layout_and_forward_match_legacy():
    legacy, migrated = make_pair()
    assert list(migrated.state_dict()) == list(legacy.state_dict())
    assert next(migrated.parameters()).dtype == torch.float32

    inputs = torch.tensor(
        [[-1.0, 0.0, 0.01], [0.25, 0.75, 0.4], [1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(migrated(inputs), legacy(inputs), rtol=0, atol=0)


def test_input_output_transforms_match_legacy():
    legacy, migrated = make_pair()
    feature_transform = lambda x: x * 0.5
    output_transform = lambda x, y: y + x[:, :1]
    legacy.apply_feature_transform(feature_transform)
    migrated.apply_feature_transform(feature_transform)
    legacy.apply_output_transform(output_transform)
    migrated.apply_output_transform(output_transform)

    inputs = torch.randn(7, 3, dtype=torch.float32)
    torch.testing.assert_close(migrated(inputs), legacy(inputs), rtol=0, atol=0)


def test_input_and_parameter_gradients_match_legacy():
    legacy, migrated = make_pair()
    old_inputs = torch.randn(6, 3, dtype=torch.float32, requires_grad=True)
    new_inputs = old_inputs.detach().clone().requires_grad_(True)

    legacy(old_inputs).square().sum().backward()
    migrated(new_inputs).square().sum().backward()
    torch.testing.assert_close(new_inputs.grad, old_inputs.grad, rtol=0, atol=0)
    for old_parameter, new_parameter in zip(legacy.parameters(), migrated.parameters()):
        torch.testing.assert_close(
            new_parameter.grad, old_parameter.grad, rtol=0, atol=0
        )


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


def test_standard_fnn_matches_legacy_network():
    torch.manual_seed(77)
    legacy = LegacyFNN([3, 5, 1], "sin", "Glorot normal").float()
    torch.manual_seed(12)
    migrated = FNN(
        [3, 5, 1], "sin", "Glorot normal", dtype=torch.float32
    )
    migrated.load_state_dict(legacy.state_dict())
    inputs = torch.randn(8, 3, dtype=torch.float32, requires_grad=True)
    migrated_inputs = inputs.detach().clone().requires_grad_(True)
    legacy(inputs).sum().backward()
    migrated(migrated_inputs).sum().backward()
    torch.testing.assert_close(migrated(migrated_inputs), legacy(inputs), rtol=0, atol=0)
    torch.testing.assert_close(migrated_inputs.grad, inputs.grad, rtol=0, atol=0)
