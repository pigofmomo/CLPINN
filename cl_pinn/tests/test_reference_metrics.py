import csv
import json
from types import SimpleNamespace

import numpy as np

from cl_pinn.training.reference_metrics import (
    FixedReferenceMetricCallback,
    ReferenceBlock,
    ReferencePanel,
    evenly_spaced_indices,
    select_parameter_panel,
)


class _PredictingModel:
    def __init__(self):
        self.train_state = SimpleNamespace(step=0)
        self.opt_name = "adam"

    @staticmethod
    def predict(inputs):
        inputs = np.asarray(inputs)
        return np.column_stack(
            (inputs[:, 0] + inputs[:, 1], inputs[:, 0] - inputs[:, 1])
        )


def _panel():
    inputs = np.asarray([[1.0, 2.0, 0.1], [3.0, 4.0, 0.1]], dtype=np.float32)
    targets = np.column_stack(
        (inputs[:, 0] + inputs[:, 1], inputs[:, 0] - inputs[:, 1])
    )
    return ReferencePanel(
        ("parameter",),
        ("u", "v"),
        (ReferenceBlock((0.1,), inputs, targets),),
        "analytic",
        "unit-test expression",
    )


def test_fixed_reference_callback_records_truth_metrics_separately(tmp_path):
    callback = FixedReferenceMetricCallback(
        _panel(), tmp_path, every_steps=10, batch_size=1
    )
    model = _PredictingModel()
    callback.set_model(model)
    callback.on_train_begin()
    model.train_state.step = 9
    callback.on_epoch_end()
    model.train_state.step = 10
    callback.on_epoch_end()
    model.train_state.step = 13
    callback.on_train_end()

    with (tmp_path / "reference_metric_history.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["training_step"]) for row in rows] == [0, 10, 13]
    assert all(float(row["macro_mse"]) == 0 for row in rows)
    assert all(float(row["macro_l2_relative"]) == 0 for row in rows)

    with (tmp_path / "reference_metric_by_parameter_history.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        detail = list(csv.DictReader(handle))
    assert len(detail) == 6
    assert {row["output"] for row in detail} == {"u", "v"}

    config = json.loads(
        (tmp_path / "reference_metric_config.json").read_text(encoding="utf-8")
    )
    assert config["affects_training"] is False
    assert config["purpose"] == "truth_metric_monitoring_only"


def test_parameter_and_spatial_panel_selection_is_deterministic():
    grid = np.asarray(
        np.meshgrid(np.linspace(0, 1, 4), np.linspace(2, 3, 4))
    ).T.reshape(-1, 2)
    first = select_parameter_panel(grid, 6)
    second = select_parameter_panel(grid[::-1], 6)
    np.testing.assert_allclose(first, second)
    assert len(np.unique(first, axis=0)) == 6
    np.testing.assert_array_equal(
        evenly_spaced_indices(10, 4), np.asarray([0, 3, 6, 9])
    )
