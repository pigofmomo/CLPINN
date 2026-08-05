import csv
import json

import numpy as np

from cl_pinn.experiments.parameter_metrics import export_parameter_metrics
from cl_pinn.experiments.report_results import _parameter_events


def test_parameter_metrics_separates_training_and_unseen_parameters(tmp_path):
    (tmp_path / "recording_config.json").write_text(
        json.dumps({"model": {"initial_parameters": [[0.1], [0.3]]}}),
        encoding="utf-8",
    )
    np.savetxt(
        tmp_path / "test_errors.txt",
        [[0.1, 1.0, 2.0], [0.2, 3.0, 4.0], [0.3, 5.0, 6.0], [np.nan, 3.0, 4.0]],
        header="param mse l2 relative error",
    )

    output = export_parameter_metrics(tmp_path)
    with output.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["角色"] for row in rows] == ["训练参数", "测试参数", "训练参数"]
    summary = json.loads((tmp_path / "逐参数误差汇总.json").read_text())
    assert summary["selected_parameter_count"] == 2
    assert summary["groups"]["测试参数"]["count"] == 1


def test_parameter_events_skip_search_steps_without_parameter_change():
    def item(step, parameters):
        return {
            "step": step,
            "parameters": [[value] for value in parameters],
            "sample_counts": [
                {"parameter": [value], "count": 100} for value in parameters
            ],
            "search": {
                "selection": {
                    "new": {"parameter": [parameters[-1]], "score": 1.0},
                    "replayed": {"parameter": None, "score": 0.0},
                    "replaceable": {"parameter": None, "score": 0.0},
                }
            },
        }

    events, corners = _parameter_events(
        [item(100, [0.0, 1.0, 0.5]), item(200, [0.0, 1.0, 0.5])]
    )

    assert corners.tolist() == [[0.0], [1.0]]
    assert [event["step"] for event in events] == [0, 100]

