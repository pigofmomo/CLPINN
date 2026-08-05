import numpy as np

from cl_pinn.search import GreedySearch


def test_greedy_search_matches_submitted_result_layout_and_history():
    grid = np.asarray([[0.0], [0.25], [0.5], [0.75], [1.0]])
    corners = np.asarray([[0.0], [1.0]])
    trained = {("0.0000e+00",), ("5.0000e-01",), ("1.0000e+00",)}
    replayed = {("5.0000e-01",)}
    history = {("0.0000e+00",): [2.0]}
    losses = {
        ("0.0000e+00",): 1.0,
        ("2.5000e-01",): 4.0,
        ("5.0000e-01",): 3.0,
        ("7.5000e-01",): 5.0,
        ("1.0000e+00",): 2.0,
    }

    updated, result = GreedySearch().search(
        grid,
        corners,
        trained,
        replayed,
        history,
        losses.__getitem__,
    )

    assert result.as_legacy_list() == [
        [("7.5000e-01",), 5.0],
        [("5.0000e-01",), 3.0],
        [None, 1e10],
    ]
    assert updated[("0.0000e+00",)] == [2.0, 1.0]
    assert updated[("5.0000e-01",)] == [3.0]
    assert updated[("1.0000e+00",)] == [2.0]
    assert updated[("7.5000e-01",)] == [5.0]


def test_greedy_search_supports_comparison_transform():
    grid = np.asarray([[0.0], [0.5], [1.0]])
    losses = {
        ("0.0000e+00",): 1.0,
        ("5.0000e-01",): 2.0,
        ("1.0000e+00",): 3.0,
    }
    _, result = GreedySearch().search(
        grid,
        np.asarray([[0.0], [1.0]]),
        {("0.0000e+00",)},
        set(),
        {},
        losses.__getitem__,
        loss_transform=lambda loss, point: loss * (1.0 - point[0]),
    )
    assert result.new.parameter == ("5.0000e-01",)
    assert result.new.loss == 1.0
