import json

from cl_pinn.configuration import ExperimentConfig, SamplingConfig
from cl_pinn.data.replay import ReplayBuffer, ReplayDecision
from cl_pinn.search import SearchCandidate, SearchResult


def result(new, replayed, replaceable):
    return SearchResult(
        SearchCandidate(*new),
        SearchCandidate(*replayed),
        SearchCandidate(*replaceable),
    )


def test_replay_adds_better_new_point_and_sparsifies_easiest_point():
    buffer = ReplayBuffer()
    decision = buffer.decide(
        result((("new",), 9.0), (("old_sparse",), 6.0), (("easy",), 2.0))
    )
    assert decision.add_parameter == ("new",)
    assert decision.make_sparse == ("easy",)
    buffer.apply(decision)
    assert buffer.sparse_parameters == {("easy",)}


def test_replay_can_swap_sparse_and_dense_points():
    buffer = ReplayBuffer({("old_sparse",)})
    decision = buffer.decide(
        result((("new",), 3.0), (("old_sparse",), 8.0), (("easy",), 2.0))
    )
    assert decision.make_dense == ("old_sparse",)
    assert decision.make_sparse == ("easy",)
    buffer.apply(decision)
    assert buffer.sparse_parameters == {("easy",)}


def test_replay_noop_when_no_candidate_improves_state():
    buffer = ReplayBuffer()
    decision = buffer.decide(result((None, 0.0), (None, 0.0), (None, 1e10)))
    assert not decision.changed
    assert buffer.sparse_parameters == set()


def test_replay_never_sparsifies_protected_corner():
    corner = ("0.0000e+00",)
    buffer = ReplayBuffer(protected_parameters={corner})
    decision = buffer.decide(
        result((("new",), 9.0), (("old_sparse",), 6.0), (corner, 2.0))
    )
    assert not decision.changed

    # 第二层防线：即使调用方直接提交错误决策，apply 也必须拒绝。
    buffer.apply(ReplayDecision(make_sparse=corner, changed=True))
    assert corner not in buffer.sparse_parameters


def test_experiment_config_round_trip(tmp_path):
    config = ExperimentConfig(
        case="Burgers",
        method="uniform",
        seed=7,
        output_dir="runs/test",
        sampling=SamplingConfig(
            strategy="uniform", num_params=3, num_domain=10, num_boundary=4
        ),
    ).validate()
    path = tmp_path / "config.json"
    config.save(path)
    loaded = ExperimentConfig.load(path)
    assert loaded == config
    assert json.loads(path.read_text())["sampling"]["num_params"] == 3


def test_replay_explore_first_adds_useful_new_point_before_restoring_old_point():
    buffer = ReplayBuffer({("old_sparse",)}, explore_new_before_replay=True)
    decision = buffer.decide(
        result((("new",), 3.0), (("old_sparse",), 8.0), (("easy",), 2.0))
    )
    assert decision.add_parameter == ("new",)
    assert decision.make_sparse == ("easy",)
