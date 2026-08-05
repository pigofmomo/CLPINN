from pathlib import Path

from cl_pinn import paths
from cl_pinn.experiments import reproduce_legacy
from cl_pinn.experiments.param_pde.Burgers import Burgers_param


def test_project_paths_follow_repository_layout():
    expected_root = Path(__file__).resolve().parents[2]
    assert paths.PROJECT_ROOT == expected_root
    assert paths.RUNS_ROOT == expected_root / "results" / "runs"
    assert paths.REFERENCE_TRUTH_ROOT == expected_root / "data" / "reference_truth"
    assert paths.case_data_dir("Burgers") == expected_root / "data" / "cases" / "burgers"


def test_case_data_lookup_does_not_depend_on_current_directory(
    tmp_path, monkeypatch
):
    expected = paths.case_data_path("burgers", "Burgers_nu_1.00e-02.npy")
    monkeypatch.chdir(tmp_path)
    assert paths.case_data_path(
        "burgers", "Burgers_nu_1.00e-02.npy"
    ) == expected


def test_reproduction_resource_metadata_does_not_create_symlink(tmp_path):
    metadata = reproduce_legacy._prepare_case_resources(Burgers_param, tmp_path)
    assert metadata == {
        "source": "data/cases/burgers",
        "kind": "project_relative",
    }
    assert not (tmp_path / "data").exists()
