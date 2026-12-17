import json

import pytest
from sklearn.pipeline import Pipeline

from src.regression import train
from test_phase2_holdout import candidate


@pytest.mark.parametrize("feasible", [True, False])
def test_fixed_optuna_candidate_evaluation_is_separate_no_fit_and_one_time(candidate, tmp_path, monkeypatch, feasible):
    prep, _, source, metadata_source, old_result = candidate
    directory = tmp_path / "optuna_results"
    directory.mkdir()
    parameters = json.loads(metadata_source.read_text())["selected_params"]
    decision = {"status": "feasible_candidate" if feasible else "no_feasible_trial",
                "selected": {"parameters": parameters, "feasible": feasible, "gap": .7,
                             "cv_rmse": 16.4, "train_rmse": 15.7}}
    (directory / "selection.json").write_text(json.dumps(decision))
    artifact = tmp_path / "models/experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(source.read_bytes())
    artifact.with_name(artifact.name + ".meta.json").write_bytes(metadata_source.read_bytes())
    monkeypatch.setattr(train, "ARTIFACT_DIR", tmp_path / "models")
    monkeypatch.setattr(train, "OPTUNA_GAP_DIR", directory)
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **k: pytest.fail("Evaluation trained a model"))
    if not feasible:
        monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: pytest.fail("Read heldout without a candidate"))
        with pytest.raises(ValueError, match="No fixed feasible"):
            train.run_evaluate("xgboost_optuna_gap_candidate", phase2=True)
        return
    before = artifact.read_bytes()
    result = train.run_evaluate("xgboost_optuna_gap_candidate", phase2=True)
    output = old_result.with_name("xgboost_optuna_gap_candidate_test_results.json")
    assert result["status"] == "completed" and result["heldout_rows"] == len(prep.X_test)
    assert result["recorded_cv"] == decision["selected"]
    assert result["evaluation_role"] == "experimental follow-up after earlier holdout inspection"
    assert result["deployment_selection_changed"] is False
    assert artifact.read_bytes() == before and not old_result.exists()
    assert output.exists()
    saved = output.read_bytes()
    monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: pytest.fail("Repeated heldout access"))
    monkeypatch.setattr(train.joblib, "load", lambda *a, **k: pytest.fail("Repeated model loading"))
    with pytest.raises(FileExistsError):
        train.run_evaluate("xgboost_optuna_gap_candidate", phase2=True)
    assert output.read_bytes() == saved
