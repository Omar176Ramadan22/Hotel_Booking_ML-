import hashlib
import json
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import main
from src.evaluation import comparison
from src.evaluation.metrics import regression_scores
from src.regression import phase2_refit, train
from src.regression.models import get_pipeline
from test_preprocessing import make_bookings


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    data = make_bookings()
    X, y = data.drop(columns="ADR"), data.ADR
    prep = SimpleNamespace(X_train=X.iloc[:-2], y_train=y.iloc[:-2],
                           X_test=X.iloc[-2:], y_test=y.iloc[-2:],
                           groups_train=pd.Series(["fit"] * (len(X) - 2)),
                           groups_test=pd.Series(["holdout"] * 2))
    parameters = {"model__n_estimators": 3, "model__max_depth": 2, "model__random_state": 42}
    pipeline = get_pipeline("xgboost", parameters).fit(prep.X_train, prep.y_train)
    artifact = tmp_path / "candidate.joblib"
    joblib.dump(pipeline, artifact)
    meta = {"selected_params": parameters, "training_rows": len(prep.X_train),
            "training_membership_sha256": hashlib.sha256(
                prep.X_train.index.to_numpy(dtype="int64").tobytes()).hexdigest(),
            "versions": {"test": "synthetic"}}
    metadata_path = tmp_path / "candidate.joblib.meta.json"
    metadata_path.write_text(json.dumps(meta))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(parameters))
    (tmp_path / "xgboost_comparison_summary.json").write_text(json.dumps({
        "new_search_candidate": {"fold_mean_metrics": {"test_rmse": -14.15}}}))
    cfg = train.load_config()
    cfg["outputs"]["dir"] = str(tmp_path)
    monkeypatch.setattr(train, "load_config", lambda: cfg)
    monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: prep)
    monkeypatch.setattr(comparison, "selected_result", lambda: {
        "model_id": "xgboost_phase2_candidate", "version": "phase2_candidate",
        "model": "xgboost", "artifact_path": str(artifact)})
    monkeypatch.setattr(phase2_refit, "selected_parameters", lambda name: (parameters, recipe))
    result = tmp_path / "phase2_analysis/heldout/xgboost_phase2_candidate_test_results.json"
    return prep, pipeline, artifact, metadata_path, result


def test_selected_holdout_evaluation_loads_once_never_fits_and_refuses_repeat(candidate, monkeypatch):
    prep, pipeline, artifact, _, output = candidate
    before = artifact.read_bytes()
    expected = regression_scores(prep.y_test, pipeline.predict(prep.X_test))
    calls, original_predict = [], Pipeline.predict

    def predict(self, data, **kwargs):
        calls.append(data)
        return original_predict(self, data, **kwargs)

    monkeypatch.setattr(Pipeline, "predict", predict)
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **k: pytest.fail("Evaluation fitted a pipeline"))
    monkeypatch.setattr(train, "get_pipeline", lambda *a, **k: pytest.fail("Created an estimator"))
    result = train.run_evaluate("xgboost_phase2_candidate", phase2=True)
    assert result["status"] == "completed"
    assert result["heldout"] == expected
    assert len(calls) == 2 and calls[0] is prep.X_train and calls[1] is prep.X_test
    assert result["training_rows"] == len(prep.X_train) and result["heldout_rows"] == 2
    assert "previously inspected" in result["holdout_status"]
    assert "raw predictions" in result["metric_policy"]
    assert json.loads(output.read_text())["heldout"] == expected
    assert artifact.read_bytes() == before
    saved = output.read_bytes()
    monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: pytest.fail("Repeated holdout access"))
    monkeypatch.setattr(train.joblib, "load", lambda *a, **k: pytest.fail("Repeated model load"))
    with pytest.raises(FileExistsError, match="do not repeat"):
        train.run_evaluate("xgboost_phase2_candidate", phase2=True)
    assert output.read_bytes() == saved


def test_unselected_version_is_rejected_before_holdout_access(candidate, monkeypatch):
    monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: pytest.fail("Read holdout"))
    with pytest.raises(ValueError, match="already-selected"):
        train.run_evaluate("random_forest_phase2_candidate", phase2=True)


def test_changed_recipe_is_rejected_before_holdout_access(candidate, monkeypatch):
    _, _, _, metadata, output = candidate
    details = json.loads(metadata.read_text())
    details["selected_params"]["model__n_estimators"] = 99
    metadata.write_text(json.dumps(details))
    monkeypatch.setattr(train, "prepare_evaluation_data", lambda **k: pytest.fail("Read holdout"))
    with pytest.raises(ValueError, match="fixed recipe"):
        train.run_evaluate("xgboost_phase2_candidate", phase2=True)
    assert not output.exists()


def test_bad_split_is_recorded_as_failed_without_predictions(candidate, monkeypatch):
    prep, _, _, _, output = candidate
    prep.groups_test = pd.Series(["fit", "fit"])
    monkeypatch.setattr(Pipeline, "predict", lambda *a, **k: pytest.fail("Predicted on wrong split"))
    with pytest.raises(ValueError, match="membership"):
        train.run_evaluate("xgboost_phase2_candidate", phase2=True)
    assert json.loads(output.read_text())["status"] == "failed"
    with pytest.raises(FileExistsError):
        train.run_evaluate("xgboost_phase2_candidate", phase2=True)


def test_evaluate_model_id_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "run_evaluate", lambda name, phase2=False: calls.append((name, phase2)))
    monkeypatch.setattr("sys.argv", ["main.py", "evaluate", "--task", "regression",
                                    "--model-id", "xgboost_phase2_candidate"])
    main.main()
    assert calls == [("xgboost_phase2_candidate", True)]
