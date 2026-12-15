import ast
import hashlib
import inspect
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

import main
from src.inference import predict
from src.regression import phase2_refit
from src.regression.models import get_pipeline
from test_preprocessing import make_bookings


@pytest.mark.parametrize("name", ["ridge", "xgboost", "random_forest"])
def test_recorded_parameters_merge_search_over_original(name):
    parameters, source = phase2_refit.selected_parameters(name)
    recorded = json.loads(source.read_text())
    expected = recorded["best_params"] if name == "ridge" else {
        **recorded["original_params"], **recorded["selected_search_params"]}
    assert parameters == {**expected, "model__random_state": 42}


@pytest.mark.parametrize("name", ["ridge", "xgboost", "random_forest"])
def test_fresh_phase2_fits_are_reproducible_and_training_only(name, tmp_path, monkeypatch):
    data = make_bookings()
    X, y = data.drop(columns="ADR"), data.ADR
    prep = SimpleNamespace(X_train=X, y_train=y)
    source = tmp_path / "recipe.json"
    parameters = {"model__random_state": 42}
    if name == "ridge":
        parameters.update(model__alpha=0.0001,
                          preprocess__encode__num__polynomial__degree=2)
    else:
        parameters.update(model__n_estimators=3, model__max_depth=2)
    source.write_text(json.dumps(parameters))
    monkeypatch.setattr(phase2_refit, "selected_parameters", lambda model: (parameters, source))
    monkeypatch.setattr(phase2_refit, "prepare_training_data", lambda **kwargs: prep)
    protocol_dir = tmp_path / "experiments/ridge_search"
    protocol_dir.mkdir(parents=True)
    protocol = {"training_rows": len(X), "training_membership_sha256": hashlib.sha256(
        X.index.to_numpy(dtype=np.int64).tobytes()).hexdigest()}
    (protocol_dir / "ridge_protocol.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(phase2_refit, "EXPERIMENT_DIR", protocol_dir.parent)
    fitted, original_fit = [], Pipeline.fit

    def fit(pipeline, features, target=None, **kwargs):
        if "model" in pipeline.named_steps:
            assert not hasattr(pipeline.named_steps["model"], "n_features_in_")
            assert not hasattr(pipeline.named_steps["preprocess"], "n_features_in_")
            assert features is X and target is y
            fitted.append(pipeline)
        return original_fit(pipeline, features, target, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "fit", fit)
        patch.setattr(phase2_refit.joblib, "load", lambda *a, **k: pytest.fail("Refit loaded a model"))
        paths = [phase2_refit.run_phase2_refit(name, tmp_path / str(i)) for i in range(2)]
    assert len(fitted) == 2 and fitted[0] is not fitted[1]
    np.testing.assert_allclose(joblib.load(paths[0]).predict(X), joblib.load(paths[1]).predict(X),
                               rtol=1e-12, atol=1e-12)
    for path in paths:
        assert path.with_suffix(".bounds.json").is_file()
        metadata = json.loads(path.with_name(path.name + ".meta.json").read_text())
        assert metadata["selected_params"] == parameters
        assert metadata["training_rows"] == len(X)
        assert metadata["training_membership_sha256"] == protocol["training_membership_sha256"]
    before = paths[0].read_bytes()
    monkeypatch.setattr(phase2_refit, "prepare_training_data", lambda **k: pytest.fail("Overwrite prepared data"))
    with pytest.raises(FileExistsError):
        phase2_refit.run_phase2_refit(name, paths[0].parent)
    assert paths[0].read_bytes() == before


def test_phase2_refit_source_has_no_model_load_search_or_holdout_access():
    source = inspect.getsource(phase2_refit)
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    assert not any(isinstance(node.func, ast.Attribute) and node.func.attr == "load" for node in calls)
    for forbidden in ("X_test", "y_test", "GridSearchCV", "RandomizedSearchCV", "prepare_evaluation"):
        assert forbidden not in source


def test_phase2_cli_dispatch_is_explicit(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(phase2_refit, "run_phase2_refit", lambda name, output_dir: calls.append((name, output_dir)))
    monkeypatch.setattr("sys.argv", ["main.py", "refit", "--task", "regression", "--model", "all",
                                    "--stage", "phase2_candidate", "--output-dir", str(tmp_path)])
    main.main()
    assert calls == [(name, str(tmp_path)) for name in ("ridge", "xgboost", "random_forest")]


def test_versioned_original_prediction_falls_back_to_existing_original(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "ARTIFACT_DIR", tmp_path)
    original = tmp_path / "regression_ridge_tuned.joblib"
    original.touch()
    assert predict._model_artifact("ridge_tuned") == original
    recreated = tmp_path / "recreated_original/regression_ridge_tuned.joblib"
    recreated.parent.mkdir()
    recreated.touch()
    assert predict._model_artifact("ridge_tuned") == recreated


def test_missing_selected_candidate_explains_fixed_recipe_refit(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(predict, "default_model_id", lambda: "xgboost_phase2_candidate")
    with pytest.raises(FileNotFoundError, match="refit --task regression --model xgboost --stage phase2_candidate"):
        predict.predict_bookings(predict.EXAMPLE_BOOKING)


def test_changed_training_membership_is_rejected_before_factory(tmp_path, monkeypatch):
    data = make_bookings()
    directory = tmp_path / "ridge_search"
    directory.mkdir()
    (directory / "ridge_protocol.json").write_text(json.dumps({
        "training_rows": len(data), "training_membership_sha256": "wrong"}))
    monkeypatch.setattr(phase2_refit, "EXPERIMENT_DIR", tmp_path)
    monkeypatch.setattr(phase2_refit, "selected_parameters", lambda name: ({}, tmp_path / "recipe"))
    monkeypatch.setattr(phase2_refit, "prepare_training_data", lambda **k: SimpleNamespace(
        X_train=data.drop(columns="ADR"), y_train=data.ADR))
    monkeypatch.setattr(phase2_refit, "get_pipeline", lambda *a: pytest.fail("Created model before membership check"))
    with pytest.raises(ValueError, match="Training membership differs"):
        phase2_refit.run_phase2_refit("ridge", tmp_path / "artifacts")
