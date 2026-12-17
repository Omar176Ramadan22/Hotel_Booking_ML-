import hashlib
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import main
from src.data.rules import write_training_limits
from src.evaluation import comparison
from src.features.columns import feature_columns
from src.inference import predict
from src.regression import phase2_refit
from src.regression.models import get_pipeline
from test_preprocessing import make_bookings
from test_regression_extensions import test_comparison_selects_all_versions_without_using_heldout_metrics as prepare_comparison


def write_policy(directory):
    recipe = directory / "experiments/optuna_xgboost_gap/selection.json"
    recipe.parent.mkdir(parents=True)
    parameters = {"model__n_estimators": 3, "model__max_depth": 2, "model__random_state": 42}
    recipe.write_text(json.dumps({"status": "feasible_candidate", "selected": {
        "trial": 10, "feasible": True, "gap": .7, "cv_rmse": 16.4, "cv_mae": 10.4,
        "cv_r2": .82, "parameters": parameters}}))
    policy = {"model_id": "xgboost_optuna_gap_candidate", "trial": 10, "gap_threshold": 1.,
              "recipe": "experiments/optuna_xgboost_gap/selection.json",
              "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
              "artifact_path": "artifacts/experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib",
              "selection_rule": "TA-approved mean CV gap <= 1; lowest CV RMSE among feasible Optuna trials"}
    path = directory / "results/regression_deployment_selection.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(policy))
    return recipe, parameters


def test_comparison_preserves_approved_trial_instead_of_reverting_to_lowest_error(tmp_path):
    prepare_comparison(tmp_path)
    old = pd.read_csv(tmp_path / "tables/regression_model_comparison.csv").set_index("model_id")
    recipe, _ = write_policy(tmp_path)
    result = comparison.run_compare(tmp_path)
    assert len(result) == 10 and int(result.SELECTED.sum()) == 1
    selected = result.loc[result.SELECTED].iloc[0]
    assert selected.model_id == "xgboost_optuna_gap_candidate" and selected.cv_gap <= selected.gap_threshold
    assert selected.cv_rmse_mean > result.cv_rmse_mean.min()
    for name in old.index:
        assert result.set_index("model_id").loc[name, "cv_rmse_mean"] == old.loc[name, "cv_rmse_mean"]
    assert "TA-approved" in comparison.selection_description(selected.to_dict())
    recipe.write_text(recipe.read_text() + "\n")
    with pytest.raises(ValueError, match="recipe changed"):
        comparison.run_compare(tmp_path)


def test_optuna_default_predicts_without_fitting_and_has_actionable_missing_file_hint(tmp_path, monkeypatch):
    data = make_bookings()
    pipeline = get_pipeline("xgboost", {"model__n_estimators": 3, "model__max_depth": 2}).fit(
        data.drop(columns="ADR"), data.ADR)
    artifact = tmp_path / "experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib"
    artifact.parent.mkdir(parents=True)
    joblib.dump(pipeline, artifact)
    write_training_limits(artifact, data, feature_columns("regression")[0])
    monkeypatch.setattr(predict, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(predict, "selected_result", lambda: {
        "model_id": "xgboost_optuna_gap_candidate", "model": "xgboost"})
    monkeypatch.setattr(Pipeline, "fit", lambda *a, **k: pytest.fail("Prediction fitted a model"))
    assert predict.default_model_id() == "xgboost_optuna_gap_candidate"
    implicit = predict.predict_bookings(predict.EXAMPLE_BOOKING)
    explicit = predict.predict_bookings(predict.EXAMPLE_BOOKING, model_id="xgboost_optuna_gap_candidate")
    np.testing.assert_array_equal(implicit, explicit)
    monkeypatch.setattr(predict, "ARTIFACT_DIR", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="refit --task regression --model xgboost --stage optuna_gap_candidate"):
        predict.predict_bookings(predict.EXAMPLE_BOOKING)


def test_optuna_refit_uses_fixed_recipe_without_search_or_loading_fitted_model(tmp_path, monkeypatch):
    data = make_bookings()
    X, y = data.drop(columns="ADR"), data.ADR
    recipe, parameters = write_policy(tmp_path / "outputs")
    protocol = {"training_rows": len(X), "training_membership_sha256": hashlib.sha256(
        X.index.to_numpy(dtype=np.int64).tobytes()).hexdigest()}
    (recipe.parent / "protocol.json").write_text(json.dumps(protocol))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(phase2_refit, "prepare_training_data", lambda **k: SimpleNamespace(X_train=X, y_train=y))
    cfg = {"random_state": 42}
    monkeypatch.setattr(phase2_refit, "load_config", lambda: cfg)
    real_fit, fitted = Pipeline.fit, []

    def fit(pipeline, features, target=None, **kwargs):
        if "model" in pipeline.named_steps:
            assert not hasattr(pipeline.named_steps["model"], "n_features_in_")
            assert not hasattr(pipeline.named_steps["preprocess"], "n_features_in_")
            assert features is X and target is y
            fitted.append(pipeline)
        return real_fit(pipeline, features, target, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(phase2_refit.joblib, "load", lambda *a, **k: pytest.fail("Refit loaded a fitted pipeline"))
    artifact = phase2_refit.run_optuna_refit(tmp_path / "fresh_artifacts")
    assert len(fitted) == 1 and fitted[0].get_params()["model__n_estimators"] == parameters["model__n_estimators"]
    metadata = json.loads(artifact.with_name(artifact.name + ".meta.json").read_text())
    assert metadata["selected_params"] == parameters and metadata["stage"] == "optuna_gap_experiment"
    assert artifact.with_suffix(".bounds.json").exists()
    with pytest.raises(FileExistsError):
        phase2_refit.run_optuna_refit(artifact.parent)


def test_optuna_refit_cli_dispatch(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(phase2_refit, "run_optuna_refit", lambda output_dir: calls.append(output_dir))
    monkeypatch.setattr("sys.argv", ["main.py", "refit", "--task", "regression", "--model", "xgboost",
                                    "--stage", "optuna_gap_candidate", "--output-dir", str(tmp_path)])
    main.main()
    assert calls == [str(tmp_path)]
