import ast
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

import inference


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    rows = [
        {"model_id": "ridge_tuned", "model": "ridge", "version": "tuned", "SELECTED": False,
         "cv_rmse_mean": 19.778549, "cv_mae_mean": 13.634122, "cv_r2_mean": .750515, "test_rmse": 20.147087},
        {"model_id": "xgboost_optuna_gap_candidate", "model": "xgboost", "version": "optuna_gap_experiment", "SELECTED": True,
         "cv_rmse_mean": 16.438560, "cv_mae_mean": 10.463124, "cv_r2_mean": .827645, "test_rmse": np.nan},
    ]
    path = tmp_path / "comparison.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setattr(inference, "RESULTS_PATH", path)
    return path


def test_default_uses_recorded_selection_and_preserves_results(comparison, monkeypatch):
    before = comparison.read_bytes()
    calls = []

    def predict(bookings, model_id):
        calls.append((bookings, model_id))
        return np.array([126.905960])

    monkeypatch.setattr(inference, "predict_bookings", predict)
    result = inference.predict_regression(inference.EXAMPLE_BOOKING)
    assert calls == [(inference.EXAMPLE_BOOKING, "xgboost_optuna_gap_candidate")]
    assert result["predictions"] == [{"ADR": 126.905960}]
    assert result["recorded_metrics"]["test_rmse"] is None
    assert result["recorded_metrics"]["cv_rmse_mean"] == 16.438560
    assert comparison.read_bytes() == before
    json.dumps(result, allow_nan=False)


def test_explicit_model_and_validation_warnings_are_preserved(comparison, monkeypatch):
    def predict(bookings, model_id):
        assert model_id == "ridge_tuned"
        warnings.warn("Negative ADR clipped to 0", UserWarning)
        return np.array([0.])

    monkeypatch.setattr(inference, "predict_bookings", predict)
    result = inference.predict_regression(inference.EXAMPLE_BOOKING, "ridge_tuned")
    assert result["model"] == "ridge" and result["version"] == "tuned"
    assert result["warnings"] == ["Negative ADR clipped to 0"]
    assert result["recorded_metrics"]["test_rmse"] == 20.147087


def test_unknown_model_does_not_load_a_pipeline(comparison, monkeypatch):
    monkeypatch.setattr(inference, "predict_bookings", lambda *a, **k: pytest.fail("Loaded unknown model"))
    with pytest.raises(ValueError, match="Unknown regression model"):
        inference.predict_regression(inference.EXAMPLE_BOOKING, "unknown")


@pytest.mark.parametrize("message", ["Arrival date is outside the training range", "Missing model; run refit"])
def test_existing_prediction_errors_reach_the_gui_caller(comparison, monkeypatch, message):
    def predict(*args, **kwargs):
        raise ValueError(message)

    monkeypatch.setattr(inference, "predict_bookings", predict)
    with pytest.raises(ValueError, match=message):
        inference.predict_regression(inference.EXAMPLE_BOOKING)


def test_missing_or_ambiguous_comparison_fails_clearly(comparison):
    rows = pd.read_csv(comparison)
    rows["SELECTED"] = True
    rows.to_csv(comparison, index=False)
    with pytest.raises(ValueError, match="one selected model"):
        inference.load_results()
    comparison.unlink()
    with pytest.raises(FileNotFoundError, match="Missing recorded model comparison"):
        inference.load_results()


def test_application_has_no_training_evaluation_or_result_writes():
    root = Path(__file__).resolve().parents[1]
    forbidden = {"fit", "fit_transform", "run_train", "run_tune", "run_refit", "run_evaluate",
                 "prepare_training_data", "prepare_regression_data", "to_csv", "write_text", "dump"}
    for name in ["inference.py", "service.py"]:
        tree = ast.parse((root / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                assert called not in forbidden, (name, called)
