import inspect
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import optuna_xgboost_gap as review
from src.data.split import grouped_cv_folds
from test_preprocessing import make_bookings


def toy_preparation():
    data = make_bookings()
    X = data.drop(columns="ADR")
    groups = pd.Series(np.repeat(np.arange(20), 3), index=X.index)
    return SimpleNamespace(X_train=X, y_train=data.ADR, baseline_cv=grouped_cv_folds(X, groups, 5))


def fake_metrics(gap, rmse):
    summary = {"train_rmse": rmse - gap, "cv_rmse": rmse, "gap": gap,
               "cv_mae": rmse / 2, "cv_r2": .8, "cv_rmse_std": .2}
    folds = [{"fold": i + 1, "train_rmse": rmse - gap, "validation_rmse": rmse,
              "gap": gap, "validation_mae": rmse / 2, "validation_r2": .8} for i in range(5)]
    return summary, folds


def test_mean_gap_and_feasible_selection_do_not_reward_underfitting_alone():
    assert review.mean_gap([2, 3], [4, 2]) == 1.
    rows = [{"cv_rmse": 10., "cv_mae": 5., "gap": 2.},
            {"cv_rmse": 12., "cv_mae": 6., "gap": .8},
            {"cv_rmse": 13., "cv_mae": 6.5, "gap": .2}]
    assert review.select_feasible(rows, 1.) is rows[1]
    assert review.select_feasible(rows, .1) is None


def test_assessment_fits_fresh_pipelines_only_on_grouped_fitting_rows(monkeypatch):
    prep = toy_preparation()
    permitted = [set(prep.X_train.index[fit]) for fit, _ in prep.baseline_cv]
    calls, original_fit = [], Pipeline.fit

    def fit(pipeline, frame, target=None, **kwargs):
        if "model" in pipeline.named_steps:
            assert not hasattr(pipeline.named_steps["model"], "n_features_in_")
            assert not hasattr(pipeline.named_steps["preprocess"], "n_features_in_")
            assert set(frame.index) in permitted
            calls.append(set(frame.index))
        return original_fit(pipeline, frame, target, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit)
    metrics, folds = review.assess(prep, {"model__n_estimators": 2, "model__max_depth": 2, "model__random_state": 42})
    assert len(calls) == len(folds) == 5
    assert metrics["gap"] == pytest.approx(np.mean([row["gap"] for row in folds]))


@pytest.mark.parametrize("feasible", [True, False])
def test_gap_triggers_bounded_search_and_only_feasible_candidate_is_saved(tmp_path, monkeypatch, feasible):
    prep = toy_preparation()
    parameters = {"model__max_depth": 2, "model__min_child_weight": 1,
                  "model__n_estimators": 2, "model__random_state": 42}
    count = []

    def assess(prepared, params):
        assert prepared is prep
        count.append(params)
        if len(count) == 1:
            return fake_metrics(2., 10.)
        return fake_metrics(.8 if feasible else 1.5, 12.)

    monkeypatch.setattr(review, "assess", assess)
    monkeypatch.setattr(review, "suggest_parameters", lambda trial, original: dict(original))
    artifact = tmp_path / "artifacts/candidate.joblib"
    decision = review.run(prep, parameters, tmp_path / "results", artifact, n_trials=2)
    assert len(count) == 3 and decision["completed_trials"] == 2
    assert decision["holdout_evaluated"] is False and decision["production_replaced"] is False
    assert len(pd.read_csv(tmp_path / "results/trials.csv")) == 2
    assert decision["feasible_trials"] == (2 if feasible else 0)
    if feasible:
        assert decision["status"] == "feasible_candidate"
        assert artifact.with_suffix(".bounds.json").is_file()
        metadata = json.loads(artifact.with_name(artifact.name + ".meta.json").read_text())
        assert metadata["gap_threshold"] == 1. and metadata["experimental"] is True
        assert metadata["selected_params"] == parameters
        assert joblib.load(artifact).get_params()["model__n_estimators"] == 2
    else:
        assert decision["status"] == "no_feasible_trial" and not artifact.exists()
    with pytest.raises(FileExistsError):
        review.run(prep, parameters, tmp_path / "results", artifact, n_trials=2)


def test_small_baseline_gap_skips_optuna_and_preserves_current_model(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "assess", lambda *a: fake_metrics(.5, 10.))
    monkeypatch.setattr(review.optuna, "create_study", lambda **k: pytest.fail("Unnecessary search"))
    artifact = tmp_path / "candidate.joblib"
    decision = review.run(toy_preparation(), {}, tmp_path / "results", artifact)
    assert decision["status"] == "search_not_needed" and not artifact.exists()


def test_no_saved_model_loading_or_heldout_access_and_bounded_parameters():
    source = inspect.getsource(review)
    for forbidden in ("joblib.load", "X_test", "y_test", "prepare_evaluation"):
        assert forbidden not in source
    assert "set_constraint" in source and "seed=42" in source
    assert set(review.SEARCH_SPACE) == {"model__max_depth", "model__min_child_weight",
                                       "model__reg_lambda", "model__reg_alpha", "model__n_estimators"}
