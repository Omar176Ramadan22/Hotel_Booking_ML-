import ast
import inspect
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

import phase2_ridge_search as phase2
from src.data.split import grouped_cv_folds
from src.features.booking_features import BookingFeatureBuilder
from test_preprocessing import make_bookings


PARAMETERS = {"model__alpha": .0001, "preprocess__encode__num__polynomial__degree": 2}


def toy_training():
    data = make_bookings()
    X, y = data.drop(columns="ADR"), data.ADR
    groups = pd.Series(np.repeat(np.arange(20), 3), index=X.index)
    return SimpleNamespace(X_train=X, y_train=y, groups_train=groups,
                           baseline_cv=grouped_cv_folds(X, groups, 5),
                           tuning_cv=grouped_cv_folds(X, groups, 3))


def test_phase2_search_fresh_fold_fits_final_fit_and_artifact_roundtrip(tmp_path, monkeypatch):
    prep = toy_training()
    permitted = [set(prep.X_train.index[fit]) for fit, _ in (*prep.tuning_cv, *prep.baseline_cv)]
    full_membership = set(prep.X_train.index)
    calls, ridge_calls = [], []
    original_features_fit, original_ridge_fit = BookingFeatureBuilder.fit, Ridge.fit

    def features_fit(self, frame, target=None):
        assert not hasattr(self, "top_agents_")
        members = set(frame.index)
        assert members in permitted or (members == full_membership and len(calls) == 16)
        calls.append(members)
        return original_features_fit(self, frame, target)

    def ridge_fit(self, X, y, **kwargs):
        assert not hasattr(self, "coef_")
        assert self.random_state == 42
        ridge_calls.append(len(y))
        return original_ridge_fit(self, X, y, **kwargs)

    original_load = joblib.load

    def candidate_load(path, *args, **kwargs):
        assert len(calls) == 17
        assert str(path).endswith("candidate.joblib")
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(BookingFeatureBuilder, "fit", features_fit)
    monkeypatch.setattr(Ridge, "fit", ridge_fit)
    monkeypatch.setattr(phase2.joblib, "load", candidate_load)
    artifact = tmp_path / "artifacts/candidate.joblib"
    summary, comparison = phase2.run(prep, PARAMETERS, tmp_path / "results", artifact,
                                     n_iter=2, expected_rows=60)
    assert len(calls) == len(ridge_calls) == 2 * 3 + 2 * 5 + 1
    assert calls[-1] == full_membership
    assert len(comparison) == 2
    assert np.isfinite(comparison.cv_rmse_mean).all()
    assert summary["selected_params"]["preprocess__encode__num__polynomial__degree"] == 2
    verification = phase2.verify_artifact(artifact, summary["selected_params"], 60)
    assert verification["selected_parameters_match"]
    assert verification["bounds_exists"] and verification["metadata_exists"]
    with pytest.raises(FileExistsError):
        phase2.run(prep, PARAMETERS, tmp_path / "results", artifact, n_iter=2, expected_rows=60)
    assert len(calls) == 17


def test_peer_oof_memberships_and_labels_are_verified(tmp_path):
    prep = toy_training()
    membership, _ = phase2.verify_folds(prep, [])
    membership["actual_ADR"] = prep.y_train.to_numpy()
    path = tmp_path / "reference.csv"
    membership.to_csv(path, index=False)
    _, checks = phase2.verify_folds(prep, [path])
    assert checks[0]["training_rows_and_folds_match"]
    membership.loc[0, "fold"] = 99
    membership.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Grouped folds differ"):
        phase2.verify_folds(prep, [path])


def test_search_has_no_saved_model_loading_or_holdout_preparation():
    tree = ast.parse(inspect.getsource(phase2.run))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "load" for n in ast.walk(tree))
    source = inspect.getsource(phase2)
    for forbidden in ("X_test", "y_test", "prepare_evaluation_data", "prepare_regression_data"):
        assert forbidden not in source
