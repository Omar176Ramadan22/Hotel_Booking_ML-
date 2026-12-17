"""Group-aware stacking over the tuned Logistic, RF, XGBoost, and MLP pipelines."""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import BaseCrossValidator, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ...config import N_SPLITS, RANDOM_STATE, get_output_dir
from ...preprocessing.preprocessing import _group_signatures, get_data
from ...preprocessing.grouped_inputs import prepare
from ...preprocessing.inference import SelectColumns
from ...utils import metric_row
from ..logistic_regression import model as logistic
from ..mlp import model as mlp_tuned
from ..random_forest import model as forest
from ..xgboost import model as xgboost_tuned


class FeatureSignatureGroupedCV(BaseCrossValidator):
    """CV splitter that derives duplicate-row groups from X for sklearn stacking."""

    def __init__(self, n_splits=N_SPLITS, random_state=RANDOM_STATE, signature_columns=None):
        self.signature_columns = signature_columns
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y, groups=None):
        if groups is None:
            frame = pd.DataFrame(X)
            if self.signature_columns is not None:
                frame = frame[list(self.signature_columns)]
            groups = _group_signatures(frame)
        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        yield from splitter.split(X, y, groups)


def stacking_inputs(data):
    """Primary features plus Agent/Company, which the Logistic Regression base needs."""
    fields = list(data.primary_cols) + ["Agent", "Company"]
    return tuple(prepare(frame, fields) for frame in
                 (data.X_train_all, data.X_val_all, data.X_test_all))


def base_estimators(tuned_results, X):
    lr_fields = logistic.load_lock()["features"]
    rf_fields = forest.load_lock()["features"]
    lr = Pipeline([("columns", SelectColumns(lr_fields)),
                   *logistic.make_pipeline(X[lr_fields]).steps])
    return [
        ("logistic_regression", lr),
        ("random_forest", forest.make_pipeline(X[rf_fields])),
        ("xgboost", tuned_results["Tuned XGBoost"]["model"]),
        ("mlp", tuned_results["Tuned MLP"]["model"]),
    ]


def train(tuned_results=None):
    if tuned_results is None:
        tuned_results = {r["name"]: r for r in (xgboost_tuned.train(), mlp_tuned.train())}
    data = get_data()
    X_train, X_val, _ = stacking_inputs(data)
    fitted = StackingClassifier(
        estimators=base_estimators(tuned_results, X_train),
        final_estimator=LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
        stack_method="predict_proba",
        cv=FeatureSignatureGroupedCV(signature_columns=data.primary_cols),
        passthrough=False, n_jobs=1,
    )
    fit_start = time.perf_counter()
    fitted.fit(X_train, data.y_train)
    fit_seconds = time.perf_counter() - fit_start
    probability = fitted.predict_proba(X_val)[:, 1]
    # A comparable CV score would require nested Optuna tuning inside every
    # outer CV fold. Do not report a leaky/optimistic stacked CV value.
    cv_row = {"Model": "Stacking tuned bases", "CV_F1_Mean": np.nan,
              "CV_F1_Std": np.nan, "CV_Precision": np.nan, "CV_Recall": np.nan,
              "CV_ROC_AUC": np.nan, "CV_PR_AUC": np.nan, "CV_Seconds": np.nan,
              "CV_Note": "Not reported: nested tuning required for a comparable estimate"}
    val_row = {"Model": "Stacking tuned bases", **metric_row(data.y_val, probability)}
    result = {"name": "Stacking tuned bases", "model": fitted,
              "cv_row": cv_row, "val_row": val_row,
              "val_probability": probability, "fit_seconds": fit_seconds}
    pd.DataFrame([cv_row]).to_csv(get_output_dir() / "stacking_cv.csv", index=False)
    return result


if __name__ == "__main__":
    print(train()["val_row"])
