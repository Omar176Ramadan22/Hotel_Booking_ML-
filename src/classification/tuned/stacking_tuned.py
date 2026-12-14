"""Group-aware stacking over the tuned Logistic, RF, XGBoost, and MLP pipelines."""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import BaseCrossValidator, StratifiedGroupKFold

from ..config import N_SPLITS, RANDOM_STATE, get_output_dir
from ..preprocessing.preprocessing import _group_signatures, get_data
from ..utils import metric_row


class FeatureSignatureGroupedCV(BaseCrossValidator):
    """CV splitter that derives duplicate-row groups from X for sklearn stacking."""

    def __init__(self, n_splits=N_SPLITS, random_state=RANDOM_STATE):
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y, groups=None):
        groups = _group_signatures(pd.DataFrame(X)) if groups is None else groups
        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        yield from splitter.split(X, y, groups)


def train(tuned_results):
    data = get_data()
    bases = ["Logistic Regression", "Random Forest", "XGBoost", "MLP"]
    estimators = [(name.lower().replace(" ", "_"), tuned_results[f"Tuned {name}"]["model"]) for name in bases]
    fitted = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
        stack_method="predict_proba", cv=FeatureSignatureGroupedCV(),
        passthrough=False, n_jobs=1,
    )
    fit_start = time.perf_counter()
    fitted.fit(data.X_train_primary, data.y_train)
    fit_seconds = time.perf_counter() - fit_start
    probability = fitted.predict_proba(data.X_val_primary)[:, 1]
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
