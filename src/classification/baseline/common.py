"""Shared training loop for untuned baseline estimators."""

import time

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from ..preprocessing.preprocessing import build_pipeline, get_data
from ..utils import display, metric_row

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def train_baseline(name, model, scale_encoded=False, data=None):
    data = data or get_data()
    X, y = data.X_train_primary, data.y_train
    pipeline = build_pipeline(clone(model), X, scale_encoded=scale_encoded)
    start = time.perf_counter()
    scores = cross_validate(
        pipeline, X, y, cv=data.cv_splits, scoring=SCORING,
        return_train_score=True, n_jobs=1, error_score="raise",
    )
    cv_seconds = time.perf_counter() - start
    cv_row = {
        "Model": name,
        "CV_F1_Mean": scores["test_f1"].mean(),
        "CV_F1_Std": scores["test_f1"].std(),
        "CV_Precision": scores["test_precision"].mean(),
        "CV_Recall": scores["test_recall"].mean(),
        "CV_ROC_AUC": scores["test_roc_auc"].mean(),
        "CV_PR_AUC": scores["test_pr_auc"].mean(),
        "Train_F1_Mean": scores["train_f1"].mean(),
        "Train_CV_Gap": scores["train_f1"].mean() - scores["test_f1"].mean(),
        "CV_Seconds": cv_seconds,
    }
    fitted = clone(pipeline)
    fit_start = time.perf_counter()
    fitted.fit(X, y)
    fit_seconds = time.perf_counter() - fit_start
    probability = fitted.predict_proba(data.X_val_primary)[:, 1]
    val_row = {"Model": name, **metric_row(data.y_val, probability, 0.5)}
    return {
        "name": name,
        "pipeline": pipeline,
        "model": fitted,
        "cv_row": cv_row,
        "val_probability": probability,
        "val_row": val_row,
        "fit_seconds": fit_seconds,
    }


def report(result):
    display(pd.DataFrame([result["cv_row"]]).round(4))
    display(pd.DataFrame([result["val_row"]]).round(4))
