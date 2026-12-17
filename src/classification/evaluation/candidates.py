"""Train all baseline and tuned candidates on the shared split for comparison.

Logistic Regression and Random Forest use their original branch recipes here, refitted
on the shared training split so every row in the comparison is scored on unseen data.
The deployable artifacts (classification.train) keep their original training rows.
"""
import time

import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from ..baseline.common import SCORING, train_baseline
from ..baseline.mlp.model import train as baseline_mlp
from ..baseline.random_forest import model as baseline_rf
from ..baseline.xgboost.model import train as baseline_xgb
from ..config import RUN_MLP, RUN_OPTUNA_SEARCH, RUN_STACKING, get_output_dir
from ..preprocessing.grouped_inputs import prepare
from ..preprocessing.inference import SelectColumns
from ..preprocessing.preprocessing import get_data
from ..tuned.logistic_regression import model as lr
from ..tuned.mlp.model import train as tuned_mlp
from ..tuned.random_forest import model as rf
from ..tuned.stacking.model import train as tuned_stacking
from ..tuned.xgboost.model import train as tuned_xgb
from ..utils import display, metric_row


def _locked(name, make, fields):
    data = get_data()
    X = prepare(data.X_train_all, fields)
    X_val = prepare(data.X_val_all, fields)
    pipeline = make(X)
    scores = cross_validate(pipeline, X, data.y_train, cv=data.cv_splits, scoring=SCORING,
                            return_train_score=True, error_score="raise")
    start = time.perf_counter()
    pipeline.fit(X, data.y_train)
    seconds = time.perf_counter() - start
    model = Pipeline([("columns", SelectColumns(fields).fit(X)), *pipeline.steps])
    probability = pipeline.predict_proba(X_val)[:, 1]
    cv_row = {"Model": name, "CV_F1_Mean": scores["test_f1"].mean(),
              "CV_F1_Std": scores["test_f1"].std(),
              "CV_Precision": scores["test_precision"].mean(),
              "CV_Recall": scores["test_recall"].mean(),
              "CV_ROC_AUC": scores["test_roc_auc"].mean(),
              "CV_PR_AUC": scores["test_pr_auc"].mean(),
              "Train_F1_Mean": scores["train_f1"].mean(),
              "Train_CV_Gap": scores["train_f1"].mean() - scores["test_f1"].mean()}
    return {"name": name, "model": _AllColumns(model), "cv_row": cv_row,
            "val_probability": probability, "fit_seconds": seconds,
            "val_row": {"Model": name, **metric_row(data.y_val, probability, 0.5)}}


class _AllColumns:
    """Lets the final-test loop pass primary rows to models that also need Agent/Company."""

    def __init__(self, model):
        self.model = model
        self.named_steps = model.named_steps

    def predict_proba(self, X):
        full = get_data().X_all.loc[X.index]
        return self.model.predict_proba(prepare(full, list(self.model[0].columns)))


def train_candidates():
    lr_fields = lr.load_lock()["features"]
    rf_fields = rf.load_lock()["features"]
    baseline = [
        _locked("Logistic Regression", lambda X: lr.make_pipeline(X, "baseline"), lr_fields),
        train_baseline("Random Forest", baseline_rf.make_model(), baseline_rf.SCALE_ENCODED),
        baseline_xgb(),
    ]
    if RUN_MLP:
        baseline.append(baseline_mlp())
    tuned = []
    if RUN_OPTUNA_SEARCH:
        tuned = [
            _locked("Tuned Logistic Regression", lr.make_pipeline, lr_fields),
            _locked("Tuned Random Forest", rf.make_pipeline, rf_fields),
            tuned_xgb(),
        ]
        if RUN_MLP:
            tuned.append(tuned_mlp())
    results = baseline + tuned
    if RUN_STACKING and RUN_MLP and RUN_OPTUNA_SEARCH:
        stacked = tuned_stacking({result["name"]: result for result in tuned})
        stacked["model"] = _AllColumns(Pipeline([
            ("columns", SelectColumns(list(get_data().primary_cols) + ["Agent", "Company"]).fit(None)),
            ("model", stacked["model"]),
        ]))
        results.append(stacked)

    baseline_table = pd.DataFrame([item["cv_row"] for item in baseline])
    baseline_table.to_csv(get_output_dir() / "baseline_cv_comparison.csv", index=False)
    pd.DataFrame([item["val_row"] for item in results]).to_csv(
        get_output_dir() / "validation_at_050.csv", index=False)
    print("Baseline models (3-fold grouped CV):")
    display(baseline_table.round(4))
    if tuned:
        tuned_table = pd.DataFrame([item["cv_row"] for item in tuned])
        tuned_table.to_csv(get_output_dir() / "tuned_cv_comparison.csv", index=False)
        print("Tuned models (3-fold grouped CV):")
        display(tuned_table.round(4))
    return results
