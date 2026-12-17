"""Grouped-CV sensitivity to timing-uncertain features and ArrivalDateYear."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, recall_score

from ..config import get_output_dir
from ..preprocessing.preprocessing import build_pipeline, get_data
from ..utils import display


def run_feature_sensitivity(results):
    data = get_data()
    rf = next((row for row in results if row["name"] == "Tuned Random Forest"), None)
    if rf is None:
        print("Skipping feature sensitivity: Tuned Random Forest candidate not available.")
        return pd.DataFrame()
    base_estimator = clone(rf["model"].named_steps["model"]).set_params(n_jobs=1)
    candidates = {
        "Primary features": list(data.primary_cols),
        "Primary + ADR": list(data.primary_cols) + (["ADR"] if "ADR" in data.X_train_all else []),
        "Primary + TotalOfSpecialRequests": list(data.primary_cols) + (
            ["TotalOfSpecialRequests"] if "TotalOfSpecialRequests" in data.X_train_all else []
        ),
        "Primary without ArrivalDateYear": [c for c in data.primary_cols if c != "ArrivalDateYear"],
    }
    rows = []
    for scenario, columns in candidates.items():
        columns = list(dict.fromkeys(columns))
        if not columns:
            continue
        X = data.X_train_all.loc[:, columns]
        X_val = data.X_val_all.loc[:, columns]
        fold_f1, fold_pr = [], []
        for train_idx, valid_idx in data.cv_splits:
            X_fit, X_hold = X.iloc[train_idx], X.iloc[valid_idx]
            y_fit, y_hold = data.y_train.iloc[train_idx], data.y_train.iloc[valid_idx]
            model = build_pipeline(clone(base_estimator), X_fit)
            model.fit(X_fit, y_fit)
            prob = model.predict_proba(X_hold)[:, 1]
            fold_f1.append(f1_score(y_hold, prob >= .5, zero_division=0))
            fold_pr.append(average_precision_score(y_hold, prob))
        fitted = build_pipeline(clone(base_estimator), X)
        fitted.fit(X, data.y_train)
        val_prob = fitted.predict_proba(X_val)[:, 1]
        rows.append({
            "Scenario": scenario, "Feature_Count": len(columns),
            "CV_F1_Mean": float(np.mean(fold_f1)), "CV_PR_AUC_Mean": float(np.mean(fold_pr)),
            "Validation_PR_AUC": average_precision_score(data.y_val, val_prob),
            "Validation_F1_at_0.50": f1_score(data.y_val, val_prob >= .5, zero_division=0),
            "Validation_Recall_at_0.50": recall_score(data.y_val, val_prob >= .5, zero_division=0),
        })
    table = pd.DataFrame(rows)
    table.to_csv(get_output_dir() / "feature_timing_sensitivity.csv", index=False)
    display(table.round(4))
    print("Interpretation: this is a model-sensitivity check, not evidence that timing-uncertain fields are safe for deployment.")
    return table
