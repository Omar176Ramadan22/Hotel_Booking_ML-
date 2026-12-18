"""Regression prediction and recorded results for the application."""

import warnings
from pathlib import Path

import pandas as pd

from src.inference.predict import EXAMPLE_BOOKING, predict_bookings

RESULTS_PATH = Path("outputs/tables/regression_model_comparison.csv")
METRICS = ("cv_rmse_mean", "cv_mae_mean", "cv_r2_mean", "test_rmse")


def load_results():
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(f"Missing recorded model comparison: {RESULTS_PATH}")
    results = pd.read_csv(RESULTS_PATH, float_precision="round_trip")
    required = {"model_id", "model", "version", "SELECTED", *METRICS}
    if not required <= set(results.columns):
        raise ValueError("The recorded comparison is missing required columns.")
    results["SELECTED"] = results["SELECTED"].astype(str).str.lower().eq("true")
    if results["SELECTED"].sum() != 1 or results["model_id"].duplicated().any():
        raise ValueError("The comparison must have unique model IDs and one selected model.")
    return results


def predict_regression(bookings, model_id=None):
    results = load_results()
    chosen = results.loc[results["SELECTED"] if model_id is None else results["model_id"].eq(model_id)]
    if len(chosen) != 1:
        raise ValueError(f"Unknown regression model version: {model_id}")
    row = chosen.iloc[0]
    # Reuse the existing validation and fitted-pipeline prediction path.
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", UserWarning)
        values = predict_bookings(bookings, model_id=row["model_id"])
    return {
        "model": row["model"],
        "version": row["version"],
        "model_id": row["model_id"],
        "predictions": [{"ADR": float(value)} for value in values],
        "recorded_metrics": {
            key: None if pd.isna(row[key]) else float(row[key]) for key in METRICS
        },
        "warnings": [str(notice.message) for notice in notices],
    }
