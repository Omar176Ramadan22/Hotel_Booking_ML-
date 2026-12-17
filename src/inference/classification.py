"""Predict booking cancellation with the saved Optuna/grouped pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "classification_optuna"
GUEST_FIELDS = ("Adults", "Children", "Babies")


def predict_booking_file(booking_path, model_dir=None):
    directory = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    with (directory / "classification_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    with Path(booking_path).open(encoding="utf-8-sig") as file:
        booking = json.load(file)
    if not isinstance(booking, dict):
        raise ValueError("Booking JSON must be an object.")

    columns = metadata["feature_columns"]
    required = (set(columns) - {"total_guests"}) | set(GUEST_FIELDS)
    missing = sorted(required - booking.keys())
    if missing:
        raise ValueError(f"Missing booking fields: {', '.join(missing)}")

    guest_counts = pd.to_numeric(pd.Series({key: booking[key] for key in GUEST_FIELDS}), errors="raise")
    booking.update(guest_counts.to_dict())
    booking["total_guests"] = float(guest_counts.fillna(0).sum())
    inputs = pd.DataFrame([{column: booking[column] for column in columns}])
    pipeline = joblib.load(directory / "classification_pipeline.joblib")
    threshold = float(metadata["decision_threshold"])
    score = float(pipeline.predict_proba(inputs)[0, 1])
    prediction = int(score >= threshold)
    return json.dumps({
        "model": metadata["selected_model"],
        "threshold": threshold,
        "cancellation_score": score,
        "prediction": prediction,
        "label": metadata["labels"][str(prediction)],
    }, indent=2)
