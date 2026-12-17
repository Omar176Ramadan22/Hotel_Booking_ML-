"""Predict booking cancellation with the saved Optuna/grouped pipeline."""

import json
from pathlib import Path

import joblib
import pandas as pd


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
GUEST_FIELDS = ("Adults", "Children", "Babies")


def predict_booking_file(booking_path, model_dir=None, model_name="stacking"):
    directory = Path(model_dir) if model_dir else DEFAULT_ARTIFACT_DIR
    metadata_path = directory / "classification_metadata.json"
    metadata = None
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
    with Path(booking_path).open(encoding="utf-8-sig") as file:
        booking = json.load(file)
    if not isinstance(booking, dict):
        raise ValueError("Booking JSON must be an object.")

    guest_counts = pd.to_numeric(pd.Series({key: booking[key] for key in GUEST_FIELDS}), errors="raise")
    booking.update(guest_counts.to_dict())
    booking["total_guests"] = float(guest_counts.fillna(0).sum())
    if metadata is not None:
        columns = metadata["feature_columns"]
        required = (set(columns) - {"total_guests"}) | set(GUEST_FIELDS)
        missing = sorted(required - booking.keys())
        if missing:
            raise ValueError(f"Missing booking fields: {', '.join(missing)}")
        inputs = pd.DataFrame([{column: booking[column] for column in columns}])
        pipeline = joblib.load(directory / "classification_pipeline.joblib")
        threshold = float(metadata["decision_threshold"])
        selected_model = metadata["selected_model"]
        labels = metadata["labels"]
    else:
        inputs = pd.DataFrame([booking])
        pipeline = joblib.load(directory / f"{model_name}_model.joblib")
        threshold = 0.50
        selected_model = model_name
        labels = {"0": "Not Canceled", "1": "Canceled"}
    score = float(pipeline.predict_proba(inputs)[0, 1])
    prediction = int(score >= threshold)
    return json.dumps({
        "model": selected_model,
        "threshold": threshold,
        "cancellation_score": score,
        "prediction": prediction,
        "label": labels[str(prediction)],
    }, indent=2)
