"""Load saved classification models and predict new bookings."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .preprocessing.input_validation import validate_frame


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "artifacts"

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "mlp",
    "stacking",
]

THRESHOLD = 0.50
LABELS = {
    0: "Not Canceled",
    1: "Canceled",
}


def available_models(models_dir=MODELS_DIR):
    """Return saved classification models."""
    directory = Path(models_dir)
    models = []

    for name in MODEL_NAMES:
        path = directory / f"{name}_model.joblib"
        if path.exists():
            models.append(
                {
                    "model": name,
                    "path": str(path),
                    "threshold": THRESHOLD,
                }
            )

    return models


def load_model(model_name="stacking", models_dir=MODELS_DIR):
    """Load one saved fitted classification pipeline."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")

    path = Path(models_dir) / f"{model_name}_model.joblib"

    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    return joblib.load(path)


def _to_frame(booking):
    if isinstance(booking, pd.DataFrame):
        frame = booking.copy()
    elif isinstance(booking, Mapping):
        frame = pd.DataFrame([dict(booking)])
    elif isinstance(booking, Sequence) and not isinstance(booking, (str, bytes)):
        frame = pd.DataFrame(booking)
    else:
        raise TypeError(
            "Booking must be a dictionary, list of dictionaries, or DataFrame."
        )

    return validate_frame(frame)


def _validate_model_columns(frame, model):
    input_step = getattr(model, "named_steps", {}).get("input")
    required = list(getattr(input_step, "features", []))

    missing = [
        column
        for column in required
        if column not in frame.columns and column != "total_guests"
    ]

    if missing:
        raise ValueError(
            "Missing required booking columns: " + ", ".join(missing)
        )

    return frame


def predict_booking(
    booking,
    model_name="stacking",
    models_dir=MODELS_DIR,
):
    """Predict one booking or a batch using one saved model."""
    model = load_model(model_name, models_dir)
    frame = _to_frame(booking)
    frame = _validate_model_columns(frame, model)

    probabilities = np.asarray(model.predict_proba(frame))[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    results = []

    for probability, prediction in zip(probabilities, predictions):
        results.append(
            {
                "model": model_name,
                "threshold": THRESHOLD,
                "cancellation_score": float(probability),
                "prediction": int(prediction),
                "label": LABELS[int(prediction)],
            }
        )

    return results[0] if len(results) == 1 else results


def predict_all_models(booking, models_dir=MODELS_DIR):
    """Predict the same booking using all available models."""
    results = {}

    for model_name in MODEL_NAMES:
        path = Path(models_dir) / f"{model_name}_model.joblib"

        if path.exists():
            results[model_name] = predict_booking(
                booking,
                model_name=model_name,
                models_dir=models_dir,
            )

    if not results:
        raise FileNotFoundError("No classification joblibs were found.")

    return results