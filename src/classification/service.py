"""GUI-facing service for real-time classification prediction."""

from .inference import (
    MODELS_DIR,
    THRESHOLD,
    available_models,
    predict_all_models,
    predict_booking,
)


def get_available_models():
    """Return saved models available to the GUI."""
    return available_models(MODELS_DIR)


def predict_new_booking(booking, algorithm="all"):
    """Predict one booking using one model or all models."""
    if algorithm == "all":
        return predict_all_models(
            booking,
            models_dir=MODELS_DIR,
        )

    return predict_booking(
        booking,
        model_name=algorithm,
        models_dir=MODELS_DIR,
    )


def get_classification_summary():
    """Return basic information for the GUI."""
    return {
        "available_models": get_available_models(),
        "default_model": "stacking",
        "threshold": THRESHOLD,
    }