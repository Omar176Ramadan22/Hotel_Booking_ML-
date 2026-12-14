"""Inference helper: winner by default, with an explicit saved-model override."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .preprocessing.preprocessing import engineer_features


def predict_cancellations(rows, model_name=None, artifact_dir=None):
    """Predict cancellation probabilities and labels for a DataFrame-like object.

    Pass ``model_name`` to override the validation-selected default. Each saved
    model retains its own validation-locked decision threshold.
    """
    if artifact_dir is None:
        candidates = sorted(
            path for path in Path("outputs").glob("classification_optuna_*/models")
            if (path.parent / "model_metadata.json").is_file()
        )
        if not candidates:
            raise FileNotFoundError("No saved model directory found; run classification.run_all first.")
        artifact_dir = candidates[-1]
    artifact_dir = Path(artifact_dir)
    metadata_path = artifact_dir.parent / "model_metadata.json"
    with metadata_path.open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    chosen = model_name or metadata["default_model"]
    if chosen not in metadata["thresholds"]:
        available = ", ".join(sorted(metadata["thresholds"]))
        raise ValueError(f"Unknown model {chosen!r}. Available models: {available}")
    filename = chosen.lower().replace(" ", "_") + ".joblib"
    artifact = joblib.load(artifact_dir / filename)
    try:
        from src.data.load import standardize_text
        rows = standardize_text(rows)
    except ImportError:
        rows = rows.copy()
        for column in rows.select_dtypes(include=["object", "string"]).columns:
            rows[column] = rows[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
    rows = engineer_features(rows)
    missing = sorted(set(artifact["feature_names"]) - set(rows.columns))
    if missing:
        raise ValueError(f"Input is missing required primary features: {missing}")
    X = rows.loc[:, artifact["feature_names"]]
    probability = artifact["model"].predict_proba(X)[:, 1]
    threshold = float(artifact["threshold"])
    return {
        "model": chosen,
        "threshold": threshold,
        "probability_cancel": probability,
        "predicted_is_canceled": (probability >= threshold).astype("int8"),
    }



def main():
    parser = argparse.ArgumentParser(description="Predict cancellation for one booking.")
    parser.add_argument("booking", type=Path, help="Path to a booking JSON object.")
    parser.add_argument("--model", help="Saved model name. Defaults to the validation winner.")
    parser.add_argument("--artifact-dir", type=Path, help="Path to the run's models directory.")
    args = parser.parse_args()

    try:
        booking = json.loads(args.booking.read_text(encoding="utf-8-sig"))
        if not isinstance(booking, dict) or not booking:
            raise ValueError("The booking JSON must contain one non-empty object.")
        result = predict_cancellations(
            pd.DataFrame([booking]), model_name=args.model, artifact_dir=args.artifact_dir
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    prediction = int(result["predicted_is_canceled"][0])
    print(json.dumps({
        "model": result["model"],
        "threshold": result["threshold"],
        "cancellation_score": float(result["probability_cancel"][0]),
        "predicted_is_canceled": prediction,
        "label": "Canceled" if prediction else "Not canceled",
    }, indent=2))


if __name__ == "__main__":
    main()
