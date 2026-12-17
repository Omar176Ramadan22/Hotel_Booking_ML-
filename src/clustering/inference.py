"""El file da by7amel el models el mahfoza w by3mel prediction le bookings gedeeda.

El GUI hayesta5dem el functions de badal ma ye3eed preprocessing aw prediction logic.
"""

from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn
import warnings

from src.clustering.models import agglomerative_predict
from src.clustering.cluster_names import get_cluster_name

MODELS_DIR = Path("outputs/models")
MODEL_NAMES = ["kmeans", "gmm", "agglomerative"]


# Bengeeb list bel models el mahfoza w el representations elly 3andena.
def available_models(representation=None, models_dir=MODELS_DIR):
    """Benetla3 asamy el models el mawgooda w el representations beta3etha men 8eir ma ne7amelhom."""
    found = []
    models_dir = Path(models_dir)

    for algorithm in MODEL_NAMES:
        for path in sorted(models_dir.glob(f"{algorithm}_*.joblib")):
            saved_representation = path.stem[len(algorithm) + 1:]
            if representation is None or saved_representation == representation:
                found.append({
                    "algorithm": algorithm,
                    "representation": saved_representation,
                    "path": str(path),
                })

    return found


# Ben7amel el model artifact w bet2aked en el file kamel w version el library monaseb.
def load_model(algorithm, representation="selected_4", models_dir=MODELS_DIR):
    """Ben7amel model wa7ed m3ah el preprocessor elly et3amal fit 3aleeh abl keda."""
    if algorithm not in MODEL_NAMES:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. Choose from {MODEL_NAMES}."
        )

    path = Path(models_dir) / f"{algorithm}_{representation}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Saved model not found: {path}. Run the selected experiment stage first."
        )

    artifact = joblib.load(path)

    saved_version = artifact.get("sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        warnings.warn(
            f"This model was saved with scikit-learn {saved_version}, "
            f"but the current environment uses {sklearn.__version__}. "
            "Use matching versions for reliable model loading.",
            RuntimeWarning,
        )

    required = {"algorithm", "representation", "features", "preprocessor", "model"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"Model artifact is incomplete. Missing keys: {sorted(missing)}")

    return artifact


# Benraage3 el booking input, bet2aked en el features mawgooda, w betratteb el columns.
def _make_input_frame(booking, features):
    """Benraage3 inputs w benratteb el columns zay tartib el model."""
    if isinstance(booking, pd.DataFrame):
        frame = booking.copy()
    elif isinstance(booking, Mapping):
        frame = pd.DataFrame([dict(booking)])
    else:
        raise TypeError("booking must be a dictionary or pandas DataFrame.")

    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(
            "Missing model input features: " + ", ".join(missing)
        )

    frame = frame.loc[:, features].copy()

    for column in frame.select_dtypes(include=[np.number]).columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Feature '{column}' contains missing or invalid numeric values.")

    if frame.isna().any().any():
        bad_columns = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Missing values in input features: {bad_columns}")

    return frame


# Bengahhez el booking b nafs preprocessing w benetlob prediction men model wa7ed.
def predict_booking(
    booking,
    algorithm,
    representation="selected_4",
    models_dir=MODELS_DIR,
):
    """Benetla3 cluster prediction le booking wa7ed aw aktar b model mahfoz.

    Lazem el input ye7tawy 3ala nafs features el mawgooda fel artifact.
    Fel selected_4 el columns homa LeadTime, TotalNights, TotalGuests w ADR.
    """
    artifact = load_model(algorithm, representation, models_dir)
    frame = _make_input_frame(booking, artifact["features"])

    # Benesta5dem nafs el preprocessor elly et3emeloh fit waqt el training; mesh ben3mel fit gedeed.
    X_new = artifact["preprocessor"].transform(frame)
    model = artifact["model"]

    if algorithm == "agglomerative":
        labels = agglomerative_predict(model, X_new)
    else:
        labels = model.predict(X_new)

    results = []
    profiles = artifact.get("cluster_profiles", [])

    # Law el artifact el adeem mafihosh cluster profiles, ben7awel ne2ra el CSV elly experiments.py 3amlo.
    if not profiles:
        profile_path = (
            Path("outputs/tables")
            / f"{algorithm}_{representation}_cluster_profiles.csv"
        )
        if profile_path.exists():
            profiles = pd.read_csv(profile_path).to_dict(orient="records")

    profile_by_cluster = {
        int(row["Cluster"]): row
        for row in profiles
        if "Cluster" in row
    }

    probabilities = None
    if algorithm == "gmm":
        probabilities = model.predict_proba(X_new)

    for i, label in enumerate(labels):
        item = {
            "algorithm": algorithm,
            "representation": representation,
            "cluster": int(label),
            "cluster_name": get_cluster_name(
                representation,
                algorithm,
                int(label),
            ),
            "cluster_profile": profile_by_cluster.get(int(label)),
        }
        if probabilities is not None:
            item["cluster_probabilities"] = {
                int(cluster_id): float(probability)
                for cluster_id, probability in enumerate(probabilities[i])
            }
        results.append(item)

    return results[0] if len(results) == 1 else results


# Ben3mel prediction bel models elly mahfoza le nafs booking.
def predict_all_models(booking, representation="selected_4", models_dir=MODELS_DIR):
    """Beneshaghel kol models elly et7afzet le nafs el representation w benetla3 predictions beta3ethom."""
    predictions = {}
    for algorithm in MODEL_NAMES:
        path = Path(models_dir) / f"{algorithm}_{representation}.joblib"
        if path.exists():
            predictions[algorithm] = predict_booking(
                booking,
                algorithm,
                representation,
                models_dir,
            )
    if not predictions:
        raise FileNotFoundError(
            f"No saved models found for representation '{representation}'."
        )
    return predictions
