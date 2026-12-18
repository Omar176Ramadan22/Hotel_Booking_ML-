"""
GUI-facing service for hotel booking clustering.

Connects the GUI to saved models and experiment outputs.
Does not duplicate model training or preprocessing logic.
"""

from pathlib import Path

import pandas as pd

from src.clustering.inference import (
    available_models,
    load_model,
    predict_booking,
    predict_all_models,
)
from src.clustering.cluster_names import get_cluster_name


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "models"


# ---------------------------------------------------------
# 1. Shared helper
# ---------------------------------------------------------

def _read_table(filename):
    """Load an experiment CSV file."""
    path = TABLES_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Results file not found: {path}. "
            "Run the relevant clustering experiment first."
        )

    return pd.read_csv(path)


# ---------------------------------------------------------
# 2. Available saved models
# ---------------------------------------------------------

def get_available_models(representation=None):
    """List models that are actually saved and available for prediction."""
    return available_models(
        representation=representation,
        models_dir=MODELS_DIR,
    )


# ---------------------------------------------------------
# 3. Experiment comparison results
# ---------------------------------------------------------

def get_clustering_comparison(representation=None):
    """Return final test metrics for reporting, not model selection."""
    results = _read_table("clustering_final_test_comparison.csv")

    if representation is not None:
        results = results[
            results["representation"] == representation
        ]

    return results.reset_index(drop=True)


def get_validation_comparison(representation=None):
    """Return selected configurations and their validation metrics."""
    results = _read_table(
        "clustering_selected_validation_comparison.csv"
    )

    if representation is not None:
        results = results[
            results["representation"] == representation
        ]

    return results.reset_index(drop=True)


def get_best_algorithms(representation=None):
    """Return the validation-selected algorithm for each representation."""
    results = _read_table(
        "clustering_best_algorithm_by_representation.csv"
    )

    if representation is not None:
        results = results[
            results["representation"] == representation
        ]

    return results.reset_index(drop=True)


# ---------------------------------------------------------
# 4. Cluster profiles
# ---------------------------------------------------------

def get_cluster_profiles(algorithm, representation="selected_4"):
    """Return cluster profiles with their descriptive names."""

    artifact_path = (
        MODELS_DIR / f"{algorithm}_{representation}.joblib"
    )

    profiles = []

    if artifact_path.exists():
        artifact = load_model(
            algorithm,
            representation,
            models_dir=MODELS_DIR,
        )
        profiles = artifact.get("cluster_profiles", [])

    if profiles:
        profile_df = pd.DataFrame(profiles)
    else:
        profile_path = (
            TABLES_DIR
            / f"{algorithm}_{representation}_cluster_profiles.csv"
        )

        if not profile_path.exists():
            raise FileNotFoundError(
                f"No profiles found for {algorithm}/{representation}."
            )

        profile_df = pd.read_csv(profile_path)

    if "Cluster" not in profile_df.columns:
        raise ValueError("Cluster column is missing from the profiles.")

    profile_df = profile_df.copy()
    profile_df["Cluster"] = pd.to_numeric(
        profile_df["Cluster"], errors="raise"
    ).astype(int)

    profile_df["Cluster_Name"] = profile_df["Cluster"].apply(
        lambda cluster_id: get_cluster_name(
            representation,
            algorithm,
            cluster_id,
        )
    )

    return profile_df.reset_index(drop=True)


# ---------------------------------------------------------
# 5. Existing test-set predictions
# ---------------------------------------------------------

def get_clustered_bookings(
    representation="selected_4",
    algorithm="all",
    limit=100,
    include_original=True,
):
    """Read previously generated test predictions from the CSV."""

    results = _read_table("clustering_test_predictions.csv")

    algorithms = (
        ["kmeans", "gmm", "agglomerative"]
        if algorithm == "all"
        else [algorithm]
    )

    valid_algorithms = {"kmeans", "gmm", "agglomerative"}

    if any(name not in valid_algorithms for name in algorithms):
        raise ValueError(f"Unknown algorithm: {algorithm}")

    prediction_columns = [
        f"{name}_cluster_{representation}"
        for name in algorithms
    ]

    missing = [
        column for column in prediction_columns
        if column not in results.columns
    ]

    if missing:
        raise ValueError(
            f"Prediction columns not found: {missing}"
        )

    if not include_original:
        results = results[prediction_columns].copy()
    else:
        results = results.copy()

    if limit is not None:
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be positive or None.")

        results = results.head(limit)

    return results.reset_index(drop=True)


# ---------------------------------------------------------
# 6. New booking prediction
# ---------------------------------------------------------

def predict_new_booking(
    booking,
    algorithm="all",
    representation="selected_4",
):
    """Predict one booking or a batch using saved model artifacts."""

    if algorithm == "all":
        return predict_all_models(
            booking,
            representation=representation,
            models_dir=MODELS_DIR,
        )

    return predict_booking(
        booking,
        algorithm=algorithm,
        representation=representation,
        models_dir=MODELS_DIR,
    )


# ---------------------------------------------------------
# 7. Dashboard summary
# ---------------------------------------------------------

def get_clustering_summary(representation=None):
    """Return the main data required by the clustering dashboard."""

    return {
        "available_models": get_available_models(representation),
        "test_comparison": get_clustering_comparison(representation),
        "validation_selection": get_validation_comparison(
            representation
        ),
        "best_algorithms": get_best_algorithms(representation),
    }
