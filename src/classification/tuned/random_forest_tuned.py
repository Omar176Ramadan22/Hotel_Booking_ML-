"""Optuna-tuned Random Forest with a bounded tree budget."""

from ..baseline_models.random_forest import NAME, SCALE_ENCODED, make_model
from .common import report, run_search


def suggest_parameters(trial):
    return {
        "model__max_depth": trial.suggest_categorical("max_depth", [None, 10, 15, 20]),
        "model__min_samples_split": trial.suggest_categorical("min_samples_split", [2, 5, 10]),
        "model__min_samples_leaf": trial.suggest_categorical("min_samples_leaf", [1, 2, 4]),
        "model__max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5]),
        "model__class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def train():
    return run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters,
                      fixed_parameters={"n_estimators": 120})


if __name__ == "__main__":
    report(train())
