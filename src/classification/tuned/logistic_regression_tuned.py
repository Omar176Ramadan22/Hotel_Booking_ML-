"""Optuna-tuned Logistic Regression."""

import numpy as np

from ..baseline_models.logistic_regression import NAME, SCALE_ENCODED, make_model
from .common import report, run_search


def suggest_parameters(trial):
    return {
        "model__C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "model__class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def train():
    return run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters)


if __name__ == "__main__":
    report(train())
