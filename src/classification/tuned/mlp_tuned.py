"""Optuna-tuned MLP with scaled encoded inputs and early stopping."""

from ..baseline_models.mlp import NAME, SCALE_ENCODED, make_model
from .common import report, run_search


def suggest_parameters(trial):
    hidden_shape = trial.suggest_categorical("hidden_shape", ["64", "128", "64_32"])
    return {
        "model__hidden_layer_sizes": {"64": (64,), "128": (128,), "64_32": (64, 32)}[hidden_shape],
        "model__alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True),
        "model__batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        "model__learning_rate_init": trial.suggest_float(
            "learning_rate_init", 5e-4, 5e-3, log=True
        ),
        "model__learning_rate": trial.suggest_categorical("learning_rate", ["constant", "adaptive"]),
    }


def train():
    return run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters)


if __name__ == "__main__":
    report(train())
