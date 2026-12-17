"""Optuna-tuned MLP, constrained to keep the Train-CV gap under 2%."""

from ...baseline.mlp.model import NAME, SCALE_ENCODED, make_model
from ..common import report, run_search

GAP_METRICS = ("Accuracy", "F1", "Precision", "Recall", "ROC_AUC")
GAP_TARGET = 0.02  # search target, leaves a margin under the 2% limit
N_TRIALS = 25


def suggest_parameters(trial):
    hidden_shape = trial.suggest_categorical("hidden_shape", ["8", "16", "32", "64"],)
    return {
        "model__hidden_layer_sizes": (int(hidden_shape),),
        "model__alpha":trial.suggest_float("alpha", 1e-4, 0.3, log=True),
        "model__batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        "model__learning_rate_init": trial.suggest_float(
            "learning_rate_init", 3e-4, 3e-3, log=True
        ),
        "model__learning_rate": trial.suggest_categorical("learning_rate", ["constant", "adaptive"]),
    }


def score_fold(train, valid):
    """Validation-fold F1, heavily penalized once any Train-CV gap passes the target."""
    gap = max(train[key] - valid[key] for key in GAP_METRICS)
    return valid["F1"] - 10 * max(0, gap - GAP_TARGET)


def train():
    return run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters,
                      score_fold=score_fold, n_trials=N_TRIALS)


if __name__ == "__main__":
    report(train())
