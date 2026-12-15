"""Optuna-tuned XGBoost."""

from ..baseline_models.xgboost_model import NAME, SCALE_ENCODED, make_model
from .common import report, run_search


def suggest_parameters(trial):
    return {
        "model__n_estimators": trial.suggest_categorical("n_estimators", [100, 200, 300]),
        "model__max_depth": trial.suggest_int("max_depth", 2, 6),
        "model__learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "model__min_child_weight": trial.suggest_categorical("min_child_weight", [1, 3, 5, 10]),
        "model__subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "model__reg_lambda": trial.suggest_categorical("reg_lambda", [1.0, 5.0, 10.0]),
        "model__reg_alpha": trial.suggest_categorical("reg_alpha", [0.0, 0.1, 1.0]),
    }


def train():
    return run_search(NAME, make_model(), SCALE_ENCODED, suggest_parameters)


if __name__ == "__main__":
    report(train())
