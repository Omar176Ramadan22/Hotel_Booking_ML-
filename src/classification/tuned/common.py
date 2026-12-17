"""Shared Optuna objective and refit logic for tuned model families."""

import time

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from ..config import DECISION_THRESHOLD, N_TRIALS, RANDOM_STATE, RUN_OPTUNA_SEARCH, get_output_dir
from ..preprocessing.preprocessing import build_pipeline, get_data
from ..utils import display, metric_row


def run_search(name, model, scale_encoded, suggest_parameters, fixed_parameters=None, *,
               importance_fn=None, score_fold=None, n_trials=N_TRIALS):
    if not RUN_OPTUNA_SEARCH:
        raise RuntimeError("Optuna tuning is disabled in config.py")
    data = get_data()
    X, y = data.X_train_primary, data.y_train
    fixed_parameters = fixed_parameters or {}
    # Local cache: one baseline fit per training fold, reused across trials.
    rankings = {}

    def select_columns(key, features, target, cutoff):
        if importance_fn is None:
            return list(features.columns)
        if key not in rankings:
            rankings[key] = importance_fn(features, target)
        scores = rankings[key].reindex(features.columns, fill_value=0)
        return scores.index[scores >= cutoff].tolist() or [scores.idxmax()]

    def objective(trial):
        parameters = {**fixed_parameters, **suggest_parameters(trial)}
        estimator_parameters = {
            key.removeprefix("model__"): value for key, value in parameters.items()
        }
        trial.set_user_attr("estimator_parameters", estimator_parameters)
        cutoff = trial.suggest_float("importance_threshold", 0.0, 0.02) if importance_fn else 0.0
        fold_scores = []
        fold_f1 = []
        fold_train_f1 = []
        for fold_number, (train_idx, valid_idx) in enumerate(data.cv_splits):
            X_fold_train, X_fold_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_fold_train, y_fold_valid = y.iloc[train_idx], y.iloc[valid_idx]
            columns = select_columns(fold_number, X_fold_train, y_fold_train, cutoff)
            if importance_fn:
                trial.set_user_attr(f"features_fold_{fold_number}", columns)
            estimator = clone(model).set_params(**estimator_parameters)
            pipeline = build_pipeline(estimator, X_fold_train[columns], scale_encoded=scale_encoded)
            pipeline.fit(X_fold_train, y_fold_train)
            if score_fold:
                train_prob = pipeline.predict_proba(X_fold_train)[:, 1]
                valid_prob = pipeline.predict_proba(X_fold_valid)[:, 1]
                train_prediction = train_prob >= DECISION_THRESHOLD
                valid_prediction = valid_prob >= DECISION_THRESHOLD
                train_metrics = metric_row(y_fold_train, train_prob, DECISION_THRESHOLD)
                valid_metrics = metric_row(y_fold_valid, valid_prob, DECISION_THRESHOLD)
                fold_scores.append(score_fold(train_metrics, valid_metrics))
                trial.set_user_attr(f"cv_metrics_{fold_number}", valid_metrics)
            else:
                train_prediction = pipeline.predict(X_fold_train)
                valid_prediction = pipeline.predict(X_fold_valid)
            fold_train_f1.append(f1_score(y_fold_train, train_prediction, zero_division=0))
            fold_f1.append(f1_score(y_fold_valid, valid_prediction, zero_division=0))
            trial.report(float(np.mean(fold_scores or fold_f1)), step=fold_number)
            if trial.should_prune():
                trial.set_user_attr("fold_f1", fold_f1)
                trial.set_user_attr("fold_train_f1", fold_train_f1)
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_f1", fold_f1)
        trial.set_user_attr("fold_train_f1", fold_train_f1)
        return float(np.mean(fold_scores or fold_f1))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    started = time.perf_counter()
    if importance_fn:
        # Reference trial keeps all features. Optuna still samples every model parameter.
        study.enqueue_trial({"importance_threshold": 0.0})
    study.optimize(
        objective, n_trials=n_trials, n_jobs=1,
        show_progress_bar=False, gc_after_trial=True,
    )
    tuning_seconds = time.perf_counter() - started
    best_trial = study.best_trial
    best_model_parameters = best_trial.user_attrs["estimator_parameters"]
    best_estimator = clone(model).set_params(**best_model_parameters)
    # ColumnTransformer selects these columns and drops the rest. Fit on the
    # full frame so saved models keep the standard input schema.
    cutoff = best_trial.params.get("importance_threshold", 0.0)
    selected = select_columns("full", X, y, cutoff)
    pipeline = build_pipeline(best_estimator, X[selected], scale_encoded=scale_encoded)
    refit_started = time.perf_counter()
    pipeline.fit(X, y)
    refit_seconds = time.perf_counter() - refit_started

    best_fold_f1 = best_trial.user_attrs.get("fold_f1", [])
    best_fold_train_f1 = best_trial.user_attrs.get("fold_train_f1", [])
    best_train_f1 = float(np.mean(best_fold_train_f1)) if best_fold_train_f1 else np.nan
    best_cv_f1 = float(np.mean(best_fold_f1)) if best_fold_f1 else float(study.best_value)
    cv_row = {
        "Model": f"Tuned {name}",
        "Best_CV_F1": best_cv_f1,
        "CV_F1_Std": float(np.std(best_fold_f1, ddof=1)) if len(best_fold_f1) > 1 else 0.0,
        "Train_F1_Mean": best_train_f1,
        "Train_CV_Gap": best_train_f1 - best_cv_f1 if np.isfinite(best_train_f1) else np.nan,
        "Tuning_Seconds": tuning_seconds,
        "Refit_Seconds": refit_seconds,
        "N_Trials": n_trials,
        "Best_Params": best_model_parameters,
    }
    if importance_fn:
        cv_row["Importance_Threshold"] = cutoff
        print("Importance threshold:", cutoff)
        cv_row["Selected_Features"] = selected
        cv_row["Dropped_Features"] = [c for c in X.columns if c not in selected]
        cv_row["Optuna_Score"] = study.best_value
        print("Selected features:", selected)
        print("Dropped features:", cv_row["Dropped_Features"])
    validation_probability = pipeline.predict_proba(data.X_val_primary)[:, 1]
    validation_row = {
        "Model": f"Tuned {name}",
        **metric_row(data.y_val, validation_probability, DECISION_THRESHOLD if score_fold else 0.5),
    }
    trials = study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs"))
    trials.to_csv(get_output_dir() / f"optuna_trials_{name.lower().replace(' ', '_')}.csv", index=False)
    print(name, "selected trial CV F1:", round(best_cv_f1, 4),
          "| elapsed seconds:", round(tuning_seconds, 1))
    return {
        "baseline_importance": rankings.get("full"),
        "name": f"Tuned {name}",
        "study": study,
        "model": pipeline,
        "cv_row": cv_row,
        "val_row": validation_row,
        "val_probability": validation_probability,
        "fit_seconds": refit_seconds,
        "trials": trials,
    }


def report(result):
    display(pd.DataFrame([result["cv_row"]]).round(4))
    display(pd.DataFrame([result["val_row"]]).round(4))
