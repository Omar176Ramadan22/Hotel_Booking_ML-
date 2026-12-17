import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import cross_validate

from src.data.rules import write_training_limits
from src.data.training import prepare_training_data
from src.features.columns import feature_columns
from src.regression.artifacts import write_metadata
from src.regression.models import get_pipeline
from src.regression.phase2_refit import selected_parameters


OUTPUT = Path("outputs/experiments/optuna_xgboost_gap")
ARTIFACT = Path("artifacts/experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib")
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
SEARCH_SPACE = {"model__max_depth": "integer 2 to 8",
                "model__min_child_weight": "log-scaled integer 5 to 100",
                "model__reg_lambda": "loguniform 1 to 100",
                "model__reg_alpha": "choices 0, 0.1, 1, 10",
                "model__n_estimators": "choices 100, 200, 300, 400, 500"}


def mean_gap(training, validation):
    return float(np.maximum(0, np.asarray(validation) - np.asarray(training)).mean())


def assess(prep, parameters):
    scores = cross_validate(get_pipeline("xgboost", parameters), prep.X_train, prep.y_train,
                            cv=prep.baseline_cv, scoring=SCORING, return_train_score=True,
                            n_jobs=1, error_score="raise")
    training, validation = -scores["train_rmse"], -scores["test_rmse"]
    summary = {"train_rmse": float(training.mean()), "cv_rmse": float(validation.mean()),
               "cv_rmse_std": float(validation.std(ddof=1)),
               "cv_mae": float(-scores["test_mae"].mean()), "cv_r2": float(scores["test_r2"].mean()),
               "gap": mean_gap(training, validation)}
    folds = [{"fold": i + 1, "train_rmse": float(training[i]), "validation_rmse": float(validation[i]),
              "gap": float(max(0, validation[i] - training[i])),
              "validation_mae": float(-scores["test_mae"][i]), "validation_r2": float(scores["test_r2"][i])}
             for i in range(len(validation))]
    return summary, folds


def suggest_parameters(trial, original):
    return {**original,
            "model__max_depth": trial.suggest_int("model__max_depth", 2, 8),
            "model__min_child_weight": trial.suggest_int("model__min_child_weight", 5, 100, log=True),
            "model__reg_lambda": trial.suggest_float("model__reg_lambda", 1, 100, log=True),
            "model__reg_alpha": trial.suggest_categorical("model__reg_alpha", [0., .1, 1., 10.]),
            "model__n_estimators": trial.suggest_int("model__n_estimators", 100, 500, step=100)}


def select_feasible(rows, threshold):
    feasible = [row for row in rows if row["gap"] <= threshold]
    return min(feasible, key=lambda row: (row["cv_rmse"], row["cv_mae"], row["gap"])) if feasible else None


def run(prep, original, output_dir=OUTPUT, artifact=ARTIFACT, threshold=1., n_trials=15):
    output_dir, artifact = Path(output_dir), Path(artifact)
    if threshold <= 0 or not np.isfinite(threshold) or not 1 <= n_trials <= 15:
        raise ValueError("Use a finite positive gap threshold and a budget of 1 to 15 trials.")
    if output_dir.exists() or any(path.exists() for path in (
            artifact, artifact.with_suffix(".bounds.json"), Path(str(artifact) + ".meta.json"))):
        raise FileExistsError("Optuna outputs or candidate already exist; no files overwritten.")
    if len(prep.baseline_cv) != 5:
        raise ValueError("Expected the frozen five grouped training folds.")
    output_dir.mkdir(parents=True)
    membership = pd.DataFrame({"training_row_index": prep.X_train.index, "fold": 0})
    for fold, (_, validation) in enumerate(prep.baseline_cv, 1):
        membership.loc[validation, "fold"] = fold
    membership.to_csv(output_dir / "fold_membership.csv", index=False)
    protocol = {"seed": 42, "training_rows": len(prep.X_train), "folds": 5,
                "gap_threshold": threshold, "gap_definition": "mean(max(0, validation RMSE - fitting RMSE)) across folds",
                "trial_budget": n_trials, "search_space": SEARCH_SPACE, "original_params": original,
                "selection": "minimum CV RMSE among trials with mean gap <= threshold; ties by MAE then gap",
                "scope": "training-only development after prior historical holdout inspection; not independent validation",
                "optuna_version": optuna.__version__, "holdout_accessed": False,
                "training_membership_sha256": hashlib.sha256(prep.X_train.index.to_numpy(dtype=np.int64).tobytes()).hexdigest()}
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    baseline, baseline_folds = assess(prep, original)
    (output_dir / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
    all_folds = [{"configuration": "current_phase2", **row} for row in baseline_folds]
    pd.DataFrame(all_folds).to_csv(output_dir / "fold_results.csv", index=False)
    print("Current Phase 2:", json.dumps(baseline), flush=True)
    rows = []
    if baseline["gap"] <= threshold:
        decision = {"status": "search_not_needed", "baseline": baseline, "selected_params": original}
    else:
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=5))
        # These fixed anchors cover conservative capacities before the adaptive proposals.
        for depth, weight, penalty, alpha, trees in [(3, 40, 20., 1., 200), (6, 80, 20., 1., 200), (4, 20, 10., .1, 400)]:
            study.enqueue_trial({"model__max_depth": depth, "model__min_child_weight": weight,
                                 "model__reg_lambda": penalty, "model__reg_alpha": alpha,
                                 "model__n_estimators": trees})

        def objective(trial):
            parameters = suggest_parameters(trial, original)
            metrics, folds = assess(prep, parameters)
            # Optuna treats a positive constraint as infeasible; it does not change the RMSE metric.
            trial.set_constraint("mean_gap", metrics["gap"] - threshold)
            row = {"trial": trial.number, **metrics, "feasible": metrics["gap"] <= threshold,
                   "parameters": parameters}
            trial.set_user_attr("metrics", metrics)
            trial.set_user_attr("effective_parameters", parameters)
            rows.append(row)
            all_folds.extend({"configuration": f"trial_{trial.number}", **fold} for fold in folds)
            pd.DataFrame(all_folds).to_csv(output_dir / "fold_results.csv", index=False)
            pd.DataFrame([{**r, "parameters": json.dumps(r["parameters"])} for r in rows]).to_csv(
                output_dir / "trials.csv", index=False)
            print(json.dumps(row), flush=True)
            return metrics["cv_rmse"]

        study.optimize(objective, n_trials=n_trials, n_jobs=1)
        selected = select_feasible(rows, threshold)
        decision = {"status": "feasible_candidate" if selected else "no_feasible_trial",
                    "baseline": baseline, "completed_trials": len(rows),
                    "feasible_trials": sum(row["feasible"] for row in rows), "selected": selected,
                    "lowest_cv_trial": min(rows, key=lambda row: row["cv_rmse"]),
                    "smallest_gap_trial": min(rows, key=lambda row: row["gap"])}
        if selected is not None:
            pipeline = get_pipeline("xgboost", selected["parameters"])
            pipeline.fit(prep.X_train, prep.y_train)
            artifact.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, artifact)
            write_training_limits(artifact, prep.X_train, feature_columns("regression")[0])
            write_metadata(artifact, "xgboost", "optuna_gap_experiment", pipeline, 42, len(prep.X_train))
            metadata_path = Path(str(artifact) + ".meta.json")
            metadata = json.loads(metadata_path.read_text())
            metadata.update(selected_params=selected["parameters"], experimental=True,
                            gap_threshold=threshold, development_cv=selected["cv_rmse"],
                            training_membership_sha256=protocol["training_membership_sha256"],
                            independent_validation=False, optuna_version=optuna.__version__)
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    decision.update(production_replaced=False, holdout_evaluated=False,
                    limitation="Meeting the chosen gap policy is not proof of no overfitting or good future generalization")
    (output_dir / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")
    print("Decision:", json.dumps(decision), flush=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description="Training-only gap-gated Optuna review of XGBoost")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--gap-threshold", type=float, default=1.)
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    original, _ = selected_parameters("xgboost")
    prep = prepare_training_data()
    reference = pd.read_csv("outputs/phase2_analysis/experiments/ridge_search/ridge_fold_membership.csv").set_index("training_row_index")
    if len(reference) != len(prep.X_train) or set(reference.index) != set(prep.X_train.index):
        raise ValueError("Original training membership changed.")
    for fold, (fitting, validation) in enumerate(prep.baseline_cv, 1):
        if (not set(prep.groups_train.iloc[fitting]).isdisjoint(prep.groups_train.iloc[validation])
                or not (reference.loc[prep.X_train.index[validation], "fold"] == fold).all()):
            raise ValueError("Frozen grouped folds changed.")
    run(prep, original, args.output_dir, args.artifact, args.gap_threshold, args.trials)


if __name__ == "__main__":
    main()
