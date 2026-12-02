import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.training import prepare_training_data
from src.regression.models import get_pipeline
from src.evaluation.metrics import regression_scores


ROOT = Path(__file__).resolve().parent

RECIPES_DIR = ROOT / "outputs" / "results"
OUTPUT_DIR = (
    ROOT / "outputs"
    / "phase2_analysis"
    / "experiments"
    / "regularization"
)

EXPERIMENTS = {
    "xgboost": {
        "recipe": "regression_xgboost_best_params.json",
        "changed_parameter": "model__max_depth",
        "new_value": 6,
    },
    "random_forest": {
        "recipe": "regression_random_forest_best_params.json",
        "changed_parameter": "model__min_samples_leaf",
        "new_value": 4,
    },
}


def run_experiment(model_name, settings, X, y, folds):
    recipe_path = RECIPES_DIR / settings["recipe"]

    with open(recipe_path, "r", encoding="utf-8") as file:
        recipe = json.load(file)

    params = recipe["best_params"].copy()
    params["model__random_state"] = 42

    original_value = params[settings["changed_parameter"]]
    params[settings["changed_parameter"]] = settings["new_value"]

    print(f"\n{'=' * 55}")
    print(f"Model: {model_name}")
    print(f"Changed parameter: {settings['changed_parameter']}")
    print(f"Original value: {original_value}")
    print(f"Experiment value: {settings['new_value']}")
    print(f"{'=' * 55}")

    fold_results = []
    all_actual = []
    all_predictions = []

    for fold_number, (train_indices, val_indices) in enumerate(folds, start=1):
        X_train = X.iloc[train_indices]
        X_val = X.iloc[val_indices]
        y_train = y.iloc[train_indices]
        y_val = y.iloc[val_indices]

        model = get_pipeline(model_name, params=params)
        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_scores = regression_scores(y_train, train_predictions)
        val_scores = regression_scores(y_val, val_predictions)

        fold_results.append({
            "model": model_name,
            "fold": fold_number,
            "train_MAE": train_scores["MAE"],
            "train_RMSE": train_scores["RMSE"],
            "train_R2": train_scores["R2"],
            "validation_MAE": val_scores["MAE"],
            "validation_RMSE": val_scores["RMSE"],
            "validation_R2": val_scores["R2"],
        })

        all_actual.extend(y_val.tolist())
        all_predictions.extend(val_predictions.tolist())

        print(
            f"Fold {fold_number}: "
            f"Train RMSE = {train_scores['RMSE']:.4f}, "
            f"Validation RMSE = {val_scores['RMSE']:.4f}"
        )

    fold_df = pd.DataFrame(fold_results)

    fold_file = OUTPUT_DIR / f"{model_name}_fold_results.csv"
    fold_df.to_csv(fold_file, index=False)

    metric_columns = [
        "train_MAE", "train_RMSE", "train_R2",
        "validation_MAE", "validation_RMSE", "validation_R2",
    ]

    summary = {
        "model": model_name,
        "changed_parameter": settings["changed_parameter"],
        "original_value": original_value,
        "experiment_value": settings["new_value"],
        "parameters": params,
        "number_of_folds": len(folds),
        "fold_mean_metrics": {
            column: float(fold_df[column].mean())
            for column in metric_columns
        },
        "fold_std_metrics": {
            column: float(fold_df[column].std())
            for column in metric_columns
        },
        "pooled_validation_metrics": regression_scores(
            all_actual, all_predictions
        ),
    }

    summary_file = OUTPUT_DIR / f"{model_name}_summary.json"
    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(f"\nMean validation RMSE: {fold_df['validation_RMSE'].mean():.4f}")
    print(f"Mean training RMSE: {fold_df['train_RMSE'].mean():.4f}")
    print(f"Saved fold results: {fold_file}")
    print(f"Saved summary: {summary_file}")

    return fold_df, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Preparing the original training data and five grouped CV folds...")
    prep = prepare_training_data(ROOT / "config.yaml")

    X = prep.X_train
    y = prep.y_train
    folds = prep.baseline_cv

    print(f"Training rows: {len(X)}")
    print(f"Number of CV folds: {len(folds)}")
    print("No held-out test data will be used.")

    all_fold_results = []

    for model_name, settings in EXPERIMENTS.items():
        fold_df, _ = run_experiment(
            model_name, settings, X, y, folds
        )
        all_fold_results.append(fold_df)

    combined = pd.concat(all_fold_results, ignore_index=True)
    combined_file = OUTPUT_DIR / "all_experiment_fold_results.csv"
    combined.to_csv(combined_file, index=False)

    print("\nBoth experiments completed.")
    print(f"Combined results saved to: {combined_file}")


if __name__ == "__main__":
    main()
