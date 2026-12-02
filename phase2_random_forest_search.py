
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV, cross_validate

from src.data.training import prepare_training_data
from src.regression.models import get_pipeline


ROOT = Path(__file__).resolve().parent

RECIPE_PATH = (
    ROOT / "outputs" / "results"
    / "regression_random_forest_best_params.json"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "phase2_analysis"
    / "experiments" / "random_forest_search"
)

SCORING = {
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

SEARCH_SPACE = {
    "model__max_depth": [20, 30, 40],
    "model__min_samples_leaf": [2, 3, 4, 5],
    "model__max_features": ["sqrt", 0.7, 1.0],
    "model__n_estimators": randint(100, 201),
}


def json_safe(value):
    if isinstance(value, dict):
        return {
            key: json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.generic):
        return value.item()

    return value


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(RECIPE_PATH, "r", encoding="utf-8") as file:
        recipe = json.load(file)

    original_params = recipe["best_params"].copy()
    original_params["model__random_state"] = 42

    print("Preparing training data and grouped CV folds...")
    prep = prepare_training_data(ROOT / "config.yaml")

    print(f"Training rows: {len(prep.X_train)}")
    print(f"Search folds: {len(prep.tuning_cv)}")
    print(f"Comparison folds: {len(prep.baseline_cv)}")
    print("Search candidates: 15")
    print("Total search CV fits: 45")
    print("Held-out test data will not be used.")

    pipeline = get_pipeline(
        "random_forest",
        original_params,
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=SEARCH_SPACE,
        n_iter=15,
        scoring=SCORING,
        refit=False,
        cv=prep.tuning_cv,
        random_state=42,
        n_jobs=1,
        error_score="raise",
        return_train_score=True,
        verbose=2,
    )

    print("\nStarting the 3-fold randomized search...")
    search_start = perf_counter()

    search.fit(prep.X_train, prep.y_train)

    search_time = perf_counter() - search_start

    results = search.cv_results_

    # Select the candidate with the lowest mean validation RMSE.
    best_index = int(np.argmax(results["mean_test_rmse"]))
    best_params = results["params"][best_index]

    best_search_rmse = float(
        -results["mean_test_rmse"][best_index]
    )

    print("\nSearch completed.")
    print(f"Search time: {search_time:.2f} seconds")
    print(f"Best 3-fold RMSE: {best_search_rmse:.4f}")
    print("Selected parameters:")
    print(best_params)

    # Save all 15 trials.
    trial_rows = []

    for index, params in enumerate(results["params"]):
        trial_rows.append({
            "trial": index + 1,
            "params": json.dumps(json_safe(params)),
            "train_RMSE": -results["mean_train_rmse"][index],
            "validation_RMSE": -results["mean_test_rmse"][index],
            "validation_RMSE_std": results["std_test_rmse"][index],
            "train_MAE": -results["mean_train_mae"][index],
            "validation_MAE": -results["mean_test_mae"][index],
            "validation_R2": results["mean_test_r2"][index],
            "mean_fit_time_s": results["mean_fit_time"][index],
        })

    trials_df = pd.DataFrame(trial_rows).sort_values(
        "validation_RMSE"
    )

    trials_file = (
        OUTPUT_DIR / "random_forest_search_trials.csv"
    )
    trials_df.to_csv(trials_file, index=False)

    search_summary = {
        "model": "random_forest",
        "search_method": "RandomizedSearchCV",
        "candidates": 15,
        "search_cv_folds": len(prep.tuning_cv),
        "comparison_cv_folds": len(prep.baseline_cv),
        "optimization_metric": "RMSE",
        "search_time_seconds": search_time,
        "original_params": original_params,
        "selected_search_params": json_safe(best_params),
        "best_search_cv_rmse": best_search_rmse,
        "search_space": {
            "model__max_depth": [20, 30, 40],
            "model__min_samples_leaf": [2, 3, 4, 5],
            "model__max_features": ["sqrt", 0.7, 1.0],
            "model__n_estimators": [100, 200],
        },
    }

    with open(
        OUTPUT_DIR / "random_forest_search_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe(search_summary),
            file,
            indent=4,
        )

    # Compare original and selected candidate on the same
    # five grouped folds.
    selected_params = {
        **original_params,
        **best_params,
        "model__random_state": 42,
    }

    configurations = {
        "original_tuned": original_params,
        "new_search_candidate": selected_params,
    }

    comparison_rows = []
    comparison_summaries = {}

    print("\nStarting the five-fold comparison...")

    for config_name, params in configurations.items():
        print(f"\nEvaluating: {config_name}")

        model = get_pipeline(
            "random_forest",
            params,
        )

        cv_start = perf_counter()

        cv = cross_validate(
            model,
            prep.X_train,
            prep.y_train,
            cv=prep.baseline_cv,
            scoring=SCORING,
            return_train_score=True,
            error_score="raise",
            n_jobs=1,
        )

        elapsed = perf_counter() - cv_start

        for fold_index in range(len(prep.baseline_cv)):
            comparison_rows.append({
                "configuration": config_name,
                "fold": fold_index + 1,
                "train_MAE": -cv["train_mae"][fold_index],
                "train_RMSE": -cv["train_rmse"][fold_index],
                "train_R2": cv["train_r2"][fold_index],
                "validation_MAE": -cv["test_mae"][fold_index],
                "validation_RMSE": -cv["test_rmse"][fold_index],
                "validation_R2": cv["test_r2"][fold_index],
                "fit_time_s": cv["fit_time"][fold_index],
            })

        comparison_summaries[config_name] = {
            "fold_mean_metrics": {
                metric: float(np.mean(cv[metric]))
                for metric in (
                    "train_mae",
                    "train_rmse",
                    "train_r2",
                    "test_mae",
                    "test_rmse",
                    "test_r2",
                )
            },
            "fold_std_validation_rmse": float(
                np.std(-cv["test_rmse"], ddof=1)
            ),
            "total_comparison_time_seconds": elapsed,
        }

        print(
            "Mean validation RMSE: "
            f"{-cv['test_rmse'].mean():.4f}"
        )

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_file = (
        OUTPUT_DIR / "random_forest_comparison_folds.csv"
    )
    comparison_df.to_csv(comparison_file, index=False)

    with open(
        OUTPUT_DIR / "random_forest_comparison_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe(comparison_summaries),
            file,
            indent=4,
        )

    print("\nRandom Forest search and comparison completed.")
    print(f"All 15 trials: {trials_file}")
    print(f"Five-fold results: {comparison_file}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
