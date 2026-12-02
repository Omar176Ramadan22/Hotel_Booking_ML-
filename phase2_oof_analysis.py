
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.data.training import prepare_training_data
from src.regression.models import get_pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# Project folder
ROOT = Path(__file__).resolve().parent

# New output folder (does not overwrite existing results)
OUTPUT_DIR = ROOT / "outputs" / "phase2_analysis"

# Random seed used by the original project
RANDOM_SEED = 42

# Saved tuning recipes for our two models
MODEL_RECIPES = {
    "xgboost": ROOT / "outputs" / "results" / "regression_xgboost_best_params.json",
    "random_forest": ROOT / "outputs" / "results" / "regression_random_forest_best_params.json",
}


def load_model_parameters(model_name):
    """
    Load the saved best parameters for one model.
    """
    recipe_path = MODEL_RECIPES[model_name]

    with recipe_path.open("r", encoding="utf-8") as file:
        recipe = json.load(file)

    return recipe["best_params"]


def calculate_scores(actual, predicted):
    """
    Calculate regression performance metrics.
    """
    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted),
    }


def generate_oof_predictions(model_name, prep):
    """
    Generate out-of-fold predictions using the project's existing CV folds.
    """
    X = prep.X_train
    y = prep.y_train

    # Load the saved tuned parameters.
    parameters = load_model_parameters(model_name)

    # Use the same random seed as the original project.
    parameters["model__random_state"] = RANDOM_SEED

    all_predictions = []
    fold_scores = []

    # Keep useful booking details for later segment analysis.
    segment_columns = [
        "ArrivalDateMonth",
        "ReservedRoomType",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "LeadTime",
    ]

    # Use the exact five folds created by the project.
    for fold_number, (train_idx, valid_idx) in enumerate(
        prep.baseline_cv, start=1
    ):
        print(f"{model_name}: fitting fold {fold_number}/5...")

        # Build a fresh pipeline for this fold.
        pipeline = get_pipeline(model_name, parameters)

        # Train only on this fold's training rows.
        pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
        )

        # Predict rows that were not used for fitting.
        predicted = pipeline.predict(X.iloc[valid_idx])
        actual = y.iloc[valid_idx].to_numpy()

        # Store predictions and selected original booking details.
        fold_predictions = X.iloc[valid_idx][segment_columns].copy()

        fold_predictions.insert(
            0, "training_row_index", X.index[valid_idx]
        )

        fold_predictions["model"] = model_name
        fold_predictions["fold"] = fold_number
        fold_predictions["actual_ADR"] = actual
        fold_predictions["predicted_ADR"] = predicted
        fold_predictions["residual"] = actual - predicted
        fold_predictions["absolute_error"] = np.abs(actual - predicted)

        all_predictions.append(fold_predictions)

        # Calculate metrics for this individual fold.
        scores = calculate_scores(actual, predicted)
        scores["model"] = model_name
        scores["fold"] = fold_number
        fold_scores.append(scores)

    # Combine the five folds into one table.
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    fold_scores_df = pd.DataFrame(fold_scores)

    # Calculate overall OOF metrics across all training rows.
    overall_scores = calculate_scores(
        predictions_df["actual_ADR"],
        predictions_df["predicted_ADR"],
    )

    return predictions_df, fold_scores_df, overall_scores


def main():
    """
    Run OOF analysis for XGBoost and Random Forest.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Preparing training data...")
    prep = prepare_training_data(ROOT / "config.yaml")

    print(f"Training rows: {len(prep.X_train)}")
    print(f"CV folds: {len(prep.baseline_cv)}")

    all_fold_scores = []
    all_overall_scores = []

    for model_name in ("xgboost", "random_forest"):
        print(f"\nStarting {model_name} OOF analysis...")

        predictions, fold_scores, overall_scores = (
            generate_oof_predictions(model_name, prep)
        )

        # Save individual booking predictions.
        predictions.to_csv(
            OUTPUT_DIR / f"{model_name}_oof_predictions.csv",
            index=False,
        )

        # Save metrics for each fold.
        fold_scores.to_csv(
            OUTPUT_DIR / f"{model_name}_fold_scores.csv",
            index=False,
        )

        overall_scores["model"] = model_name
        all_fold_scores.append(fold_scores)
        all_overall_scores.append(overall_scores)

        print(f"\n{model_name} overall OOF scores:")
        for metric, value in overall_scores.items():
            if metric != "model":
                print(f"  {metric}: {value:.4f}")

    # Save combined comparison tables.
    pd.concat(all_fold_scores, ignore_index=True).to_csv(
        OUTPUT_DIR / "all_fold_scores.csv",
        index=False,
    )

    pd.DataFrame(all_overall_scores).to_csv(
        OUTPUT_DIR / "overall_oof_comparison.csv",
        index=False,
    )

    print(f"\nAnalysis complete. Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
