
from pathlib import Path
import json
import math
import hashlib

import pandas as pd


EXPECTED_MODELS = {"ridge", "xgboost", "random_forest"}


def deployment_candidate(directory="outputs", include_evaluation=True):
    path = Path(directory) / "results/regression_deployment_selection.json"
    if not path.exists():
        return None
    policy = json.loads(path.read_text(encoding="utf-8"))
    recipe = Path(directory) / policy["recipe"]
    if hashlib.sha256(recipe.read_bytes()).hexdigest() != policy["recipe_sha256"]:
        raise ValueError("The approved deployment recipe changed; review selection explicitly.")
    decision = json.loads(recipe.read_text(encoding="utf-8"))
    chosen = decision["selected"]
    if (policy["model_id"] != "xgboost_optuna_gap_candidate"
            or decision["status"] != "feasible_candidate" or chosen["trial"] != policy["trial"]
            or not chosen["feasible"] or chosen["gap"] > policy["gap_threshold"]):
        raise ValueError("Deployment must match the approved feasible Optuna trial.")
    test_rmse = float("nan")
    result_path = Path(directory) / f"phase2_analysis/heldout/{policy['model_id']}_test_results.json"
    if include_evaluation and result_path.exists():
        recorded = json.loads(result_path.read_text())
        if (recorded["model_id"] != policy["model_id"] or recorded["status"] != "completed"
                or recorded["recipe_sha256"] != policy["recipe_sha256"]):
            raise ValueError("The recorded evaluation does not match the approved recipe.")
        test_rmse = float(recorded["heldout"]["RMSE"])
    return {"model_id": policy["model_id"], "model": "xgboost", "version": "optuna_gap_experiment",
            "cv_rmse_mean": chosen["cv_rmse"], "cv_mae_mean": chosen["cv_mae"],
            "cv_r2_mean": chosen["cv_r2"], "test_rmse": test_rmse,
            "artifact_path": policy["artifact_path"], "cv_gap": chosen["gap"],
            "gap_threshold": policy["gap_threshold"], "selection_rule": policy["selection_rule"]}


def selection_description(selected):
    rule = selected.get("selection_rule")
    return rule if isinstance(rule, str) and rule else "lowest CV RMSE, then CV MAE, then highest CV R2"


def selected_result(path="outputs/tables/regression_model_comparison.csv"):
    """Return the single automatically selected model version."""
    table = pd.read_csv(path, float_precision="round_trip")
    selected = table.loc[
        table["SELECTED"].astype(str).str.lower() == "true"
    ]

    if len(selected) != 1:
        raise ValueError(
            "Comparison CSV must identify exactly one selected model version."
        )

    return selected.iloc[0].to_dict()


def show_results():
    """Display all model versions and the selected default."""
    path = Path("outputs/tables/regression_model_comparison.csv")
    table = pd.read_csv(path)

    print(table.to_string(index=False))

    selected = selected_result(path)
    print(
        f"\nSelected model version: {selected['model_id']} "
        f"({selection_description(selected)})."
    )
    print("Held-out scores are recorded separately and never determine the ranking.")


def _original_model_rows(directory):
    """Build rows for the six original baseline/tuned model versions."""
    cv_path = directory / "tables/regression_cv_results.csv"
    test_path = directory / "tables/regression_test_results.csv"

    cv = pd.read_csv(cv_path)
    recorded = pd.read_csv(test_path)

    columns = [
        "model",
        "stage",
        "cv_rmse_mean",
        "cv_mae_mean",
        "cv_r2_mean",
    ]

    required_cv = cv.loc[
        cv["stage"].isin(["baseline", "tuned"]),
        columns,
    ].copy()

    if len(required_cv) != 6:
        raise ValueError(
            "Expected exactly six original CV rows: "
            "baseline and tuned for all three models."
        )

    if required_cv.duplicated(["model", "stage"]).any():
        raise ValueError("Duplicate original model/stage CV records found.")

    if set(required_cv["model"]) != EXPECTED_MODELS:
        raise ValueError("Original CV results do not contain all three models.")

    recorded = recorded.loc[
        recorded["stage"].isin(["baseline", "tuned"]),
        ["model", "stage", "test_rmse"],
    ].copy()

    if len(recorded) != 6:
        raise ValueError(
            "Expected exactly six historical holdout records."
        )

    if recorded.duplicated(["model", "stage"]).any():
        raise ValueError("Duplicate historical holdout records found.")

    expected_pairs = set(
        required_cv[["model", "stage"]].itertuples(
            index=False, name=None
        )
    )
    recorded_pairs = set(
        recorded[["model", "stage"]].itertuples(
            index=False, name=None
        )
    )

    if recorded_pairs != expected_pairs:
        raise ValueError(
            "Historical holdout records do not match the original CV records."
        )

    table = required_cv.merge(
        recorded,
        on=["model", "stage"],
        how="left",
        validate="one_to_one",
    )

    rows = []

    for record in table.to_dict("records"):
        model = record["model"]
        version = record["stage"]

        rows.append({
            "model_id": f"{model}_{version}",
            "model": model,
            "version": version,
            "cv_rmse_mean": record["cv_rmse_mean"],
            "cv_mae_mean": record["cv_mae_mean"],
            "cv_r2_mean": record["cv_r2_mean"],
            "test_rmse": record["test_rmse"],
            "artifact_path": (
                f"artifacts/recreated_original/"
                f"regression_{model}_{version}.joblib"
            ),
        })

    return rows


def _phase2_tree_candidate(directory, model):
    """Read a Phase 2 XGBoost or Random Forest candidate."""
    summary_path = (
        directory
        / "phase2_analysis"
        / "experiments"
        / f"{model}_search"
        / f"{model}_comparison_summary.json"
    )

    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    metrics = summary["new_search_candidate"]["fold_mean_metrics"]

    metric_values = [
        float(metrics[name])
        for name in ("test_rmse", "test_mae", "test_r2")
    ]

    if not all(math.isfinite(value) for value in metric_values):
        raise ValueError(
            f"{model} Phase 2 candidate contains non-finite CV metrics."
        )

    return {
        "model_id": f"{model}_phase2_candidate",
        "model": model,
        "version": "phase2_candidate",
        # These are negative sklearn scores; convert to positive errors.
        "cv_rmse_mean": -float(metrics["test_rmse"]),
        "cv_mae_mean": -float(metrics["test_mae"]),
        "cv_r2_mean": float(metrics["test_r2"]),
        # Phase 2 candidates were not evaluated on the holdout set.
        "test_rmse": float("nan"),
        "artifact_path": (
            f"artifacts/phase2_candidates/"
            f"regression_{model}_phase2_candidate.joblib"
        ),
    }


def _phase2_ridge_candidate(directory):
    """Read the Phase 2 Ridge candidate."""
    results_path = (
        directory
        / "phase2_analysis"
        / "experiments"
        / "ridge_search"
        / "ridge_comparison_results.csv"
    )

    results = pd.read_csv(results_path)

    candidate = results.loc[
        results["configuration"] == "new_search_candidate"
    ]

    if len(candidate) != 1:
        raise ValueError(
            "Expected exactly one new Ridge Phase 2 candidate record."
        )

    record = candidate.iloc[0]

    return {
        "model_id": "ridge_phase2_candidate",
        "model": "ridge",
        "version": "phase2_candidate",
        "cv_rmse_mean": float(record["cv_rmse_mean"]),
        "cv_mae_mean": float(record["cv_mae_mean"]),
        "cv_r2_mean": float(record["cv_r2_mean"]),
        "test_rmse": float("nan"),
        "artifact_path": (
            "artifacts/phase2_candidates/"
            "regression_ridge_phase2_candidate.joblib"
        ),
    }


def run_compare(directory="outputs"):
    """
    Compare the original nine versions and any explicitly approved deployment candidate.

    The approved gap-constrained recipe takes precedence over the historical RMSE ranking.
    Held-out metrics are informational and never influence the ranking.
    """
    directory = Path(directory)

    rows = _original_model_rows(directory)

    rows.extend([
        _phase2_ridge_candidate(directory),
        _phase2_tree_candidate(directory, "xgboost"),
        _phase2_tree_candidate(directory, "random_forest"),
    ])

    table = pd.DataFrame(rows)

    if len(table) != 9:
        raise ValueError("Expected exactly nine model versions.")

    if table["model_id"].duplicated().any():
        raise ValueError("Duplicate model version identifiers found.")

    expected_ids = {
        f"{model}_{version}"
        for model in EXPECTED_MODELS
        for version in ["baseline", "tuned", "phase2_candidate"]
    }

    if set(table["model_id"]) != expected_ids:
        raise ValueError(
            "The comparison does not contain all nine expected versions."
        )

    # Lowest CV RMSE wins unless an explicitly approved deployment recipe is recorded.
    # Holdout metrics are deliberately excluded from this ordering.
    table = table.sort_values(
        ["cv_rmse_mean", "cv_mae_mean", "cv_r2_mean"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)

    approved = deployment_candidate(directory)
    if approved is not None:
        table = pd.concat([table, pd.DataFrame([approved])], ignore_index=True)
        table["SELECTED"] = table["model_id"] == approved["model_id"]
    else:
        table["SELECTED"] = table.index == 0

    output_path = directory / "tables/regression_model_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)

    print(table.to_string(index=False))

    selected = table.loc[table["SELECTED"]].iloc[0]
    print(
        f"\nSelected model version: {selected['model_id']} "
        f"({selection_description(selected)})."
    )
    print("Historical holdout RMSE values are reference records only.")

    return table
