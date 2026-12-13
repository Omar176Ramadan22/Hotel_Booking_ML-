import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV, cross_validate

from src.data.training import prepare_training_data
from src.data.rules import write_training_limits
from src.features.columns import feature_columns
from src.regression.artifacts import write_metadata
from src.regression.models import get_pipeline


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs/phase2_analysis/experiments/ridge_search"
ARTIFACT = ROOT / "artifacts/phase2_candidates/regression_ridge_phase2_candidate.joblib"
SEARCH_SPACE = {"model__alpha": loguniform(1e-6, 100.0)}
SCORING = {"mae": "neg_mean_absolute_error", "mse": "neg_mean_squared_error",
           "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def write_json(path, details):
    Path(path).write_text(json.dumps(details, indent=4, allow_nan=False) + "\n", encoding="utf-8")


def verify_folds(prep, reference_paths):
    membership = pd.DataFrame({"training_row_index": prep.X_train.index, "fold": 0})
    for fold, (fitting, validation) in enumerate(prep.baseline_cv, 1):
        if not set(prep.groups_train.iloc[fitting]).isdisjoint(prep.groups_train.iloc[validation]):
            raise ValueError("Comparison groups overlap.")
        membership.loc[validation, "fold"] = fold
    for fitting, validation in prep.tuning_cv:
        if not set(prep.groups_train.iloc[fitting]).isdisjoint(prep.groups_train.iloc[validation]):
            raise ValueError("Search groups overlap.")
    checks = []
    for path in reference_paths:
        reference = pd.read_csv(path).set_index("training_row_index")
        if reference.index.has_duplicates or set(reference.index) != set(prep.X_train.index):
            raise ValueError(f"Training membership differs from {path}.")
        reference = reference.loc[prep.X_train.index]
        if not np.array_equal(reference.fold.to_numpy(), membership.fold.to_numpy()):
            raise ValueError(f"Grouped folds differ from {path}.")
        if not np.allclose(reference.actual_ADR, prep.y_train, rtol=0, atol=1e-10):
            raise ValueError(f"Training labels differ from {path}.")
        checks.append({"file": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                       "training_rows_and_folds_match": True})
    return membership, checks


def verify_artifact(artifact, selected_params, training_rows):
    pipeline = joblib.load(artifact)
    bounds_path = Path(artifact).with_suffix(".bounds.json")
    metadata_path = Path(str(artifact) + ".meta.json")
    bounds = json.loads(bounds_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if bounds["training_rows"] != training_rows or metadata["training_rows"] != training_rows:
        raise ValueError("Saved training-row counts differ.")
    for key, value in selected_params.items():
        if pipeline.get_params()[key] != value or metadata["selected_params"][key] != value:
            raise ValueError(f"Saved selected parameter differs: {key}")
    if not hasattr(pipeline.named_steps["model"], "coef_"):
        raise ValueError("Candidate is not fitted.")
    return {"artifact_exists": Path(artifact).is_file(), "bounds_exists": bounds_path.is_file(),
            "metadata_exists": metadata_path.is_file(), "training_rows": training_rows,
            "selected_parameters_match": True, "fitted_estimator": True,
            "artifact_sha256": hashlib.sha256(Path(artifact).read_bytes()).hexdigest()}


def run(prep, original_params, output_dir=OUTPUT_DIR, artifact=ARTIFACT,
        reference_paths=(), n_iter=15, expected_rows=41867, seed=42):
    output_dir, artifact = Path(output_dir), Path(artifact)
    if output_dir.exists() or any(path.exists() for path in (
        artifact, artifact.with_suffix(".bounds.json"), Path(str(artifact) + ".meta.json")
    )):
        raise FileExistsError("Phase 2 output or candidate already exists; no files overwritten.")
    if len(prep.X_train) != expected_rows or len(prep.tuning_cv) != 3 or len(prep.baseline_cv) != 5:
        raise ValueError("Expected original training membership with three search and five comparison folds.")
    original_params = {**original_params, "model__random_state": seed}
    membership, reference_checks = verify_folds(prep, reference_paths)
    output_dir.mkdir(parents=True)
    membership.to_csv(output_dir / "ridge_fold_membership.csv", index=False)
    protocol = {"seed": seed, "training_rows": len(prep.X_train),
                "selection_folds": 3, "comparison_folds": 5,
                "reference_oof_checks": reference_checks,
                "training_membership_sha256": hashlib.sha256(prep.X_train.index.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
                "fold_membership_sha256": hashlib.sha256(membership.to_csv(index=False).encode()).hexdigest(),
                "preprocessing": "Existing original Ridge pipeline; numeric degree fixed at 2",
                "scope": "Original training partition only; no holdout scoring or deployment selection",
                "score_convention": "Sklearn test_* keys refer to CV validation, not a held-out partition",
                "limitation": "Three/five-fold post-selection CV is not nested or independent validation"}
    write_json(output_dir / "ridge_protocol.json", protocol)
    print(f"Training rows: {len(prep.X_train)}; search: {n_iter} settings x 3 folds; comparison: 5 folds", flush=True)
    print(f"Verified Phase 2 OOF references: {len(reference_checks)}", flush=True)
    search = RandomizedSearchCV(get_pipeline("ridge", original_params), SEARCH_SPACE,
                                n_iter=n_iter, scoring=SCORING, refit=False,
                                cv=prep.tuning_cv, random_state=seed, n_jobs=1,
                                error_score="raise", return_train_score=True, verbose=1)
    start = perf_counter()
    search.fit(prep.X_train, prep.y_train)
    search_time = perf_counter() - start
    results = search.cv_results_
    best_index = int(np.argmax(results["mean_test_rmse"]))
    best_params = {key: float(value) for key, value in results["params"][best_index].items()}
    selected_params = {**original_params, **best_params}
    trials = []
    for index, params in enumerate(results["params"]):
        trials.append({"trial": index + 1, "params": json.dumps(params),
                       "train_RMSE": -results["mean_train_rmse"][index],
                       "validation_RMSE": -results["mean_test_rmse"][index],
                       "validation_RMSE_std": results["std_test_rmse"][index],
                       "train_MAE": -results["mean_train_mae"][index],
                       "validation_MAE": -results["mean_test_mae"][index],
                       "validation_R2": results["mean_test_r2"][index],
                       "mean_fit_time_s": results["mean_fit_time"][index],
                       "selected": index == best_index,
                       **{f"fold_{fold+1}_validation_RMSE": -results[f"split{fold}_test_rmse"][index]
                          for fold in range(3)}})
    pd.DataFrame(trials).sort_values("validation_RMSE").to_csv(output_dir / "ridge_search_trials.csv", index=False)
    summary = {"model": "ridge", "search_method": "RandomizedSearchCV", "candidates": n_iter,
               "search_cv_folds": 3, "comparison_cv_folds": 5, "optimization_metric": "RMSE",
               "search_time_seconds": search_time, "seed": seed, "training_rows": len(prep.X_train),
               "original_params": original_params, "selected_search_params": best_params,
               "selected_params": selected_params, "best_search_cv_rmse": float(-results["mean_test_rmse"][best_index]),
               "search_space": {"model__alpha": {"distribution": "loguniform", "low": 1e-6, "high": 100.0}},
               "fixed_numeric_degree": 2}
    write_json(output_dir / "ridge_search_summary.json", summary)
    write_json(output_dir / "ridge_selected_params.json", {"model": "ridge", "best_params": selected_params})
    print("Selected parameters:", selected_params, flush=True)
    print("Best three-fold RMSE:", summary["best_search_cv_rmse"], flush=True)
    fold_rows, comparisons, positive_rows = [], {}, []
    for name, parameters in {"original_tuned": original_params, "new_search_candidate": selected_params}.items():
        start = perf_counter()
        cv = cross_validate(get_pipeline("ridge", parameters), prep.X_train, prep.y_train,
                            cv=prep.baseline_cv, scoring=SCORING, return_train_score=True,
                            error_score="raise", n_jobs=1)
        elapsed = perf_counter() - start
        for fold in range(5):
            fold_rows.append({"configuration": name, "fold": fold + 1,
                              "train_MAE": -cv["train_mae"][fold], "train_RMSE": -cv["train_rmse"][fold],
                              "train_R2": cv["train_r2"][fold], "validation_MAE": -cv["test_mae"][fold],
                              "validation_RMSE": -cv["test_rmse"][fold], "validation_R2": cv["test_r2"][fold],
                              "fit_time_s": cv["fit_time"][fold]})
        comparisons[name] = {
            "fold_mean_metrics": {metric: float(cv[metric].mean()) for metric in
                                  ("train_mae", "train_rmse", "train_r2", "test_mae", "test_rmse", "test_r2")},
            "fold_std_validation_rmse": float(np.std(-cv["test_rmse"], ddof=1)),
            "total_comparison_time_seconds": elapsed}
        positive_rows.append({"configuration": name, "parameters": json.dumps(parameters),
                              "cv_rmse_mean": float(-cv["test_rmse"].mean()),
                              "cv_rmse_std": float(np.std(-cv["test_rmse"], ddof=1)),
                              "cv_mae_mean": float(-cv["test_mae"].mean()), "cv_r2_mean": float(cv["test_r2"].mean()),
                              "train_rmse_mean": float(-cv["train_rmse"].mean()),
                              "fit_time_s_mean": float(cv["fit_time"].mean())})
        print(name, positive_rows[-1], flush=True)
    pd.DataFrame(fold_rows).to_csv(output_dir / "ridge_comparison_folds.csv", index=False)
    write_json(output_dir / "ridge_comparison_summary.json", comparisons)
    pd.DataFrame(positive_rows).to_csv(output_dir / "ridge_comparison_results.csv", index=False)
    figure, axis = plt.subplots(figsize=(7, 4))
    for name, group in pd.DataFrame(fold_rows).groupby("configuration", sort=False):
        axis.plot(group.fold, group.validation_RMSE, marker="o", label=name)
    axis.set(xlabel="Grouped validation fold", ylabel="RMSE", title="Ridge Phase 2: training-only comparison")
    axis.set_xticks(range(1, 6)); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "ridge_grouped_cv_comparison.png", dpi=160)
    plt.close(figure)
    # Fit a fresh selected pipeline on original training rows, never a loaded model.
    pipeline = get_pipeline("ridge", selected_params)
    pipeline.fit(prep.X_train, prep.y_train)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact)
    write_training_limits(artifact, prep.X_train, feature_columns("regression")[0])
    write_metadata(artifact, "ridge", "phase2_candidate", pipeline, seed, len(prep.X_train))
    metadata_path = Path(str(artifact) + ".meta.json")
    metadata = json.loads(metadata_path.read_text())
    metadata.update(selected_params=selected_params, fit_scope="original training partition only",
                    training_membership_sha256=protocol["training_membership_sha256"])
    write_json(metadata_path, metadata)
    verified = verify_artifact(artifact, selected_params, len(prep.X_train))
    write_json(output_dir / "ridge_candidate_verification.json", verified)
    print("Candidate verification:", verified, flush=True)
    return summary, pd.DataFrame(positive_rows)


def main():
    parser = argparse.ArgumentParser(description="Separate Ridge Phase 2 search and candidate fit")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--reference-oof", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    recipe = json.loads((ROOT / "outputs/results/regression_ridge_best_params.json").read_text())
    if recipe["best_params"]["preprocess__encode__num__polynomial__degree"] != 2:
        raise ValueError("Expected the original degree-2 Ridge recipe.")
    prep = prepare_training_data(ROOT / "config.yaml")
    run(prep, recipe["best_params"], args.output_dir, args.artifact, args.reference_oof)


if __name__ == "__main__":
    main()
