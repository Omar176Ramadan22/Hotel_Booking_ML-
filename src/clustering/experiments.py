"""El file da howa el entry point el wa7eed lel experiments.
Beneshaghel K-Means, GMM w Agglomerative 3ala el 4 representations elly data.py betgahhez-hom.
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone

from src.clustering.data import prepare_experiments
from src.clustering import models
from src.clustering.evaluation import (
    build_cluster_profile,
    collect_results,
    pick_best,
    pick_best_model,
    score_labels,
)

SEED = 42
MODEL_NAMES = ["kmeans", "gmm", "agglomerative"]
REPRESENTATIONS = [
    "selected_4",
    "seasonal_timing",
    "customer_profile",
    "mixed_48",
]
OUTPUT_DIR = Path("outputs")
TABLES_DIR = OUTPUT_DIR / "tables"
MODELS_DIR = OUTPUT_DIR / "models"


# Ben7aded makan search-results CSV 7asab esm el model w representation.
def _search_path(model_name, representation):
    return TABLES_DIR / f"{model_name}_search_{representation}.csv"


# Ben7aded esm/makan el model artifact elly han7afezo 3ala el disk.
def _artifact_path(model_name, representation):
    return MODELS_DIR / f"{model_name}_{representation}.joblib"


# Ben7awel model/settings le dictionary sahl yet7afaz w yet2ra.
def _configuration_dict(model_name, config):
    """Ben7awel el selected model aw settings le dictionary sahl yet7afaz."""
    if model_name == "kmeans":
        return {
            "n_clusters": int(config.n_clusters),
            "n_init": int(config.n_init),
            "init": config.init,
        }

    if model_name == "gmm":
        return {
            "n_clusters": int(config.n_components),
            "covariance_type": config.covariance_type,
            "reg_covar": float(config.reg_covar),
        }

    return {
        "n_clusters": int(config["n_clusters"]),
        "linkage": config["linkage"],
        "seed": int(config.get("seed", SEED)),
    }


# Beneshaghel baseline wa7ed w ben7seb validation metrics beta3to.
def _fit_and_score_baseline(model_name, X_train, X_validation):
    """Benfit baseline wa7ed w ben7seb validation metrics men nafs model registry."""
    spec = models.MODELS[model_name]
    baseline = spec["baseline_model"](SEED)

    if model_name == "agglomerative":
        return spec["fit_and_score"](
            baseline,
            X_train,
            X_validation,
            stage="baseline",
            seed=SEED,
        )

    return spec["fit_and_score"](
        baseline,
        X_train,
        X_validation,
        stage="baseline",
    )


# Beneshaghel baseline models lel representations elly el user e5tarha.
def run_baselines(prepared, model_names, representation_names):
    """Beneshaghel baseline configurations bas w ben7afez validation metrics."""
    result_tables = []

    for representation in representation_names:
        rep_data = prepared["representations"][representation]
        X_train = rep_data["X_train"]
        X_validation = rep_data["X_validation"]

        for model_name in model_names:
            print(f"\nBaseline: {model_name} | {representation}")
            result = _fit_and_score_baseline(
                model_name, X_train, X_validation
            )
            result_tables.append((
                model_name,
                representation,
                pd.DataFrame([result]),
            ))

    combined = collect_results(result_tables)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = TABLES_DIR / "clustering_baseline_results.csv"
    combined.to_csv(output_path, index=False)
    print(f"\nBaseline results saved to: {output_path}")
    return combined


# Beneshaghel hyperparameter search w ben7afez natayeg kol model.
def run_tuning(prepared, model_names, representation_names):
    """Beneshaghel search lel models w ben7afez natayeg kol model lewa7do w kolohom sawa.

    Search table feha baseline row, fa baseline w tuned yet2arano sawa fel selection.
    """
    result_tables = []
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    for representation in representation_names:
        rep_data = prepared["representations"][representation]
        X_train = rep_data["X_train"]
        X_validation = rep_data["X_validation"]

        print("\n" + "=" * 72)
        print(f"REPRESENTATION: {representation}")
        print("Training:", X_train.shape, "Validation:", X_validation.shape)

        for model_name in model_names:
            print(f"\nTuning {model_name}...")
            search_table = models.MODELS[model_name]["search"](
                X_train, X_validation, seed=SEED
            )

            search_path = _search_path(model_name, representation)
            search_table.to_csv(search_path, index=False)
            result_tables.append((model_name, representation, search_table))

            if model_name == "gmm":
                figure_dir = OUTPUT_DIR / "figures" / representation / "gmm"
                models.gmm_plots(search_table, figure_dir)

            # Benetba3 el configuration elly et5etaret men validation.
            selected_model = models.MODELS[model_name]["best_model"](
                search_table, seed=SEED
            )
            print("Configurations:", len(search_table))
            print("Selected configuration:", _configuration_dict(
                model_name, selected_model
            ))
            print("Saved:", search_path)

    combined = collect_results(result_tables)
    combined_path = TABLES_DIR / "clustering_all_search_results.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nCombined search results saved to: {combined_path}")
    return combined


# Ben5tar a7san settings men validation, ben3eed training 3ala development, w ben2ayem test mara wa7da.
def run_selected(prepared, model_names, representation_names):
    """Ben5tar men validation, ben3eed fit 3ala development, ben2ayem test w ben7afez el models.

    Test data lel final report bas; mamnoo3 nesta5demha fel model selection.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    development_data = pd.concat(
        [prepared["train"], prepared["validation"]],
        axis=0,
    )
    test_data = prepared["test"].copy()

    final_result_rows = []
    selected_validation_rows = []
    best_algorithm_rows = []
    all_test_predictions = test_data.reset_index(drop=True).copy()

    for representation in representation_names:
        rep_data = prepared["representations"][representation]
        features = rep_data["features"]

        # Ben3eed fit lel preprocessing 3ala development data bas; el test mesh byed5ol fel fit.
        final_preprocessor = clone(rep_data["preprocessor"])
        X_development = final_preprocessor.fit_transform(
            development_data[features]
        )
        X_test = final_preprocessor.transform(test_data[features])

        print("\n" + "=" * 72)
        print(f"FINAL SELECTION: {representation}")
        print("Development:", X_development.shape, "Test:", X_test.shape)

        candidate_rows = []

        for model_name in model_names:
            search_path = _search_path(model_name, representation)
            if not search_path.exists():
                raise FileNotFoundError(
                    f"Search results not found: {search_path}. "
                    "Run the tune stage first."
                )

            search_table = pd.read_csv(search_path)
            selection_table = search_table.copy()
            if model_name == "gmm":
                selection_table = selection_table[
                    selection_table["converged"].astype(str).str.lower() == "true"
                ].copy()

            best_row = pick_best(selection_table)
            config = models.MODELS[model_name]["best_model"](
                search_table, seed=SEED
            )
            config_details = _configuration_dict(model_name, config)

            # Ben7afez b a7san validation candidate le kol algorithm.
            candidate = best_row.to_dict()
            candidate["algorithm"] = model_name
            candidate["representation"] = representation
            candidate_rows.append(candidate)
            selected_validation_rows.append(candidate)

            print(f"\nFitting selected {model_name}...")
            start = time.time()
            fitted_model, development_labels = models.MODELS[model_name][
                "fit_final"
            ](X_development, config)
            fit_time = time.time() - start

            if len(development_labels) != len(development_data):
                raise ValueError(
                    f"{model_name} returned {len(development_labels)} "
                    f"development labels for {len(development_data)} rows."
                )

            if model_name == "gmm" and not fitted_model.converged_:
                raise RuntimeError(
                    "The selected GMM did not converge when refitted on "
                    "development data; its artifact was not saved."
                )

            predictions = models.MODELS[model_name]["predict"](
                fitted_model, X_test
            )
            test_scores = score_labels(X_test, predictions)

            result = {
                "algorithm": model_name,
                "representation": representation,
                "selected_configuration": str(config_details),
                "fit_time_s": round(fit_time, 3),
                **test_scores,
            }
            if model_name == "gmm":
                result["converged"] = bool(fitted_model.converged_)
            if model_name == "agglomerative":
                result["prediction_method"] = (
                    "nearest_cluster_centroid_approximation"
                )
            final_result_rows.append(result)

            profile = build_cluster_profile(
                development_data.reset_index(drop=True),
                development_labels,
            )
            profile_path = TABLES_DIR / (
                f"{model_name}_{representation}_cluster_profiles.csv"
            )
            profile.to_csv(profile_path, index=False)

            artifact = {
                "artifact_version": 1,
                "sklearn_version": sklearn.__version__,
                "algorithm": model_name,
                "representation": representation,
                "features": list(features),
                "preprocessor": final_preprocessor,
                "model": fitted_model,
                "configuration": config_details,
                "cluster_profiles": profile.to_dict(orient="records"),
                "validation_selection": {
                    key: candidate.get(key)
                    for key in [
                        "silhouette",
                        "davies_bouldin",
                        "calinski_harabasz",
                        "min_cluster_share",
                        "combined_rank",
                    ]
                },
                "test_metrics": test_scores,
            }
            if model_name == "agglomerative":
                artifact["prediction_method"] = (
                    "nearest_cluster_centroid_approximation"
                )

            artifact_path = _artifact_path(model_name, representation)
            joblib.dump(artifact, artifact_path)
            print("Configuration:", config_details)
            print("Test metrics:", test_scores)
            print("Saved artifact:", artifact_path)

            all_test_predictions[
                f"{model_name}_cluster_{representation}"
            ] = predictions

            # Ben7seb PCA 3ala development data w ben3red test points fe 2D.
            figure_dir = OUTPUT_DIR / "figures" / representation
            models.save_pca_plot(
                X_development,
                X_test,
                predictions,
                figure_dir / f"{model_name}_test_pca.png",
            )

            if model_name == "agglomerative":
                models.save_agglomerative_dendrogram(
                    rep_data["X_train"],
                    figure_dir / "agglomerative_dendrogram.png",
                    seed=SEED,
                )

        # Ben2aren el 3 algorithms b validation metrics bas.
        best_algorithm = pick_best_model(pd.DataFrame(candidate_rows))
        best_algorithm_row = best_algorithm.to_dict()
        best_algorithm_row["representation"] = representation
        best_algorithm_rows.append(best_algorithm_row)
        print(
            f"\nBest algorithm for {representation} "
            f"(validation only): {best_algorithm['algorithm']}"
        )

    final_results = pd.DataFrame(final_result_rows)
    final_results_path = TABLES_DIR / "clustering_final_test_comparison.csv"
    final_results.to_csv(final_results_path, index=False)

    selected_validation = pd.DataFrame(selected_validation_rows)
    validation_selection_path = TABLES_DIR / "clustering_selected_validation_comparison.csv"
    selected_validation.to_csv(validation_selection_path, index=False)

    best_algorithms = pd.DataFrame(best_algorithm_rows)
    best_algorithms_path = TABLES_DIR / "clustering_best_algorithm_by_representation.csv"
    best_algorithms.to_csv(best_algorithms_path, index=False)

    predictions_path = TABLES_DIR / "clustering_test_predictions.csv"
    all_test_predictions.to_csv(predictions_path, index=False)

    print("\n========== FINAL TEST RESULTS ==========")
    display_columns = [
        "algorithm",
        "representation",
        "n_clusters",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "fit_time_s",
    ]
    display_columns = [
        column for column in display_columns if column in final_results.columns
    ]
    print(final_results[display_columns].to_string(index=False))
    print("\nSaved test comparison:", final_results_path)
    print("Saved validation selections:", validation_selection_path)
    print("Saved best algorithms:", best_algorithms_path)
    print("Saved test predictions:", predictions_path)
    print("Saved models in:", MODELS_DIR)

    return final_results


# Benegahhez command-line options zay stage, model w representation.
def build_parser():
    parser = argparse.ArgumentParser(
        description="Run all hotel-booking clustering experiments."
    )
    parser.add_argument(
        "--stage",
        choices=["baseline", "tune", "selected", "all"],
        default="all",
        help="Run baseline only, hyperparameter tuning, final selected models, or tune + selected.",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES + ["all"],
        default="all",
        help="Choose one clustering algorithm or all three.",
    )
    parser.add_argument(
        "--representation",
        choices=REPRESENTATIONS + ["all"],
        default="selected_4",
        help="Choose one feature representation or all four.",
    )
    parser.add_argument(
        "--data",
        default="data/H2.csv",
        help="Path to the original H2 CSV file.",
    )
    return parser


# El function el ra2eseya bet7aded el workflow 7asab el options elly etb3atet.
def main():
    args = build_parser().parse_args()
    model_names = MODEL_NAMES if args.model == "all" else [args.model]
    representation_names = (
        REPRESENTATIONS if args.representation == "all"
        else [args.representation]
    )

    print("Preparing cleaned data and all four representations...")
    prepared = prepare_experiments(path=args.data)
    print("Cleaned rows:", len(prepared["data"]))
    print("Train:", len(prepared["train"]))
    print("Validation:", len(prepared["validation"]))
    print("Test:", len(prepared["test"]))
    print("Models:", model_names)
    print("Representations:", representation_names)

    if args.stage == "baseline":
        run_baselines(prepared, model_names, representation_names)
        return

    if args.stage == "tune":
        run_tuning(prepared, model_names, representation_names)
        return

    if args.stage == "selected":
        run_selected(prepared, model_names, representation_names)
        return

    # Search tables feha baseline rows, fa el selection hte2aren baseline m3 tuned.
    # Ba3d keda ben7afez el selected models el final.
    run_tuning(prepared, model_names, representation_names)
    run_selected(prepared, model_names, representation_names)


if __name__ == "__main__":
    main()
