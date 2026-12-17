# Hotel Booking Demand — End-to-End Machine Learning Project

## Classification integration

Classification is implemented under `src/classification/` and uses the repository's
cleaned dataset at `notebooks/data/H2_clean.csv` through the shared path resolver.
The classification workflow keeps its own preprocessing, grouped splits, fixed
threshold configuration, evaluation reports, and inference helpers without
replacing the regression or clustering modules.

Run the complete classification workflow with:

```powershell
python main.py train --task classification
```

Run a saved classification prediction with a booking JSON:

```powershell
python main.py predict --task classification --input src/inference/examples/classification_booking.json
```

The classification code also remains directly runnable with
`python -m src.classification.run_all`. Keep trained `.joblib` files in the local
`artifacts/` directory and out of source control.

CSE382 — Introduction to Machine Learning

This repository contains the team's end-to-end machine learning project using the **City Hotel (H2)** Hotel Booking Demand dataset.

## Repository and submission revision

GitHub repository: https://github.com/Omar176Ramadan22/Hotel_Booking_ML-

Final regression branch: `ridge-regression`. Integration source: `xgboost-rf-phase2`, revision `3434497` (the historical nine-version comparison and inference). The finalized follow-up adds the approved Trial 10 default, fixed-recipe reproduction and recorded held-out evidence.

Historical Ridge implementation commit (not the uncommitted completion work): [`4e9581b27aaabd47b93fed257dd5759a6ac06a60`](https://github.com/Omar176Ramadan22/Hotel_Booking_ML-/commit/4e9581b27aaabd47b93fed257dd5759a6ac06a60). The following documentation commit records this revision without changing code or saved results.

Submitted ZIP commit (expanded by `git archive`): `21e8350741198d1e73bf785820c5b9f99c2aa489`

Create the submission from the reviewed commit with Git so only tracked source, documentation, and evaluation outputs are included:

```powershell
git archive --format=zip --output=../Hotel_Booking_submission.zip HEAD
```

The tracked `.gitattributes` rules substitute the archived SHA and exclude `artifacts/`, including the small tracked Ridge candidate. Only committed changes appear in `git archive`; use the reviewed submission revision. Keep artifacts available locally for the live discussion, and verify that the final ZIP contains no serialized fitted models or temporary files.

## Required tasks

- ADR regression
- Booking cancellation classification (`IsCanceled`)
- Unsupervised clustering
- Dimensionality reduction where justified
- Model comparison
- Hyperparameter tuning
- Reproducible preprocessing and inference
- Final usable CLI or GUI/web/desktop application

## Dataset

- Dataset: City Hotel — H2
- Rows: 79,330 bookings
- Source variables: 31
- Required project dataset: `data/H2.csv`

The project specification requires H2 only and does not allow merging H1 and H2 for the required experiments.

## Repository structure

```text
hotel-booking-ml/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── .gitignore
├── data/
│   ├── H2.csv
│   └── README.md
├── notebooks/
│   └── 01_data_understanding_cleaning_fixed.ipynb
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── regression/
│   ├── classification/
│   ├── clustering/
│   ├── tuning/
│   ├── evaluation/
│   └── inference/
├── artifacts/
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── results/
└── tests/
```

## Current status

Ridge, XGBoost and Random Forest have nine original baseline/tuned/Phase 2 versions, retained for comparison. A tenth row now selects `xgboost_optuna_gap_candidate`, Optuna Trial 10, as the default under the user-confirmed TA policy: minimum CV RMSE among the Optuna trials with mean positive training/validation RMSE gap <= 1. It is not the smallest-gap trial or the lowest-error model overall. The [comparison CSV](outputs/tables/regression_model_comparison.csv) records the selection; [the approved policy](outputs/results/regression_deployment_selection.json) pins the trial/recipe so `compare` cannot revert it to the historical RMSE-only winner.

The previous XGBoost Phase 2 default retains its recorded held-out RMSE 14.320370, MAE 8.210412 and R2 0.866783. The new Trial 10 default has CV RMSE 16.438560, mean CV gap 0.714259, held-out RMSE 16.587554, MAE 10.369739 and R2 0.821262. Its full-training/held-out RMSE gap is 0.951713. The TA-approved choice accepts lower accuracy for the chosen gap constraint. Both results use a previously inspected historical holdout, not blind validation. Saved artifacts and parameters were not changed by promotion. See [regression readiness](docs/regression_review/REGRESSION_READINESS.md).

The [gap-gated Optuna workflow](outputs/experiments/optuna_xgboost_gap/README.md) checks the mean fold gap and searches only if it exceeds 1. Trial 10 was subsequently approved for deployment. The search script remains a separate development command; prediction never runs Optuna. A small gap is not proof of no overfitting, and individual folds can exceed 1 even when their mean passes.

Current retained safe suite: 193 passed, four deliberately deselected. Earlier standalone explorations are archived outside the repository; their exclusive tests moved with them. Required baseline/tuned evidence and the supervised PCA comparison remain available.

The test set was previously inspected; it is not a blind holdout. Do not change Ridge code, settings, artifacts, or results to improve its score.

The separate Ridge/XGBoost PCA experiment uses the original recipes, fixed grouped training folds and separate files; see [PCA results](outputs/experiments/pca/). PCA worsened CV RMSE and is not used by finalized predictors. These are not PCA scores for the Phase 2 candidates. Classification/LDA and clustering status must be verified on their own branches; integration and the consolidated report remain team responsibilities.

## Environment setup

Recommended Python version: Python 3.10+.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Ordinary prediction and fixed-recipe refit do not require Optuna. For the complete safe test suite or optional search, install `pip install -r requirements-optuna.txt` instead; it includes the base requirements.

## Initial EDA

Open the repository in VS Code and launch:

```text
notebooks/01_data_understanding_cleaning_fixed.ipynb
```

The notebook is for exploration. The final implementation will live under `src/`; the project specification does not accept a notebook-only solution.

## Main application

From the repository root, check the dataset and tests:

```powershell
python main.py results --task regression
python -m pytest -q -k "not test_train_real_data_writes_pipeline_and_cv_row and not test_real_h2_end_to_end and not test_real_config_drives_population_split_and_cv"
```

On a fresh clone, reproduce the selected Trial 10 predictor from its recorded fixed parameters, without an Optuna search or held-out evaluation:

```powershell
python main.py refit --task regression --model xgboost --stage optuna_gap_candidate
python main.py predict --task regression --input data/example_booking.json
```

For interactive entry, omit `--input`. Predictions load saved pipelines and never fit them. Numeric/category bounds and calendar/week consistency are checked. Arrival dates after the historical training range ending in August 2017 are rejected. These models support historical booking conditions, not reliable future-year extrapolation.

Optional reproduction and explicit version selection:

```powershell
# Original six models; fits fresh pipelines on original training rows only.
python main.py refit --task regression --model all
python main.py predict --task regression --model ridge --input data/example_booking.json
python main.py predict --task regression --model random_forest --input data/example_booking.json

# Missing RF Phase 2 candidate; the original artifact is not overwritten.
python main.py refit --task regression --model random_forest --stage phase2_candidate
python main.py predict --task regression --model-id random_forest_phase2_candidate --input data/example_booking.json
python main.py predict --task regression --model-id ridge_phase2_candidate --input data/example_booking.json

# Reproduce all three candidates into a NEW directory for comparison.
python main.py refit --task regression --model all --stage phase2_candidate --output-dir C:/Temp/phase2_reproduction
```

The small Ridge candidate is already tracked. Phase 2 refit refuses to overwrite any existing artifact, bounds or metadata; choose a new output directory for repeated checks. Default candidate files belong in `artifacts/phase2_candidates/`. The custom output directory is for explicit reproduction checks and does not change the inference location. Exact original model IDs accept legacy `artifacts/` files as well as the older `artifacts/recreated_original/` location. The Phase 2 command also verifies the recorded training row membership before fitting.

`train`, `tune` and held-out `evaluate --model ...` reject all three frozen models; batch training skips them. `results` displays recorded evidence without fitting/scoring. `compare` rebuilds the nine original rows plus the approved Trial 10 row and preserves the gap-constrained deployment policy. It overwrites only the comparison CSV and is not needed for prediction. Use optional `refit` only for missing artifacts or explicit reproducibility checks. Do not repeat completed held-out evaluations.

The explicit final-candidate command is `python main.py evaluate --task regression --model-id xgboost_phase2_candidate`. Its one authorized evaluation is already recorded in [the separate final result](outputs/phase2_analysis/heldout/xgboost_phase2_candidate_test_results.json); view that file instead of rerunning the command. The command loads the saved selected candidate without fitting, preserves original results and refuses to run when its result record exists, including an incomplete/failed record requiring manual review. The nine-version comparison remains the pre-evaluation selection record; the new test result is not used to rerank it.

Trial 10 received one explicitly authorized follow-up evaluation using `--model-id xgboost_optuna_gap_candidate`; its [separate result](outputs/phase2_analysis/heldout/xgboost_optuna_gap_candidate_test_results.json) is preserved. The model was subsequently promoted by explicit user/TA preference for the CV gap constraint. This decision was made after the holdout had been inspected; do not present it as blind model selection. No parameters were changed and no evaluation was repeated during promotion. The historical evaluation record's deployment flag describes the earlier evaluation stage.

Ridge, XGBoost and Random Forest use the same shared drivers; finalized train/tune/evaluate are blocked. Classification and clustering CLI tasks remain scaffolds even where teammates have exploratory notebooks/configuration.

Every later regression model should reuse the shared preparation:

```python
from src.data.training import prepare_training_data

prepared = prepare_training_data("config.yaml")
# Use X_train/y_train and the frozen grouped folds for fitting and selection.
# baseline_cv has 5 folds; tuning_cv has 3 folds for future unfrozen searches.
```

The historical tuned Ridge used five folds for both search and reporting; it did not use the later 3/5 protocol. Groups exclude targets/outcomes and use permitted inputs before learned transforms. Learned medians, category lists, agent lists, and scaling stay inside the modeling pipeline.

The standalone preparation audit and narrative reports are archived outside the repository. Regression methodology remains available in the source code, with numerical evidence in the [CV results](outputs/tables/regression_cv_results.csv) and [historical test results](outputs/tables/regression_test_results.csv).

## Team contributions

Each team member should work from their own GitHub account and make meaningful incremental commits.

| Member | Responsibility | GitHub username |
|---|---|---|
| Member 1 | Data understanding & EDA | TBD |
| Member 2 | Preprocessing & feature engineering | TBD |
| Member 3 | Regression | TBD |
| Member 4 | Classification | TBD |
| Member 5 | Clustering / integration | TBD |

> Update this table after the team agrees on responsibilities.

## Important project rules

- Use H2.csv (City Hotel) for the required experiments.
- Do not merge H1 and H2 for the main experiments.
- Do not submit a notebook-only solution.
- Evaluate at least three models/algorithms for each required task.
- Compare baseline/untuned and tuned/optimized versions.
- Do not assume every dataset column is safe to use as a predictor.
- Audit for direct and indirect data leakage.
- Keep preprocessing and inference reproducible.
- Do not hard-code predictions.
- Keep meaningful Git commits throughout development.

## References

Hotel Booking Demand dataset:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

Required H2 CSV mirror:
https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
