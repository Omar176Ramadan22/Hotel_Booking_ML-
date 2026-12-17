# Final regression workflow

## Models and current default

Ridge, XGBoost and Random Forest retain their original baseline/tuned/Phase 2 code and results. The current default is `xgboost_optuna_gap_candidate`, Optuna Trial 10, approved by the user following TA feedback. The comparison CSV contains the nine earlier versions plus this default.

The approved policy is minimum CV RMSE among saved Optuna trials whose mean positive training/validation RMSE gap is at most 1 ADR unit. Trial 10 is not the lowest-gap trial or the lowest-error model overall. The pinned recipe in `outputs/results/regression_deployment_selection.json` prevents comparison regeneration from silently reverting the default.

## Gap and Optuna

The retained development workflow is `optuna_xgboost_gap.py`. It uses the same H2 cleaning, positive-ADR regression population, feature allowlist, training membership and five grouped folds. All learned preprocessing is fitted inside each fitting fold. Target is ADR; training rows are 41,867 and historical held-out rows are 10,453.

For each fold, gap = max(0, validation RMSE - training RMSE). If the mean of the five gaps exceeds 1, Optuna runs up to 15 trials, minimizing CV RMSE subject to the mean-gap constraint. If no trial qualifies, it reports that without saving a model. The threshold is a project policy, not proof that overfitting is absent.

Fifteen trials were completed; 12 were feasible. Trial 10 uses max_depth 7, min_child_weight 66, reg_lambda 82.44713815687852, reg_alpha 1 and 200 trees; other recorded Phase 2 settings stay fixed.

- Mean training-fold RMSE: 15.724301.
- Mean validation-fold RMSE: 16.438560; MAE 10.463124; R2 0.827645.
- Mean positive fold gap: 0.714259; maximum individual fold gap: 1.466812.

The TA-approved choice accepts higher error for the selected gap constraint. Full trial parameters, fold scores, protocol and plot remain in [the Optuna evidence directory](../../outputs/experiments/optuna_xgboost_gap/README.md). Earlier intermediate explorations and redundant verification summaries are archived outside the repository, not erased from history. All Optuna trials remain preserved for search reproducibility.

## Recorded held-out result

Trial 10 was loaded from its saved artifact and evaluated once without fitting. Full-training RMSE was 15.635841; held-out RMSE 16.587554, MAE 10.369739 and R2 0.821262. The full-training/held-out RMSE gap is 0.951713, distinct from the mean fold gap. Metrics use raw predictions without clipping or input-range filtering.

Primary evidence: `outputs/phase2_analysis/heldout/xgboost_optuna_gap_candidate_test_results.json` and its metric-summary CSV. The historical holdout had already been inspected; this is not blind validation. No new independent test set was created. The deployment approval occurred after the scores were viewed, so that chronology must be disclosed. A small gap does not guarantee future generalization or absence of underfitting.

Older completed evaluation JSON records remain as historical evidence and protection against repeats. Earlier metrics belong to their exact saved model versions. Do not rerun completed evaluations or use test scores for more tuning.

## Run and reproduce

```powershell
python main.py results --task regression
python main.py predict --task regression --input data/example_booking.json
python main.py predict --task regression --model ridge --input data/example_booking.json
python main.py predict --task regression --model random_forest --input data/example_booking.json
```

Default prediction loads Trial 10; it never trains or searches. Validation still checks supported categories, numeric bounds and calendar consistency. Arrival dates outside the historical range, including years after 2017, are rejected.

For a missing default bundle:

```powershell
python main.py refit --task regression --model xgboost --stage optuna_gap_candidate
```

This optional refit uses the pinned recipe and fresh unfitted preprocessing/model objects on original training rows only. It performs no search, fitted-model loading or held-out access, and refuses existing bundle files. Use a new `--output-dir` for deliberate reproduction. The default bundle remains at `artifacts/experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib`, with `.bounds.json` and `.joblib.meta.json`. Its original experimental metadata records creation history; the deployment policy records its current approved role.

Ordinary prediction and fixed-recipe refit use base requirements. Full tests or the optional search use `requirements-optuna.txt`. Do not rerun the search to recreate missing artifacts.

## Required evidence and verification

Keep [methodology](METHODOLOGY.md), [original Ridge results](RIDGE_FINAL_REPORT.md), [required PCA findings](PCA_FINDINGS.md), baseline/tuned comparisons and frozen Phase 2 recipes. Original-recipe PCA results are not Optuna/PCA results. The clustering/classification work and final project integration are separate tasks.

Safe tests:

```powershell
python -m pytest -q -k "not test_train_real_data_writes_pipeline_and_cv_row and not test_real_h2_end_to_end and not test_real_config_drives_population_split_and_cv"
```

The retained suite passed 193 tests with four real-data fitting/held-out preparation cases deliberately excluded. No core tests were removed during the latest intermediate-file archive. Shared refit, evaluation, validation and their tests remain because the final workflow depends on them.

A fresh temporary local clone plus the exact source snapshot started with no artifacts. Fixed-recipe refit reproduced Trial 10 using one fresh fit on the original training rows; guards blocked Optuna imports, fitted-model loading and held-out preparation. Predictions matched exactly on 2,000 training rows and the example. Eleven CLI checks passed, including comparison-policy preservation and overwrite refusal. The verification used the then-pending working tree; the finalized publication branch is `ridge-regression`. This reused installed dependencies; a clean dependency installation is not claimed.

No commit, push, real training, tuning or held-out scoring was performed during this archival cleanup. Word updates remain deferred.
