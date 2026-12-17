# Ridge Phase 2 search and candidate

The original Ridge remains unchanged. A separate candidate was selected on training-side grouped CV and saved for the later deployment comparison; deployment has not been changed.

## Protocol

- Existing `prepare_training_data` and `get_pipeline` are reused unchanged.
- Original numeric degree remains 2; feature selection, imputation, encoding and scaling are unchanged.
- Search alpha only: loguniform from 0.000001 to 100, 15 RandomizedSearchCV configurations, seed 42.
- Three grouped selection folds, no search refit, n_jobs=1, return_train_score=True, error_score="raise".
- Select lowest mean validation RMSE, then compare original and selected settings on the same five grouped folds.
- Fit one fresh selected pipeline on all 41,867 original training rows after comparison.

The reference scripts were read from `xgboost-rf-phase2` at commit `84ffa95c8a5386c872bdbbc6e52b12ae37a6ce0d`. Shared code/configuration matched locally. Both saved Phase 2 XGBoost and Random Forest training OOF files matched training membership, labels and all comparison folds. See `ridge_phase2_reference.json` and `ridge_protocol.json`.

The peer search scripts do not contain candidate artifact saving. The existing common project helpers `write_training_limits` and `write_metadata` were therefore used, without changing those helpers. No Phase 2 tree artifact was recreated.

## Selected recipe

- `model__alpha`: 0.00004997040685255814
- `preprocess__encode__num__polynomial__degree`: 2
- `model__random_state`: 42
- Best three-fold search RMSE: 19.839096147885044.

Five-fold comparison (mean fold scores; sample SD, ddof=1):

- Original tuned: RMSE 19.77854895746052; RMSE SD 0.3423687897308868; MAE 13.634122444620914; R2 0.7505151268296806.
- Phase 2 candidate: RMSE 19.778203619320006; RMSE SD 0.34187435142589534; MAE 13.632040798388445; R2 0.7505239836096351.

The RMSE improvement is only about 0.000345, a negligible development-CV gain. It is not evidence of a meaningful deployment improvement. Repeated work on the same training pool and the three/five-fold protocol are not nested or independent validation. No held-out partition was predicted or scored.

## Files

- `ridge_search_summary.json`: method, grid/distribution, original/selected parameters and search score.
- `ridge_selected_params.json`: complete selected pipeline parameters.
- `ridge_search_trials.csv`: all 15 configurations, mean scores and each selection-fold RMSE.
- `ridge_comparison_folds.csv`: ten reporting rows, five per configuration.
- `ridge_comparison_summary.json`: schema matching the peer scripts. Error scores retain sklearn's negative scorer convention.
- `ridge_comparison_results.csv`: positive RMSE/MAE values for readable comparison.
- `ridge_grouped_cv_comparison.png`: paired reporting-fold RMSE plot.
- `ridge_fold_membership.csv`: training-row reporting-fold assignments.
- `ridge_protocol.json`, `ridge_phase2_reference.json`: protocol and cross-branch evidence.
- `ridge_candidate_verification.json`: artifact, parameter, row-count and preservation checks.

In the peer-compatible JSON, `test_mae`, `test_rmse` and `test_r2` mean CV validation metrics from sklearn, not held-out data. The historical production CSV's population SD differs from this Phase 2 sample SD.

## Saved candidate

- `artifacts/phase2_candidates/regression_ridge_phase2_candidate.joblib`
- `artifacts/phase2_candidates/regression_ridge_phase2_candidate.bounds.json`
- `artifacts/phase2_candidates/regression_ridge_phase2_candidate.joblib.meta.json`

All three files were generated and verified. The metadata records 41,867 training rows, seed 42, installed versions and the selected settings. The small Ridge candidate and its matching bounds/metadata are included in this handoff by explicit request. Other trained artifacts remain excluded by the existing ignore policy. Original models, metadata/bounds where present, recipe JSON, production CSV results and PCA outputs are unchanged.

## Reproduction and tests

`phase2_ridge_search.py` is the separate entry point. It refuses existing result/candidate paths rather than overwriting them. Use new `--output-dir` and `--artifact` paths for an intentional rerun. Optional `--reference-oof` arguments accept the saved training OOF files for membership verification. Do not rerun merely to read results.

Three new focused tests passed. The safe suite passed 166 tests, with four deliberate exclusions: real-data model training, both real H2 end-to-end preprocessing variants, and the real-config population/split/CV test. Those cases would train finalized models or construct held-out partitions. Synthetic tests verify fresh estimator creation, fold-only fits, a single final full-training fit, reference alignment, artifact roundtrip and overwrite protection.

Ridge now has baseline, original tuned and Phase 2 versions locally. The Phase 2 XGBoost and Random Forest candidate joblib files are not present in this checkout; their artifacts must be supplied before claiming a complete nine-artifact deployment inventory. This search did not change deployment or merge the Phase 2 tree branch. The handoff commit contains only the Ridge Phase 2 files.
