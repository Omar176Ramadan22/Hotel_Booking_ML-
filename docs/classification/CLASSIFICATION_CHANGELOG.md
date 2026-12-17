# Integration summary

## Changes
- `baseline_models/` became `baseline/<model>/`; tuned models moved to `tuned/<model>/`.
- Logistic Regression (baseline + locked tuned) brought from branch `logistic-reg`; Random Forest (baseline + locked tuned) from branch `random-forest`.
- One shared `preprocessing.get_data(profile)`. The `random_forest` profile keeps that branch's feature list (no `TotalOfSpecialRequests`) and data source, so its split is unchanged.
- The duplicated `common.py`, `preprocessing.py`, `utils.py`, `config.py` copies from the branches were merged into single shared files.
- Stacking: same meta-learner, `predict_proba` stacking and grouped 3-fold CV. Its LR and RF bases are now the tuned models from their branches (the old ones had been deleted from `main`). Grouping still hashes the original primary features.
- Saving is centralized in `train.py`; each artifact includes a `BookingInput` step for raw input. `run_all` now only reports.
- The old `predict.py` (tied to timestamped run folders) is replaced by `joblib.load` + `src/inference/gui_classification.py`.
- PCA/LDA comparison uses the branch LR estimator, as the old `main` LR no longer exists.
- Dataset fingerprint checks for LR/RF normalize line endings (the recorded hashes came from a CRLF copy).
- `.gitignore`: exceptions for the five artifacts and the locked roster CSVs, otherwise git would skip them.

## Moved or removed
- `feature_importanceall.py/*` moved next to their models. `tuned_xgboost_importance` referenced an undefined `TUNED_PARAMS` and never ran; kept unmodified as `tuned/xgboost/tuned_xgboost_importance.unfinished`.
- Root `xgb_importance_*.png` moved to `outputs/figures/xgboost/`.
- Removed: a byte-identical duplicate output folder, empty `src/evaluation` and `src/tuning` placeholders.
- Not brought over: branch notebooks, historical RF search scripts that depend on evidence files not in the repo, and unused LR experiment transforms / validation wrappers. They remain in their branches.

## Verification (executed)

Reference outputs were produced by running the unmodified code of each branch first, with the same package versions, then compared with the integrated code. Positive-class and negative-class probabilities were compared.

| Check | Rows compared | Max abs. difference |
|---|---:|---:|
| XGBoost baseline, val + test | 15,913 | 0 |
| XGBoost tuned, saved joblib, val + test | 15,913 | 0 |
| MLP baseline, val + test | 15,913 | 0 |
| MLP tuned, saved joblib, val + test | 15,913 | 0 |
| Random Forest baseline, val + test | 15,912 | 0 |
| Random Forest tuned, saved joblib | 53,042 | 0 |
| Logistic Regression baseline vs original refit | 37,130 | 0 |
| Logistic Regression baseline vs joblib shipped in branch | 37,130 | 4.7e-14 |
| Logistic Regression tuned vs original refit | 37,130 | 0 |
| Logistic Regression tuned, saved joblib, raw CSV input | 37,130 | 0 |
| Logistic Regression tuned vs joblib shipped in branch | 37,130 | 4.5e-12 |
| Stacking internal CV folds vs original splitter | 37,129 | identical |

Also executed: all modules import; all five artifacts trained, reloaded, `predict` and `predict_proba` called; `run_all` completed end to end; the 70 existing tests pass (70/70 on original `main` too).

## Not verified
- Stacking predictions have no bit-for-bit reference: the original could not run on `main` once its LR and RF were deleted. Its new scores: validation F1 0.6653 / ROC-AUC 0.8608, test F1 0.6710 / ROC-AUC 0.8580.
- Long optional scripts were import-checked or moved but not run in full: `tuned/mlp/feature_selection.py`, `baseline/xgboost/feature_importance.py`.
- Tested on Linux with Python 3.13; not run on Windows or macOS.

## Notes for the team
1. LR and RF were locked on a different split from XGBoost/MLP/Stacking. Compare models with `run_all`, not by scoring the saved files on one test set.
2. `TotalOfSpecialRequests` (LR, RF, XGBoost, MLP) and `Agent`/`Company` (LR, hence Stacking) may not be known at booking time. This is inherited from the original work and was not changed. Worth checking for leakage.
3. `main.py predict` is the older CLI and expects `artifacts/classification_optuna/`; it was left as it was.

## Update
- Logistic Regression (baseline and tuned) and tuned Random Forest now print Train/Validation/Test scores when run. Tuned scores match the metrics published in their branches. Fitting is unchanged.
- Added `tuned/xgboost/feature_importance.py`: the older working script, with `TUNED_PARAMS` restored from commit `74ea485` and the import path fixed.

## Update 2 (requested behavior changes)
- XGBoost, MLP and Stacking now read `notebooks/data/H2_clean.csv` instead of `data/H2.csv`, and were retrained. The bit-for-bit comparison above applies to the earlier version of these three; LR and RF are unchanged.
- Tuned MLP search changed to keep the Train-CV gap under 2% (smaller network, stronger L2, gap penalty). Selected on CV only. Train-CV gaps: Accuracy 0.60, F1 1.29, Precision 1.47, Recall 1.13, ROC-AUC 0.89 (percentage points). Test F1 is 0.552 (was 0.607 before).
- Decision threshold is 0.50 for all five; checked that `predict()` equals `predict_proba >= 0.5` on the train, validation and test rows of each saved model.
- Baselines' hyperparameters were not changed.

## Placement in the team repository
- Classification code lives in `src/classification/` (self-contained, like `src/clustering/`).
- `examples/gui_inference.py` -> `src/inference/gui_classification.py` (+ sample JSONs in `src/inference/examples/`); only its project-root path changed.
- `reports/*` -> `outputs/reports/classification/`; `OUT` in `tuned/mlp/feature_selection.py` updated to match.
- Root-level `test_classification_preprocessing.py` -> `tests/`.
- Root-level importance PNGs -> `outputs/figures/xgboost/`.
- Not carried over: `preprocessing_output.txt` (UTF-16 error log), timestamped `outputs/classification_optuna_*` run folders (regenerated by each run), and the classification repo's `.gitignore` (it ignored `*.csv`, which would hide the team's data).
