# Finalized Ridge Regression

## Model and purpose

Predict ADR for positive-rate City Hotel H2 bookings using permitted booking-creation inputs. The finalized Ridge is the original tuned pipeline with alpha=0.0001 and numeric polynomial degree=2. The baseline uses alpha=1 and degree=1. XGBoost remains the project's default regression predictor; Ridge is one of the required model families.

Ridge fits a linear combination of the transformed features with an L2 coefficient penalty. Degree 2 includes numeric main effects, squares and pairwise numeric interactions. It is nonlinear in the original inputs but linear in its coefficients.

## Pipeline and feature policy

The fitted pipeline combines BookingFeatureBuilder, ColumnTransformer and Ridge. Numeric columns use median imputation, PolynomialFeatures and StandardScaler. Categorical columns use Unknown imputation and dense one-hot encoding with min_frequency=50. The top 20 agents are learned inside each fitting partition. Outcome/later-event columns are excluded using an explicit allowlist.

See [methodology](METHODOLOGY.md) for cleaning counts, allowed features, grouping and leakage controls. Pipeline diagrams in the Desktop Word report illustrate the implemented sequence; they are explanatory graphics, not new model results.

## Baseline and tuned results

Recorded mean five-fold grouped CV:

- Baseline: RMSE 20.779634, MAE 14.684258, R2 0.724615.
- Tuned final: RMSE 19.778549, MAE 13.634122, R2 0.750515.

Recorded full-training fit:

- Baseline: RMSE 20.704250, MAE 14.631549, R2 0.726720.
- Tuned final: RMSE 19.573521, MAE 13.518589, R2 0.755755.

Historical held-out results, copied from the existing metrics CSV without a new evaluation:

- Baseline: RMSE 21.306416, MAE 14.864086, R2 0.705101.
- Tuned final: RMSE 20.147087, MAE 13.734029, R2 0.736320.

The baseline/tuned comparison changes both alpha and degree, so it does not isolate the contribution of each. CV metrics are mean fold scores; the pooled original OOF RMSE, 19.780913, uses a different aggregation. Full-training metrics are not mean training-fold metrics.

## Tuning protocol

The recorded grid contains alpha values [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100] and degrees [1, 2]: 16 settings. The objective is lowest CV RMSE. Historical Ridge selection and reporting both used the same five grouped folds, not the later three/five-fold protocol used for the tree models. This is not nested CV and its score can be optimistic. The JSON stores the chosen recipe and grid; it does not store the complete original per-trial score table.

The Ridge holdout had previously been inspected, with a search-range extension following a training-CV boundary optimum. It must not be described as completely blind. Preserve these historical metrics; do not use repeated held-out scoring to make new modeling decisions.

## Diagnostics and limitations

The original actual-versus-predicted and residual plots use training-side grouped OOF predictions; 6,000 of the 41,867 bookings are displayed. They are not held-out plots. Four raw OOF predictions were negative. Prediction clips finite negative outputs to zero with a warning, while stored metrics use raw outputs.

Large coefficients can compensate across correlated main/polynomial terms. Binary squares and one-hot families can be redundant. Ridge regularization permits estimation but does not make individual coefficients causal. Interpret prediction behavior and metrics alongside coefficients.

The model does not establish reliable future-year extrapolation. Public validation rejects out-of-range inputs, unknown categories and inconsistent dates/weeks. Arrival support ends on 2017-08-31. Marginal bounds do not guarantee support for every accepted combination.

## PCA decision

The separate required PCA comparison worsened Ridge CV RMSE from 19.778549 to 21.465835 and XGBoost from 14.400593 to 18.703876. The finalized predictors therefore retain their original representations. See [PCA findings](PCA_FINDINGS.md).

## Prediction and reproduction

Normal prediction loads the saved tuned Ridge without fitting:

```powershell
python main.py predict --task regression --model ridge --input data/example_booking.json
```

When artifacts are missing, optional refit creates fresh unfitted components, applies fixed stored settings and fits the original training rows only:

```powershell
python main.py refit --task regression --model ridge --output-dir <external-folder>
```

Neither command is needed to read this report. No training, prediction or evaluation was run for this documentation update.

## Primary evidence

- `outputs/tables/regression_cv_results.csv`
- `outputs/tables/regression_test_results.csv`
- `outputs/results/regression_ridge_best_params.json`
- `outputs/results/regression_ridge_diagnostics.json`
- `outputs/figures/ridge_cv_actual_vs_predicted.png`
- `outputs/figures/ridge_cv_residuals.png`
- `src/regression/models.py`, `src/regression/train.py`, `src/preprocessing/pipeline.py`

The original finalized model, settings, artifacts, bounds and results remain unchanged.

## Phase 2 handoff

The separate alpha-only search used 15 configurations, three grouped selection folds and the same five grouped reporting folds. Numeric degree stayed 2. Selected alpha was 0.00004997040685255814; candidate CV RMSE 19.778203619320006, MAE 13.632040798388445 and R2 0.7505239836096351. The improvement of 0.00034533814051229683 RMSE is negligible. No Ridge candidate holdout scores were generated. The original Ridge remains available; the project-wide default is now XGBoost Optuna Trial 10 under the approved gap-constrained policy. See [readiness](REGRESSION_READINESS.md).
