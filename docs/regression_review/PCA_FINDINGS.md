# Existing PCA experiment: Ridge and XGBoost

This review documents existing evidence; PCA was not rerun and no finalized model was modified. The original finalized Ridge remains in use without PCA; all numerical PCA evidence is retained. See [the final Ridge report](RIDGE_FINAL_REPORT.md).

## Design

Read `src/regression/pca_experiment.py` and `outputs/experiments/pca/protocol.json`. The experiment used the existing 41,867 training bookings and fixed five grouped folds.

For each model, three representations were compared:

1. Original finalized representation and fixed selected model parameters.
2. The same representation with an additional full-column StandardScaler as a control.
3. The same full-column scaler followed by PCA retaining at least 95% training-fold variance.

All feature building, imputation, encoding, scaling and PCA were fitted inside the training portion of each fold. Components were chosen from training-fold variance, not validation labels. There was no model retuning or held-out scoring. The original encoder produces dense output, so sklearn PCA with full SVD was used directly; TruncatedSVD was not substituted.

The full-column scaling control matters because the original Ridge scales numeric terms but not one-hot indicators; the tree model originally uses no scaler. The control distinguishes scaling effects from dimensionality reduction. StandardScaler centers and scales the complete dense representation before PCA.

The 95% threshold was a fixed, target-independent compression rule, not an accuracy optimum discovered by testing many component counts. It gives substantial dimensionality reduction while preserving most scaled input variance, but retained variance is not retained predictive information. No new component search is needed to make PCA appear beneficial.

## Recorded results

Mean five-fold metrics from `outputs/experiments/pca/summary.csv`:

- Ridge original: RMSE 19.77854895746052, MAE 13.634122444620917, R2 0.7505151268296806.
- Ridge scaling control: RMSE 19.778523616358704, MAE 13.634106657351571, R2 0.7505157967132478.
- Ridge PCA: RMSE 21.465834888295387, MAE 15.131234676814262, R2 0.7060276645280872.
- XGBoost original and scaling control: RMSE 14.400593016645137, MAE 8.642966070034698, R2 0.8677432069725579.
- XGBoost PCA: RMSE 18.70387625105379, MAE 12.53421932129578, R2 0.7769045290678616.

Ridge reduced 219-221 encoded features to 114-116 components, retaining mean variance 0.9513081306462166. XGBoost reduced 114-116 features to 88-90 components, retaining 0.9537965541425899. Counts vary because the encoder is learned separately in each training fold.

Recorded mean PCA fit times were 3.9641616000000797 seconds for Ridge and 12.699878200000239 seconds for XGBoost; prediction times were 0.08624242000005325 and 0.15307305999995152 seconds. These are historical machine-specific measurements, not guaranteed deployment timings.

## Interpretation

PCA worsened both models in this experiment. Retaining high input variance does not guarantee retention of the features most useful for predicting ADR. For XGBoost, rotating the representation can also make useful axis-aligned splits harder to express; this is a plausible explanation rather than a measured causal decomposition.

Keep the original representations for the finalized predictors. A worse PCA result still satisfies an honest comparison; there is no need to tune until PCA wins. These findings apply to the saved recipes and threshold, not all possible PCA settings. The scaling-control difference for Ridge is negligible and does not justify replacing the original model.

## Evidence and figures

- `outputs/experiments/pca/fold_results.csv`: per-fold metrics, dimensions, retained variance and timings.
- `outputs/experiments/pca/summary.csv`: six mean result rows.
- `outputs/experiments/pca/explained_variance.csv`: retained training-fold cumulative variance curves.
- `outputs/experiments/pca/explained_variance.png`: original-quality variance figure.
- `outputs/experiments/pca/cv_comparison.png`: mean RMSE and fold sample standard deviation.

The saved variance curves stop at the retained components; they are not complete spectra beyond 95%. PCA summary SD uses sample standard deviation, whereas production CV tables use population standard deviation. Pooled out-of-fold RMSE and mean fold RMSE are different aggregations and must not be silently substituted.

The saved fold results show worse RMSE for PCA than the original representation in all five folds for each model. The figures are training-fold variance and training-side grouped-CV comparisons, not held-out plots. For the Word report, use the explained-variance figure to justify retained dimensions, then the performance figure and summary metrics to explain why compression was not adopted.

Suggested performance-figure caption: "Mean five-fold grouped-CV RMSE for the original representation, full-column scaling control and 95%-variance PCA. Error bars show sample standard deviation across training-side validation folds. All learned transforms are fitted inside each training fold; no held-out scores are used."

Suggested variance-figure caption: "Cumulative explained variance of the retained PCA components, fitted separately in each grouped training fold. The dashed line marks the predefined 95% threshold; curves end at each fold's retained component count."

This is the regression PCA comparison for two supervised models. It does not complete the separate classification original/PCA/LDA requirement.

These results use the original Ridge and XGBoost recipes, not later Phase 2/Optuna candidates. Current deployment is XGBoost Optuna Trial 10 without PCA. Its own with/without-PCA comparison was not run. Do not relabel the original PCA evidence as a new candidate experiment.
