# Final Ridge, methodology and PCA

Read these documents in order:

1. [Methodology and leakage audit](METHODOLOGY.md): data, cleaning, feature policy, grouped splitting and preprocessing.
2. [Finalized Ridge report](RIDGE_FINAL_REPORT.md): baseline/tuned results, recorded tuning, diagnostics, prediction and limitations.
3. [PCA findings](PCA_FINDINGS.md): original/scaling/PCA comparison for Ridge and XGBoost.

The original tuned Ridge remains preserved: alpha=0.0001 and numeric degree=2. A separate Phase 2 candidate is available; it did not overwrite the original. The comparison CSV now selects `xgboost_optuna_gap_candidate` (Trial 10) under the approved mean-gap <= 1 policy. The nine earlier model versions remain available; the default is a tenth comparison row. See [regression readiness](REGRESSION_READINESS.md).

Existing numerical evidence and diagnostic figures remain under `outputs/tables/`, `outputs/results/`, `outputs/figures/` and `outputs/experiments/pca/`. PCA is retained because the specification requires a comparison; a worse result is still a valid finding.

The concise illustrated Word report is saved outside the repository on the Desktop. Historical supplementary work is backed up outside the repository and is not required to run or explain the finalized implementation.

Before submission, verify installation and artifact availability, add actual member contributions/submission revision, integrate the teammate's model chapters, and rehearse the CLI. Do not repeat tuning or held-out evaluation for presentation preparation.
