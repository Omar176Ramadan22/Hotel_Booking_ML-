# Regression methodology and leakage audit

This document describes the finalized regression workflow. See [Ridge report](RIDGE_FINAL_REPORT.md) and [PCA findings](PCA_FINDINGS.md).

Current deployment is Optuna Trial 10, `xgboost_optuna_gap_candidate`: lowest CV RMSE among the saved Optuna trials satisfying mean positive training/validation RMSE gap <= 1. This TA-approved gap policy replaces the former lowest-error-only default. It does not change data preparation or any saved model weights. The choice was explicitly confirmed after historical holdout results were viewed, so it is not blind model selection.

Phase 2 used 15 search configurations per algorithm with three grouped selection folds and five grouped reporting folds, restricted to the original training partition. All nine model versions are recorded in the comparison CSV. After fixing the choice, selected XGBoost Phase 2 received one authorized final evaluation: held-out RMSE 14.320369582481002, MAE 8.210412049212776 and R2 0.8667827991760935. This used the previously inspected historical holdout, not a blind test. No model changes followed the score. See [verification and comparison limitations](REGRESSION_READINESS.md).

## Dataset, prediction point and population

Use City Hotel H2 only: historically 79,330 rows and 31 source variables, with arrivals from July 2015 to August 2017. Predict ADR at the assumed booking-creation point using requested booking details and prior guest history. Source snapshots do not prove all permitted fields retain their original values; confirm their timing before deployment.

The positive-ADR regression population excludes zero-price bookings. Accuracy does not automatically generalize to excluded bookings or future conditions.

## Fixed cleaning rules

The active regression loader is `src/data/load.py`. Historical sequential counts:

- Normalize whitespace, missing markers and ID spelling: 79,330 rows remain.
- Remove 25,902 exact duplicates: 53,428 remain.
- Remove one ADR above 1,000: 53,427 remain.
- Remove negative ADR: no rows removed here.
- Remove 154 bookings with no guests: 53,273 remain.
- Remove 231 bookings with no nights: 53,042 remain.
- Restrict regression to ADR > 0: exclude 722 rows, leaving 52,320.

These counts are recorded audit evidence, not a newly run audit. Fixed thresholds and exclusions are team assumptions. Exact duplicates may include legitimate separate reservations because no unique booking ID is available. High ADR or zero-night bookings are not universally invalid.

`src/preprocessing/cleaning.py` is the parallel YAML-based implementation used elsewhere, not the direct loader for the finalized Ridge path.

## Allowed features and missingness

Numeric: LeadTime, ArrivalDateYear, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, HasAgent and HasCompany.

Categorical: ArrivalDateMonth, Meal, Country, MarketSegment, DistributionChannel, ReservedRoomType, DepositType, CustomerType and the fold-learned AgentTop category.

BookingFeatureBuilder replaces raw Agent/Company with presence flags and learns the top 20 agents. Missing agents become None in AgentTop; non-top agents become Other. Missing Children is fixed to zero and Country to Unknown. Remaining numeric missingness uses fitting-partition medians and categorical missingness uses Unknown. Fixed defaults are assumptions, not learned facts.

## Exclusions and reasons

- ADR: regression target, never an input or grouping variable.
- IsCanceled, ReservationStatus, ReservationStatusDate: future outcomes/final status information.
- AssignedRoomType: later room assignment can reveal a decision related to price.
- BookingChanges, DaysInWaitingList: may accumulate after the prediction point.
- RequiredCarParkingSpaces, TotalOfSpecialRequests: excluded by the default timing policy because they may be added later.
- Raw Agent, Company: identifiers are replaced rather than treated as numeric quantities.

## Pipeline

Numeric branch: median imputation, degree-2 polynomial main/squared/interaction terms, then StandardScaler for finalized tuned Ridge. Categorical branch: Unknown imputation and dense one-hot encoding, min_frequency=50. Unlisted columns are dropped. Preprocessing and Ridge are fitted together inside the Pipeline.

Learned medians, top-agent lists, categories, rare-category counts and scales are fitted on each fitting fold only. Validation rows are transformed with those fitted objects. The final pipeline fits on original training rows only; normal inference loads it without fitting.

## Grouping and split

`src/data/groups.py` builds canonical keys from permitted inputs using HasAgent/HasCompany flags instead of raw IDs. AgentTop is omitted because it is learned. Targets and outcomes do not enter keys. Equal keys receive equal SHA-256 group IDs; these hashes are not model features or proof of customer identity.

GroupShuffleSplit uses seed 42 and a 0.2 group holdout fraction. Historical membership is 41,867 training rows and 10,453 held-out rows. A fraction of groups need not equal the same fraction of rows. GroupKFold keeps every group on one side of each fitting/validation split.

The original Ridge used five grouped folds for both tuning and reporting. Configuration also supplies three tuning folds for later models, but that does not change Ridge's historical protocol. `prepare_training_data` reproduces training membership without constructing held-out feature/label partitions. Reading raw data to recover membership is distinct from using the held-out partition to make modeling decisions.

## Leakage audit and limitations

The allowlist excludes known outcome/later fields, learned preprocessing stays inside folds, and group keys exclude the target. These controls address feature leakage, preprocessing leakage and a form of input overlap.

Historically, rare-category pooling produced 23 held-out encoded rows matching training representations. This is recorded evidence, not rechecked here. Group separation does not guarantee customer independence, encoded-vector separation or future-time generalization.

Tuning/reporting reuse of folds is not nested CV. The Ridge holdout was previously inspected; its scores are not a completely blind final evaluation. The recorded search-range extension was motivated by a training-CV boundary optimum, and this history remains disclosed.

## Prediction support and PCA

Prediction checks categories, numeric ranges, guest/night totals and calendar/week consistency. Categories are normalized before matching fitted spellings. Unsupported arrival years after 2017 are rejected. Finite negative predictions are clipped with a warning; historical metrics use raw outputs.

PCA is a separate training-fold-fitted comparison for the original Ridge and XGBoost recipes. It is not in production prediction. See [PCA findings](PCA_FINDINGS.md).

## Source files

`src/data/load.py`, `src/data/groups.py`, `src/data/split.py`, `src/data/training.py`, `src/data/preparation.py`, `src/features/columns.py`, `src/features/booking_features.py`, `src/preprocessing/pipeline.py`, `config.yaml` and `outputs/results/regression_ridge_best_params.json`.
