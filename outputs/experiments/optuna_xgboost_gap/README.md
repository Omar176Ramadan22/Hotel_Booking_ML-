# Gap-gated Optuna experiment for XGBoost

This implements the requested development policy: calculate the mean positive training/validation RMSE gap on the frozen five grouped folds; start Optuna only when this gap exceeds 1 ADR unit. The threshold is a project rule, not a universal statistical definition of overfitting. Trial 10 was later explicitly approved as the default under this policy; the search-stage protocol and numerical evidence below remain unchanged.

## Workflow and objective

`optuna_xgboost_gap.py` uses the existing pipeline and selected Phase 2 recipe. It retains the original 41,867 training rows, feature/cleaning policy and preprocessing, verifies group separation and exact validation membership, and fits fresh preprocessing/model objects inside each fold. It does not load a fitted model for training, read held-out partitions, or run an evaluator.

For each fold, gap = max(0, validation RMSE - fitting RMSE); the constraint uses the mean of those five positive gaps. A negative raw difference contributes zero. This definition is not necessarily identical to subtracting the two overall means when some raw fold differences are negative. It is a mean-gap constraint, not a requirement that every fold gap is at most 1.

The reference gap was 6.319305084629143, triggering the search. Optuna 5.0.0 ran 15 trials sequentially using `TPESampler(seed=42, n_startup_trials=5)`. The first three predefined anchors had (depth, child weight, lambda, alpha, trees): (3,40,20,1,200), (6,80,20,1,200), (4,20,10,0.1,400).

The objective remains mean validation RMSE. Optuna receives a native constraint value `mean_gap - 1`; positive values are infeasible. Final selection explicitly takes the minimum CV RMSE among feasible completed trials, with MAE then gap as tie-breaks. This uses a constraint rather than an arbitrary weighted penalty. If no feasible trial exists, the script reports that outcome and saves no candidate. If the initial gap is already within the threshold, it skips Optuna.

Search space:

- max_depth: integer 2 to 8.
- min_child_weight: log-scaled integer 5 to 100.
- reg_lambda: loguniform 1 to 100.
- reg_alpha: 0, 0.1, 1 or 10.
- n_estimators: 100, 200, 300, 400 or 500.

Other parameters stayed fixed, including learning_rate 0.06178509299200951, subsample 0.8835558684167137 and colsample_bytree 0.6873761748867334. There were 80 CV fits (five reference fits plus 15 times five trial fits), followed by one fresh full-training fit of the best feasible experimental candidate. The budget and threshold were not expanded after seeing results.

## Results and accuracy cost

Current Phase 2 reference: training-fold RMSE 7.839575132357247, CV RMSE 14.15888021698639, CV MAE 8.29278786706934, CV R2 0.8721516815095182 and mean gap 6.319305084629143.

Twelve of the 15 trials satisfied the mean-gap rule. Best feasible trial, numbered 10 (the eleventh trial):

- max_depth: 7.
- min_child_weight: 66.
- reg_lambda: 82.44713815687852.
- reg_alpha: 1.
- n_estimators: 200.
- Training-fold RMSE: 15.724300807194094.
- CV RMSE: 16.438559551577253; fold sample SD 0.37628659935602743.
- CV MAE: 10.463124483161689.
- CV R2: 0.8276445289796467.
- Mean gap: 0.7142587443831602, meeting the chosen threshold.
- Maximum single-fold gap: 1.466812356822798; the mean constraint does not imply every fold passes.

CV RMSE worsened by 16.10% versus the fresh reference. The small gap was achieved with much worse training and validation performance. This is an accuracy/capacity trade-off and a possible underfitting concern, not proof of better generalization or elimination of overfitting. The smallest-gap trial was even worse, with CV RMSE 18.866761742173704. The best unconstrained trial had CV RMSE 14.447689565514295 and gap 4.207607972722793, so it was excluded by the policy.

The initial deployment choice remained unchanged while this trade-off was reviewed. The user subsequently confirmed TA approval to prefer Trial 10's gap-constrained policy despite lower accuracy. It is the minimum-CV-RMSE feasible trial, not the minimum-gap trial. The finite search found the best feasible trial within its budget, not a global optimum. Do not silently relax the threshold or add trials to chase a preferred conclusion.

## Saved evidence

- `protocol.json`: original recipe, fixed search ranges, seed, budget, constraint and training hash.
- `fold_membership.csv`: frozen validation membership.
- `baseline.json`: training-side reference metrics.
- `trials.csv`: all 15 trial metrics, parameters and feasibility flags.
- `fold_results.csv`: all 80 fold-level records.
- `selection.json`: selected feasible trial, best unconstrained trial and limitations.
- `gap_vs_cv.png`: trade-off figure, with the threshold and selected trial labelled.
- `verification.json`: membership, artifact/parameter checks, protected-file verification and example prediction.

The ignored experimental bundle is `artifacts/experiments/optuna_xgboost_gap/regression_xgboost_gap_candidate.joblib` with `.bounds.json` and `.joblib.meta.json`. It is fitted only on training rows; metadata records the recipe, software versions, row membership and experimental status. The supported example predicted ADR 126.90596008300781; that is an example, not an accuracy score. At the search stage no held-out score was computed; the later explicitly authorized evaluation is recorded below.

## Later explicitly authorized held-out evaluation

After the search and recipe were fixed, the user requested evaluation of this exact saved candidate. The command `python main.py evaluate --task regression --model-id xgboost_optuna_gap_candidate` loaded it without fitting and evaluated the same historical held-out population once. It saved `outputs/phase2_analysis/heldout/xgboost_optuna_gap_candidate_test_results.json` and a separate metric-summary CSV, leaving all older results unchanged. An existing result record prevents repeating the evaluation.

- Full-training RMSE: 15.635841201580249; MAE 9.932288254611136; R2 0.8441413889342652, on 41,867 rows.
- Held-out RMSE: 16.5875544859226; MAE 10.369738589047497; R2 0.8212621309455381, on 10,453 rows.
- Full-training/held-out RMSE gap: 0.9517132843423504. Recorded mean training/validation fold gap remains 0.7142587443831602; these are different comparisons.
- Negative held-out predictions: 0; metrics used raw outputs with no clipping or inference-range filtering.

The result is not independent blind validation: the holdout had already been inspected before this development. A gap below 1 does not prove the absence of overfitting, and this candidate remains less accurate than the previous version in the recorded comparisons. No parameters were adjusted after scoring. Later, the user explicitly confirmed the TA's gap-policy preference and changed the deployment default. This chronology must remain disclosed. Earlier protocol/selection/verification flags describe the search stage, not the later evaluation or promotion. The safe suite after evaluation passed 189 tests with four real-data cases deselected. Desktop reports were not edited.

## Running and tests

```powershell
pip install -r requirements-optuna.txt
python optuna_xgboost_gap.py
```

Optuna 5.0.0 was already installed for this run; no package was installed or upgraded. It is an optional experimental dependency, not a requirement for ordinary prediction. The script runs only when explicitly requested, never automatically from prediction or held-out evaluation. Existing output directories/artifact files are refused; deliberate reproduction requires new `--output-dir` and `--artifact` locations. `--gap-threshold` defaults to 1 and `--trials` to 15, with a maximum budget of 15.

Six new tests cover gap calculation, feasible-only selection, fresh fold-only fitting, conditional search, no-feasible handling, candidate/metadata saving, overwrite refusal and absence of holdout access. The safe suite passed 191 tests with the same four real-data cases deselected. Checksums confirmed 148 pre-existing protected files unchanged, including current artifacts, held-out results, comparison tables, model code, configuration and other tasks. No commit or push was performed.

This is development after the historical holdout was inspected. Repeated use of the same folds makes these selection scores optimistic; they are not nested CV or independent final validation. Meeting a gap threshold does not validate future-year extrapolation. The previous model and its scores remain preserved and must not be attributed to Trial 10.

## Current deployment and reproducibility

`outputs/results/regression_deployment_selection.json` explicitly approves Trial 10 and pins the selection-recipe checksum. The main comparison CSV now has the original nine versions plus this tenth row, with only Trial 10 selected. Its rule is minimum CV RMSE among feasible saved Optuna trials under mean gap <= 1. Regenerating the comparison respects this approved policy rather than returning to the lowest-error historical model. Held-out results are informational and are not optimization inputs; approval nevertheless occurred after the holdout had been inspected, so it is not blind selection.

Ordinary `python main.py predict --task regression --input data/example_booking.json` now loads the Trial 10 artifact directly. Explicit old model IDs and original model names remain available. Inference never runs Optuna or fits a model. The artifact's creation-stage experimental flag is retained for provenance; the approved deployment file records its current role.

For a missing artifact use `python main.py refit --task regression --model xgboost --stage optuna_gap_candidate`. This optional command uses the pinned parameters, fresh objects and original training rows only; it does not require Optuna or load fitted models/held-out records. It refuses overwriting existing files. For intentional reproduction use a new `--output-dir`. Do not rerun the search to recreate a missing saved model.

Promotion added four synthetic tests and passed the safe suite with 193 tests and four deselected. No real model fitting, held-out scoring, artifact/parameter changes, commit or push occurred during promotion.
