# Booking cancellation classification

## Data and evaluation

The classification task predicts cancellation at booking creation using City Hotel H2. The cleaned dataset contains 53,042 bookings. The stratified grouped split assigned 37,128 bookings to training, 5,305 to validation, and 10,609 to holdout. No normalized primary-input group crosses these splits. Three grouped folds within training were shared across model families. The preprocessing pipeline learns imputation, encoding, and scaling inside each training fold.

Reservation outcome fields, assigned room, booking changes, waiting-list duration, parking, special requests, identifiers and their flags, and ADR are excluded from primary model inputs. ADR is an additional sensitivity experiment. The selected model uses reserved room and booking-time fields, including deposit type under the assumption that it is recorded at creation. Total guests is calculated from adults, children, and babies.

## Model comparison

The validation metrics in this table use threshold 0.50 for all candidates. Optuna ran six trials per classifier and selected each tuned configuration by mean grouped training CV F1. [All 18 trial configurations and scores](classification_optuna_trials.csv) and the [executed notebook](../../../notebooks/classification_optuna_grouped.ipynb) document the search and the PCA/LDA experiments.

| Model | Baseline validation accuracy | Baseline validation F1 | Tuned validation accuracy | Tuned validation F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 74.25% | 0.4392 | 68.95% | 0.5719 |
| Random Forest | 76.49% | 0.4785 | 67.86% | 0.6101 |
| XGBoost | 75.93% | 0.4441 | 76.49% | 0.5282 |

The notebook compares original features, PCA, and LDA for Logistic Regression and Random Forest using the same folds. This experiment kept the original representation in the deployment model.

## Deployment threshold

The operating policy maximizes validation accuracy subject to a minimum cancellation recall. A 65% recall floor was selected as a project operating assumption to catch roughly two-thirds of cancellations. The best option at each floor was the baseline Random Forest.

| Minimum recall | Threshold | Validation accuracy | Actual recall | Cancellations caught | False alerts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 60% | 0.4017 | 75.65% | 60.14% | 964 | 653 |
| **65%** | **0.3801** | **74.93%** | **65.19%** | **1,045** | **772** |
| 70% | 0.3567 | 73.03% | 70.06% | 1,123 | 951 |

Moving from 60% to 65% caught 81 additional cancellations at the cost of 119 extra false alerts. Moving from 65% to 70% caught another 78 at the cost of 179 extra false alerts. The deployed threshold of 0.3801 retains the middle policy.

## Grouped holdout

At threshold 0.3801, the baseline Random Forest achieved **74.07% accuracy**, **56.15% precision**, **64.51% recall**, **0.6004 F1**, **0.8087 ROC-AUC**, and **0.6549 average precision**. The recall floor was enforced on validation. The holdout recall was 0.49 percentage points below the floor.

| Actual class | Predicted not canceled | Predicted canceled |
| --- | ---: | ---: |
| Not canceled | 5,791 | 1,614 |
| Canceled | 1,137 | 2,067 |

The grouped holdout is part of H2, and the team previously viewed its result under a different threshold. This is a retrospective comparison with the new threshold selected on validation. The cancellation score is used for decisions at the stored threshold. Probability calibration for future bookings has not been established.

## Additional robustness checks

### Chronological sensitivity

A fresh Random Forest with the selected hyperparameters was trained on earlier bookings with known outcomes. Booking day was estimated from scheduled arrival minus LeadTime. The middle validation period was used to select an alternative threshold under the same accuracy and recall rule. Both thresholds were then applied to the same 10,705 later bookings. [H2 data description](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)

| Threshold policy | Threshold | Later accuracy | Later recall | Cancellations caught | False alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing demo threshold | 0.3801 | 43.76% | 96.66% | 3,042 | 5,916 |
| Chronological validation threshold | 0.7081 | 62.98% | 70.92% | 2,232 | 3,048 |

The chronological threshold reduced false alerts by 2,868 and detected 810 fewer cancellations. A majority-class decision would achieve 70.60% accuracy with zero cancellation recall on this later sample. Booking creation was approximated, and eligibility based on known outcomes excluded 4,137 earlier training rows and 4,976 middle validation rows. These exclusions can change the class mix. The experiment reuses H2 and the model was refitted on the earlier period, so the numerical thresholds apply to these particular model fits and evaluation conditions.

### Feature timing sensitivity

The H2 extraction procedure used booking change logs for some fields, so published values can reflect information updated after creation. The restricted variant removed guest counts and the derived guest total, stay durations, meal, reserved room type, and deposit type. Both variants used the same grouped folds and Random Forest settings. Each threshold was selected on grouped validation at a recall floor of 65%. [H2 extraction methodology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/#sec2)

| Inputs | Grouped validation accuracy | Recall | Cancellations caught | False alerts |
| --- | ---: | ---: | ---: | ---: |
| Full model inputs | 74.93% | 65.19% | 1,045 | 772 |
| Timing-restricted inputs | 73.99% | 65.13% | 1,044 | 821 |

The restricted model caught one fewer cancellation and produced 49 extra false alerts at nearly the same recall. This measures the model's sensitivity to the removed fields. A booking-creation snapshot would be needed to verify which values were available at prediction time.

### Final model decision

We retained the baseline Random Forest at 0.3801 for the course demo because it achieved the highest accuracy among the evaluated model and threshold combinations meeting the 65% recall floor on the original grouped validation set. The feature restriction produced a lower validation accuracy under that criterion. The chronological experiment showed that the threshold can behave differently across periods. Its exploratory threshold was chosen for a refitted model and has not been confirmed on an independent future dataset. The demo therefore continues to use the original grouped-validation operating policy. [Executed robustness checks](../../../notebooks/classification_optuna_grouped.ipynb)

## Limited review capacity

We compared the three baseline model rankings with a longest-lead-time rule and random review at budgets of 10%, 20%, and 30% of bookings. At each budget, every method receives the same number of reviews. Random review is represented by its expected counts. For the latest period the models were refitted on the same earlier chronological training sample. The full results are in [Notebook Section 21](../../../notebooks/classification_optuna_grouped.ipynb).

| Ranking at a 20% review budget | Grouped validation cancellations found | Grouped validation false alerts | Latest-period cancellations found | Latest-period false alerts |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 639 | 422 | 1,057 | 1,084 |
| Random Forest | 715 | 346 | 978 | 1,163 |
| XGBoost | 694 | 367 | 1,105 | 1,036 |
| Longest lead time first | 468 | 593 | 818 | 1,323 |
| Random (expected) | 320.6 | 740.4 | 629.4 | 1,511.6 |

The validation budget was 1,061 reviews. Random Forest found 715 cancellations, 247 more than the longest-lead-time rule. The latest-period budget was 2,141 reviews, and XGBoost found 1,105 cancellations compared with 978 for Random Forest. Random Forest tied XGBoost at the 10% grouped validation budget and found the most cancellations at 20% and 30%. On the latest period, Logistic Regression led at 10%, and XGBoost led at 20% and 30%. These counts describe ranking performance on the sampled bookings. They do not estimate how many cancellations an intervention would prevent.

### Cost sensitivity of the 65% recall floor

Suppose one false alert costs one unit and one missed cancellation costs r units. Estimated cost is false alerts + r × missed cancellations. Moving from the 60% to the 65% floor finds 81 more cancellations at the cost of 119 additional false alerts. The break-even ratio is 119 / 81 ≈ 1.47. Moving from 65% to 70% finds another 78 cancellations for 179 extra false alerts, giving a break-even ratio of 179 / 78 ≈ 2.29.

The 65% floor has the lowest estimated cost of the three options when r is between the two break-even ratios. At either exact endpoint it ties with the adjacent policy. For example, at r = 2, the estimated validation costs are 1,931 units at 60%, **1,888 at 65%**, and 1,911 at 70%. These are hypothetical relative costs, without financial amounts or measured intervention effects. [Reference on cost-sensitive threshold selection](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html)

The live demo retains Random Forest at threshold 0.3801. The fixed-budget results are an exploratory comparison under a separate operating constraint.

## Final reproducibility check

After adding the robustness and limited-review-capacity analyses, all 28 notebook code cells ran in a separate verification copy using the same H2_clean.csv (53,042 bookings). The baseline and tuned comparisons, all 18 Optuna configurations and CV F1 scores, ADR sensitivity, PCA/LDA, the holdout confusion matrix, and the new robustness, review-capacity, and cost results matched the saved outputs. On the grouped holdout, accuracy remained 74.07%, cancellation recall 64.51%, and F1 0.6004. The CLI returned the same cancellation score of 0.7375 and class 1 (Canceled) for the example booking using both the rebuilt and previously saved pipelines at threshold 0.3801.

We kept 0.3801 because it delivered the highest grouped-validation accuracy among the evaluated model and threshold combinations that met the 65% recall floor. It achieved 74.93% accuracy and 65.19% recall on validation. Raising the threshold to 0.4017 increased accuracy to 75.65% but reduced recall to 60.14%, below the agreed floor. Lowering it to 0.3567 increased recall to 70.06% but reduced accuracy to 73.03%. The recall floor was a validation selection rule. The holdout result of 64.51% recall was reported at the locked threshold without using it to select a new one.

The [README demo](../README.md#classification-demo) runs prediction on a raw booking with the saved pipeline and threshold.


The adopted fixed-threshold workflow uses threshold 0.50.
The value 0.3801 belongs to a legacy threshold-optimization experiment.