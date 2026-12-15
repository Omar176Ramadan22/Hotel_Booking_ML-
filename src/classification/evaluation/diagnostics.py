"""Validation-only diagnostics: error review, importance, time drift, review budget."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, confusion_matrix

from ..config import RUN_PERMUTATION_IMPORTANCE, RUN_TEMPORAL_CHECK, get_output_dir
from ..preprocessing.preprocessing import get_data
from ..utils import save_and_show, display


def run_validation_diagnostics(winner_result, threshold):
    data = get_data()
    output = get_output_dir()
    model = winner_result["model"]
    probability = np.asarray(winner_result["val_probability"])
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(data.y_val, predicted, labels=[0, 1]).ravel()

    error_rows = data.X_val_primary.copy()
    error_rows["Actual_IsCanceled"] = data.y_val
    error_rows["Probability_Canceled"] = probability
    error_rows["Predicted_IsCanceled"] = predicted.astype("int8")
    error_rows["Error_Type"] = np.select(
        [(~predicted) & (data.y_val.to_numpy() == 1),
         predicted & (data.y_val.to_numpy() == 0)],
        ["False Negative", "False Positive"], default="Correct",
    )
    error_rows.to_csv(output / "validation_error_analysis.csv", index=True)
    print(f"Validation confusion counts at locked threshold {threshold:.2f}: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    imp = pd.DataFrame()
    if RUN_PERMUTATION_IMPORTANCE:
        importance = permutation_importance(
            model, data.X_val_primary, data.y_val,
            scoring="average_precision", n_repeats=3, random_state=42, n_jobs=1,
        )
        imp = pd.DataFrame({"Feature": data.primary_cols,
                            "Importance_Mean": importance.importances_mean,
                            "Importance_Std": importance.importances_std})
        imp = imp.sort_values("Importance_Mean", ascending=False)
        imp.to_csv(output / "validation_permutation_importance.csv", index=False)
        display(imp.head(20).round(4))
        fig, ax = plt.subplots(figsize=(9, 7))
        top = imp.head(20).sort_values("Importance_Mean")
        ax.barh(top["Feature"], top["Importance_Mean"], xerr=top["Importance_Std"], color="slateblue")
        ax.axvline(0, color="black", linewidth=.8)
        ax.set_title("Validation permutation importance (average precision)")
        ax.set_xlabel("Decrease in average precision after permutation")
        fig.tight_layout()
        save_and_show(fig, "validation_permutation_importance.png", output)

    # Review-capacity proxy: inspect the highest-risk bookings, then compare
    # with random selection. It describes ranking utility, not intervention effect.
    ranking = pd.DataFrame({"probability": probability, "actual": data.y_val.to_numpy()}).sort_values(
        "probability", ascending=False
    )
    base_rate = float(data.y_val.mean())
    capacity_rows = []
    for fraction in (.10, .20, .30):
        count = max(1, int(np.ceil(len(ranking) * fraction)))
        top = ranking.head(count)
        capacity_rows.append({"Review_Capacity": fraction,
                              "Bookings_Reviewed": count,
                              "Cancellations_Found": int(top.actual.sum()),
                              "Recall_Captured": float(top.actual.sum() / max(1, ranking.actual.sum())),
                              "Precision_in_Reviewed": float(top.actual.mean()),
                              "Random_Expected_Cancellations": count * base_rate})
    capacity = pd.DataFrame(capacity_rows)
    capacity.to_csv(output / "limited_review_capacity.csv", index=False)
    display(capacity.round(4))

    # Arrival-date slices are descriptive drift checks. LeadTime can only
    # approximate booking creation time and is not treated as a true timestamp.
    if RUN_TEMPORAL_CHECK and "ArrivalDateYear" in data.X_val_all:
        temporal = data.X_val_all[["ArrivalDateYear"]].copy()
        temporal["IsCanceled"] = data.y_val
        temporal["Probability"] = probability
        temporal_rows = []
        for year, group in temporal.groupby("ArrivalDateYear", dropna=False):
            temporal_rows.append({"ArrivalDateYear": year, "Rows": len(group),
                                  "Cancellation_Rate": group.IsCanceled.mean(),
                                  "Validation_PR_AUC": average_precision_score(group.IsCanceled, group.Probability)
                                  if group.IsCanceled.nunique() == 2 else np.nan})
        temporal_summary = pd.DataFrame(temporal_rows)
        temporal_summary.to_csv(output / "validation_temporal_slices.csv", index=False)
        display(temporal_summary.round(4))
    print("Diagnostics use validation data only; treat importance as predictive association, not causation.")
    return {"errors": error_rows, "importance": imp, "review_capacity": capacity}
