"""Validation-only diagnostics."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, confusion_matrix

from ..config import (
    RUN_PERMUTATION_IMPORTANCE,
    RUN_TEMPORAL_CHECK,
    get_output_dir,
)
from ..preprocessing.preprocessing import get_data
from ..utils import save_and_show, display


def run_validation_diagnostics(winner_result, threshold):
    data = get_data()
    output = get_output_dir()

    wrapped_model = winner_result["model"]
    model = getattr(wrapped_model, "model", wrapped_model)

    probability = np.asarray(winner_result["val_probability"])
    predicted = probability >= threshold

    tn, fp, fn, tp = confusion_matrix(
        data.y_val,
        predicted,
        labels=[0, 1],
    ).ravel()

    error_rows = data.X_val_primary.copy()
    error_rows["Actual_IsCanceled"] = data.y_val
    error_rows["Probability_Canceled"] = probability
    error_rows["Predicted_IsCanceled"] = predicted.astype("int8")

    error_rows["Error_Type"] = np.select(
        [
            (~predicted) & (data.y_val.to_numpy() == 1),
            predicted & (data.y_val.to_numpy() == 0),
        ],
        [
            "False Negative",
            "False Positive",
        ],
        default="Correct",
    )

    error_rows.to_csv(
        output / "validation_error_analysis.csv",
        index=True,
    )

    print(
        f"Validation confusion counts at locked threshold "
        f"{threshold:.2f}: TN={tn}, FP={fp}, FN={fn}, TP={tp}"
    )

    importance_table = pd.DataFrame()

    if RUN_PERMUTATION_IMPORTANCE:
        importance = permutation_importance(
            model,
            data.X_val_all,
            data.y_val,
            scoring="average_precision",
            n_repeats=3,
            random_state=42,
            n_jobs=1,
        )

        feature_names = list(data.X_val_all.columns)

        importance_table = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance_Mean": importance.importances_mean,
                "Importance_Std": importance.importances_std,
            }
        )

        importance_table = importance_table.sort_values(
            "Importance_Mean",
            ascending=False,
        )

        importance_table.to_csv(
            output / "validation_permutation_importance.csv",
            index=False,
        )

        display(importance_table.head(20).round(4))

        figure, axis = plt.subplots(figsize=(9, 7))

        top_features = importance_table.head(20).sort_values(
            "Importance_Mean"
        )

        axis.barh(
            top_features["Feature"],
            top_features["Importance_Mean"],
            xerr=top_features["Importance_Std"],
            color="slateblue",
        )

        axis.axvline(
            0,
            color="black",
            linewidth=0.8,
        )

        axis.set_title(
            "Validation permutation importance (average precision)"
        )

        axis.set_xlabel(
            "Decrease in average precision after permutation"
        )

        figure.tight_layout()

        save_and_show(
            figure,
            "validation_permutation_importance.png",
            output,
        )

    ranking = pd.DataFrame(
        {
            "probability": probability,
            "actual": data.y_val.to_numpy(),
        }
    ).sort_values(
        "probability",
        ascending=False,
    )

    base_rate = float(data.y_val.mean())
    capacity_rows = []

    for fraction in (0.10, 0.20, 0.30):
        count = max(
            1,
            int(np.ceil(len(ranking) * fraction)),
        )

        top_bookings = ranking.head(count)

        capacity_rows.append(
            {
                "Review_Capacity": fraction,
                "Bookings_Reviewed": count,
                "Cancellations_Found": int(
                    top_bookings["actual"].sum()
                ),
                "Recall_Captured": float(
                    top_bookings["actual"].sum()
                    / max(1, ranking["actual"].sum())
                ),
                "Precision_in_Reviewed": float(
                    top_bookings["actual"].mean()
                ),
                "Random_Expected_Cancellations": count * base_rate,
            }
        )

    capacity = pd.DataFrame(capacity_rows)

    capacity.to_csv(
        output / "limited_review_capacity.csv",
        index=False,
    )

    display(capacity.round(4))

    if (
        RUN_TEMPORAL_CHECK
        and "ArrivalDateYear" in data.X_val_all.columns
    ):
        temporal = data.X_val_all[
            ["ArrivalDateYear"]
        ].copy()

        temporal["IsCanceled"] = data.y_val
        temporal["Probability"] = probability

        temporal_rows = []

        for year, group in temporal.groupby(
            "ArrivalDateYear",
            dropna=False,
        ):
            temporal_rows.append(
                {
                    "ArrivalDateYear": year,
                    "Rows": len(group),
                    "Cancellation_Rate": group["IsCanceled"].mean(),
                    "Validation_PR_AUC": (
                        average_precision_score(
                            group["IsCanceled"],
                            group["Probability"],
                        )
                        if group["IsCanceled"].nunique() == 2
                        else np.nan
                    ),
                }
            )

        temporal_summary = pd.DataFrame(temporal_rows)

        temporal_summary.to_csv(
            output / "validation_temporal_slices.csv",
            index=False,
        )

        display(temporal_summary.round(4))

    print(
        "Diagnostics use validation data only; "
        "importance shows predictive association, not causation."
    )

    return {
        "errors": error_rows,
        "importance": importance_table,
        "review_capacity": capacity,
    }