"""Validation-only model/threshold selection under the cancellation-recall policy."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ..config import MIN_CANCEL_RECALL, get_output_dir
from ..utils import display, save_and_show


def threshold_table(result, y_validation, min_recall=MIN_CANCEL_RECALL):
    rows = []
    probabilities = np.asarray(result["val_probability"])
    for threshold in np.round(np.arange(0.10, 0.901, 0.01), 2):
        predicted = probabilities >= threshold
        recall = recall_score(y_validation, predicted, zero_division=0)
        rows.append({
            "Model": result["name"], "Threshold": threshold,
            "Accuracy": accuracy_score(y_validation, predicted),
            "Precision": precision_score(y_validation, predicted, zero_division=0),
            "Recall": recall,
            "F1": f1_score(y_validation, predicted, zero_division=0),
            "Recall_Constraint_Met": recall >= min_recall,
        })
    table = pd.DataFrame(rows)
    eligible = table[table["Recall_Constraint_Met"]]
    # Policy: maximize accuracy while meeting the minimum cancellation recall.
    # Fallback is explicit if no threshold meets the policy.
    if eligible.empty:
        selected = table.sort_values(["Recall", "Accuracy"], ascending=False).iloc[0]
        fallback = True
    else:
        selected = eligible.sort_values(
            ["Accuracy", "F1", "Threshold"], ascending=[False, False, False]
        ).iloc[0]
        fallback = False
    return table, selected, fallback


def select_models(results, y_validation, min_recall=MIN_CANCEL_RECALL):
    names = [result["name"] for result in results]
    if len(names) != len(set(names)):
        raise ValueError("Candidate model names must be unique.")
    all_thresholds, selected_rows = [], []
    for result in results:
        table, selected, fallback = threshold_table(result, y_validation, min_recall)
        all_thresholds.append(table)
        row = selected.to_dict()
        row["Fallback_Used"] = fallback
        row["Model"] = result["name"]
        selected_rows.append(row)
    thresholds = pd.concat(all_thresholds, ignore_index=True)
    comparison = pd.DataFrame(selected_rows)
    eligible = comparison[comparison["Recall_Constraint_Met"]]
    if eligible.empty:
        winner = comparison.sort_values(["Recall", "Accuracy"], ascending=False).iloc[0]
    else:
        winner = eligible.sort_values(["Accuracy", "F1"], ascending=False).iloc[0]
    threshold_by_model = dict(zip(comparison["Model"], comparison["Threshold"]))
    comparison.to_csv(get_output_dir() / "validation_model_comparison.csv", index=False)
    thresholds.to_csv(get_output_dir() / "validation_threshold_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    for model_name, curve in thresholds.groupby("Model", sort=False):
        ax.plot(curve["Threshold"], curve["Accuracy"], label=f"{model_name} accuracy")
        ax.plot(curve["Threshold"], curve["Recall"], linestyle="--", alpha=.65,
                label=f"{model_name} recall")
    ax.axhline(min_recall, color="black", linestyle=":", label="Minimum recall")
    ax.set(xlabel="Decision threshold", ylabel="Validation score", ylim=(0, 1),
           title="Validation threshold sensitivity — accuracy and cancellation recall")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    save_and_show(fig, "validation_threshold_sensitivity.png", get_output_dir())
    print(f"Selection policy: maximize validation accuracy subject to recall >= {min_recall:.0%}.")
    print("Selected validation winner:", winner["Model"], "at threshold", winner["Threshold"])
    display(comparison.sort_values("Accuracy", ascending=False).round(4))
    return {"winner": winner["Model"], "thresholds": threshold_by_model,
            "comparison": comparison, "all_thresholds": thresholds,
            "fallback_used": bool(winner["Fallback_Used"])}
