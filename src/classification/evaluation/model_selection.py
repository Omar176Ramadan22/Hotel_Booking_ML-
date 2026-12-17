"""Compare candidates on validation at the fixed decision threshold."""

import pandas as pd

from ..config import DECISION_THRESHOLD, MIN_CANCEL_RECALL, get_output_dir
from ..utils import display, metric_row


def select_models(results, y_validation, min_recall=MIN_CANCEL_RECALL):
    names = [result["name"] for result in results]
    if len(names) != len(set(names)):
        raise ValueError("Candidate model names must be unique.")
    rows = [
        {"Model": result["name"], **metric_row(
            y_validation, result["val_probability"], DECISION_THRESHOLD
        )}
        for result in results
    ]
    comparison = pd.DataFrame(rows)
    comparison["Recall_Constraint_Met"] = comparison["Recall"] >= min_recall
    eligible = comparison[comparison["Recall_Constraint_Met"]]
    fallback = eligible.empty
    if fallback:
        winner = comparison.sort_values(["Recall", "Accuracy"], ascending=False).iloc[0]
    else:
        winner = eligible.sort_values(["Accuracy", "F1"], ascending=False).iloc[0]
    comparison.to_csv(get_output_dir() / "validation_model_comparison.csv", index=False)
    print(f"Fixed threshold: {DECISION_THRESHOLD:.2f}. Validation recall floor: {min_recall:.0%}.")
    print("Selected validation winner:", winner["Model"])
    display(comparison.round(4))
    return {
        "winner": winner["Model"],
        "thresholds": dict.fromkeys(names, DECISION_THRESHOLD),
        "comparison": comparison,
        "fallback_used": fallback,
        "minimum_recall": min_recall,
    }
