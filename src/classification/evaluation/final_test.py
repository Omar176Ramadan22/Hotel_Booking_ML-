"""Locked-threshold final test reporting and versioned model artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import PREVIOUSLY_EVALUATED_TEST_SET, get_output_dir
from ..preprocessing.preprocessing import get_data
from ..utils import display, metric_row


def evaluate_and_save(results, selection):
    data = get_data()
    output = get_output_dir()
    rows, metadata = [], {
        "default_model": selection["winner"],
        "thresholds": selection["thresholds"],
        "target": "IsCanceled",
        "positive_class": 1,
        "minimum_validation_cancellation_recall": 0.65,
        "selection_policy": "Maximize validation accuracy subject to cancellation recall >= 0.65",
        "primary_features": data.primary_cols,
        "test_previously_evaluated": PREVIOUSLY_EVALUATED_TEST_SET,
    }
    for result in results:
        name = result["name"]
        threshold = float(selection["thresholds"][name])
        probability = result["model"].predict_proba(data.X_test_primary)[:, 1]
        row = {"Model": name, **metric_row(data.y_test, probability, threshold)}
        row["Fit_Seconds"] = result.get("fit_seconds", np.nan)
        rows.append(row)

        artifact_name = name.lower().replace(" ", "_")
        artifact = {
            "model": result["model"], "model_name": name,
            "threshold": threshold, "feature_names": data.primary_cols,
            "target": "IsCanceled", "positive_class": 1,
            "default_model": name == selection["winner"],
        }
        joblib.dump(artifact, output / "models" / f"{artifact_name}.joblib", compress=3)
        metadata["thresholds"][name] = threshold

    table = pd.DataFrame(rows).sort_values("F1", ascending=False)
    table.to_csv(output / "final_test_metrics.csv", index=False)
    with (output / "model_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    display(table.round(4))
    if PREVIOUSLY_EVALUATED_TEST_SET:
        print("CAVEAT: this test set was inspected in earlier notebook work; treat these metrics as a re-evaluation, not an untouched independent estimate.")
    return table
