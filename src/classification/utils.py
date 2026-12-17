"""Small output and metric helpers shared by the package."""

from hashlib import sha256

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

from .config import get_output_dir


def display(obj):
    if hasattr(obj, "to_string"):
        print(obj.to_string(index=False))
    else:
        print(obj)


def save_and_show(fig, filename, output_dir=None):
    folder = Path(output_dir) if output_dir is not None else get_output_dir()
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def metric_row(y_true, probability, threshold=0.5):
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype("int8")
    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, prediction),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, prediction),
        "Precision": precision_score(y_true, prediction, zero_division=0),
        "Recall": recall_score(y_true, prediction, zero_division=0),
        "F1": f1_score(y_true, prediction, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probability),
        "PR_AUC": average_precision_score(y_true, probability),
        "Brier": brier_score_loss(y_true, probability),
        "Confusion_Matrix_TN_FP_FN_TP": confusion_matrix(
            y_true, prediction, labels=[0, 1]
        ).ravel().tolist(),
    }


def verify_team_data(path, expected_sha256):
    """Check the dataset fingerprint. The hashes were recorded on a CRLF copy,
    so compare on CRLF-normalized bytes to work with any git line-ending setting."""
    content = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path} is not the team H2_clean.csv these models were locked on.")


def print_locked_scores(name, pipeline, support, data, make_inputs, threshold=0.5):
    """Print Train/Validation/Test scores on the row rosters saved with a locked model."""
    import pandas as pd

    raw = pd.read_csv(data)
    parts = {"Train": pd.read_csv(Path(support) / "development_folds.csv").row_index}
    roster = pd.read_csv(Path(support) / "evaluation_rows.csv")
    for label, group in roster.groupby("Partition", sort=False):
        key = ("Validation" if "validation" in label.lower()
               else "Test" if "holdout" in label.lower() else None)
        if key:
            parts[key] = group.Row
    rows = []
    for split in ("Train", "Validation", "Test"):
        frame = raw.loc[parts[split]]
        probability = pipeline.predict_proba(make_inputs(frame))[:, 1]
        row = metric_row(frame.IsCanceled, probability, threshold)
        row.pop("Confusion_Matrix_TN_FP_FN_TP")
        rows.append({"Split": split, "Rows": len(frame), **row})
    print(f"\n{name}")
    display(pd.DataFrame(rows).round(4))
