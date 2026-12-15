"""Small output and metric helpers shared by the package."""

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
