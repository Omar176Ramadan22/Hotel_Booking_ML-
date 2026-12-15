"""Compare original features and PCA for Logistic Regression."""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import StandardScaler

from ..baseline_models import logistic_regression
from ..baseline_models.common import SCORING
from ..config import get_output_dir
from ..preprocessing.preprocessing import build_pipeline, get_data
from ..utils import display, metric_row


def run_dimensionality_reduction():
    data = get_data()
    X, y = data.X_train_primary, data.y_train
    output_dir = get_output_dir()
    pca_steps = [
        ("encoded_scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
    ]
    lda_steps = [
        ("encoded_scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=1)),
    ]
    rows = []
    experiments = {"Original": [], "PCA": pca_steps, "LDA": lda_steps}
    for representation, steps in experiments.items():
        pipeline = build_pipeline(
            logistic_regression.make_model(), X, extra_steps=steps,
            scale_encoded=logistic_regression.SCALE_ENCODED and not steps,
        )
        scores = cross_validate(
            pipeline, X, y, cv=data.cv_splits, scoring=SCORING,
            n_jobs=1, error_score="raise",
        )
        fitted = clone(pipeline).fit(X, y)
        probability = fitted.predict_proba(data.X_val_primary)[:, 1]
        row = {"Model": logistic_regression.NAME, "Representation": representation}
        for metric in SCORING:
            row[f"CV_{metric.upper()}_Mean"] = float(np.mean(scores[f"test_{metric}"]))
        row.update({f"Validation_{key}": value
                    for key, value in metric_row(data.y_val, probability).items()})
        if representation == "PCA":
            pca = fitted.named_steps["pca"]
            row.update(
                Encoded_Features=pca.n_features_in_,
                Retained_Components=pca.n_components_,
                Explained_Variance=float(pca.explained_variance_ratio_.sum()),
            )
        elif representation == "LDA":
            row["Retained_Components"] = 1
        if steps:
            slug = logistic_regression.NAME.lower().replace(" ", "_")
            joblib.dump(fitted[:-1], output_dir / f"{slug}_{representation.lower()}_preprocessing.joblib")
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "pca_lda_comparison.csv", index=False)
    display(table.round(4))
    return table


if __name__ == "__main__":
    run_dimensionality_reduction()
