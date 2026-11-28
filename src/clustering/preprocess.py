# preprocess.py
# Turns the clustering columns into numbers that the algorithms can use.

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder

from src.clustering.features import (
    NUMERIC_COLUMNS, LOG_COLUMNS, FLAG_COLUMNS, CATEGORICAL_COLUMNS,
)

SEED = 42


def build_cluster_preprocessor():
    # long-tailed numbers: log first, then scale
    # (feature_names_out lets us ask for the column names later)
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])

    # the other numbers: only scale
    other_numeric = [c for c in NUMERIC_COLUMNS if c not in LOG_COLUMNS]

    preprocessor = ColumnTransformer([
        ("log_numeric", log_then_scale, LOG_COLUMNS),
        ("numeric", StandardScaler(), other_numeric),
        ("flags", "passthrough", FLAG_COLUMNS),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                      sparse_output=False), CATEGORICAL_COLUMNS),
    ])
    return preprocessor


def build_cluster_pipeline(pca_components=None):
    # one object = preprocessing (+ PCA if asked), so we can fit it once and save it with joblib
    steps = [("prep", build_cluster_preprocessor())]

    if pca_components is not None:
        # a whole number = that many components, a decimal like 0.8 = keep that share of the information
        steps.append(("pca", PCA(n_components=pca_components, random_state=SEED)))

    return Pipeline(steps)
