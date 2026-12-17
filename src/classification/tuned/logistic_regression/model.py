"""Original tuned Logistic Regression ("Final 050", from branch logistic-reg).

Refits the locked configuration (logs + splines, class weight {0: 1, 1: 1.1}) on the
original 37,130 development rows. No search is run.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from ...baseline.logistic_regression.model import make_baseline
from ...config import CLEAN_DATA_PATH
from ...preprocessing.grouped_inputs import prepare, split
from ...preprocessing.logistic_features import BookingFeatures
from ...preprocessing.preprocessing import engineer_features
from ...utils import print_locked_scores, verify_team_data

THRESHOLD = 0.50
SUPPORT = Path(__file__).resolve().parent / "locked"
REPRESENTATIONS = {
    "Current": (), "Logs": ("log",), "Splines": ("spline",), "Logs + Splines": ("log", "spline"),
}


def load_lock():
    return json.loads((SUPPORT / "locked_configuration.json").read_text(encoding="utf-8"))


def training_inputs(data=CLEAN_DATA_PATH):
    lock = load_lock()
    if lock["threshold"] != THRESHOLD:
        raise ValueError("The locked threshold must be 0.50.")
    verify_team_data(data, lock["development_data_sha256"])
    roster = pd.read_csv(SUPPORT / "development_folds.csv")
    fields = lock["features"]
    rows = engineer_features(pd.read_csv(data).loc[roster.row_index])
    X, y = prepare(rows, fields), rows.IsCanceled.to_numpy()
    folds = split(X, y, roster.group.to_numpy(dtype="uint64"), 5)
    for number, (_, held) in enumerate(folds, 1):
        np.testing.assert_array_equal(held, np.flatnonzero(roster.fold == number))
    return X, y, lock


def make_representation(X, name):
    """Add historical log and spline terms without changing the original inputs."""
    model = make_baseline(X)
    methods = REPRESENTATIONS[name]
    model.set_params(model__class_weight={0: 1., 1: 1.1})
    if not methods:
        return model
    columns = model.named_steps["preprocessor"]
    columns.set_params(transformers=[
        (name, steps, make_column_selector(dtype_include=np.number) if name == "numeric"
         else make_column_selector(dtype_exclude=np.number))
        for name, steps, _ in columns.transformers
    ])
    return Pipeline([("booking_features", BookingFeatures(methods)), *model.steps])


def make_pipeline(X, variant="final"):
    """Unfitted pipeline for either original variant."""
    if variant == "baseline":
        return make_baseline(X)
    lock = load_lock()
    pipeline = make_representation(X, lock["representation"])
    params = lock["parameters"].copy()
    if isinstance(params["class_weight"], dict):
        params["class_weight"] = {int(k): v for k, v in params["class_weight"].items()}
    pipeline[-1].set_params(**params)
    return pipeline


def fit(variant="final", data=CLEAN_DATA_PATH):
    X, y, _ = training_inputs(data)
    pipeline = make_pipeline(X, variant)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(X, y)
    return pipeline, X, y


def train():
    return fit("final")


def report(name, pipeline):
    fields = load_lock()["features"]
    print_locked_scores(name, pipeline, SUPPORT, CLEAN_DATA_PATH,
                        lambda frame: prepare(engineer_features(frame), fields), THRESHOLD)


if __name__ == "__main__":
    report("Tuned Logistic Regression", train()[0])
