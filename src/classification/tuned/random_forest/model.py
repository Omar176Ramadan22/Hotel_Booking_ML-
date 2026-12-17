"""Original tuned Random Forest ("Final 050 / Focused 1", from branch random-forest).

Refits the locked configuration on the original 37,130 development rows. No search is run.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from ...config import CLEAN_DATA_PATH
from ...preprocessing.preprocessing import build_preprocessor
from ...utils import print_locked_scores, verify_team_data

THRESHOLD = 0.50
SUPPORT = Path(__file__).resolve().parent / "locked"


def load_lock():
    return json.loads((SUPPORT / "locked_configuration.json").read_text(encoding="utf-8"))


def make_pipeline(X):
    params = load_lock()["parameters"].copy()
    params["class_weight"] = {int(k): v for k, v in params["class_weight"].items()}
    assert params["class_weight"] == {0: 1, 1: 1.15} and params["random_state"] == 42
    pre = build_preprocessor(X).set_params(numeric__scaler="passthrough")
    return Pipeline([("preprocessor", pre), ("model", RandomForestClassifier(**params))])


def fit(data=CLEAN_DATA_PATH):
    lock = load_lock()
    verify_team_data(data, lock["data_sha256"])
    indices = pd.read_csv(SUPPORT / "development_folds.csv").row_index
    assert len(indices) == 37130 and indices.is_unique
    frame = pd.read_csv(data).loc[indices]
    X, y = frame[lock["features"]], frame.IsCanceled
    pipeline = make_pipeline(X)
    pipeline.fit(X, y)
    return pipeline, X, y


def train():
    return fit()


if __name__ == "__main__":
    pipeline, _, _ = train()
    fields = load_lock()["features"]
    print_locked_scores("Tuned Random Forest", pipeline, SUPPORT, CLEAN_DATA_PATH,
                        lambda frame: frame[fields], THRESHOLD)
