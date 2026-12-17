"""Untuned Random Forest reference pipeline."""

from sklearn.ensemble import RandomForestClassifier

from ...config import RANDOM_STATE
from ...preprocessing.preprocessing import get_data
from ..common import report, train_baseline

NAME = "Random Forest"
SCALE_ENCODED = False


def make_model():
    return RandomForestClassifier(
        n_estimators=250, max_depth=None, min_samples_split=2,
        min_samples_leaf=2, max_features="sqrt", class_weight=None,
        random_state=RANDOM_STATE, n_jobs=1,
    )


def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED, data=get_data("random_forest"))


if __name__ == "__main__":
    report(train())
