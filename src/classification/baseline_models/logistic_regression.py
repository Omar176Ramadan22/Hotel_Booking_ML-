"""Untuned Logistic Regression reference pipeline."""

from sklearn.linear_model import LogisticRegression

from ..config import RANDOM_STATE
from .common import report, train_baseline

NAME = "Logistic Regression"
SCALE_ENCODED = True


def make_model():
    return LogisticRegression(
        C=1.0, penalty="l2", solver="lbfgs", max_iter=3000,
        class_weight=None, random_state=RANDOM_STATE,
    )


def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED)


if __name__ == "__main__":
    report(train())
