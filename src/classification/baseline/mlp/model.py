"""Untuned MLP neural-network reference pipeline."""

from sklearn.neural_network import MLPClassifier

from ...config import RANDOM_STATE
from ..common import report, train_baseline

NAME = "MLP"
SCALE_ENCODED = True


def make_model():
    return MLPClassifier(
        hidden_layer_sizes=(64,), activation="relu", alpha=0.001,
        batch_size=128, learning_rate_init=0.001, learning_rate="adaptive",
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
        max_iter=300, random_state=RANDOM_STATE,
    )


def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED)


if __name__ == "__main__":
    report(train())
