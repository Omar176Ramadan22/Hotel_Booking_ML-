"""Untuned XGBoost reference pipeline."""

from xgboost import XGBClassifier

from ...config import RANDOM_STATE
from ..common import report, train_baseline

NAME = "XGBoost"
SCALE_ENCODED = False


def make_model():
   return XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    min_child_weight=3,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=2,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=1,
)

def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED)


if __name__ == "__main__":
    report(train())
