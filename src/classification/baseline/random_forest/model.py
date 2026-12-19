"""Untuned Random Forest reference pipeline."""

from sklearn.ensemble import RandomForestClassifier

from ...config import RANDOM_STATE
from ...preprocessing.preprocessing import get_data
from ..common import report, train_baseline

NAME = "Random Forest"

# Random Forest mesh sensitive lel feature scales,
# 3lshan el trees bet3mel splits 3ala el values, fa mesh me7tageen scaling.
SCALE_ENCODED = False


def make_model():

    # Bn3mel initialization lel model bas, lesa ma3amalnash training.
    return RandomForestClassifier(

        n_estimators=250,     # 3adad el Decision Trees gowa el Random Forest.
                              # Zeyadet el trees momken tezawed el stability
                              # bas hatezawed el training time.

        max_depth=None,       # Mafesh maximum depth mo7adad lel tree.
                              # Momken ye5aly el trees complex w y3mel overfitting.

        min_samples_split=2,  # A2al 3adad samples fel node 3lshan ne7awel ne3mel split.

        min_samples_leaf=2,   # A2al 3adad samples lazm yeb2o f kol leaf.
                              # Zeyadeto bet2alel complexity wel overfitting.

        max_features="sqrt", # Kol split byconsider square root mn 3adad
                              # el features, 3lshan el trees teb2a diverse.

        class_weight=None,    # Mafesh additional weight lel canceled class.
                              # Kol sample leha nafs el weight.

        random_state=RANDOM_STATE,  # Fixed seed 3lshan reproducibility.

        n_jobs=1,            # Bnستخدم CPU worker wa7ed fel training.
                             # Law -1, yest5dem kol el available CPU cores.
    )


def train():

    # get_data betgeeb el prepared data beta3et Random Forest.
    # train_baseline betbny el pipeline, t3mel training w evaluation.
    return train_baseline(
        NAME,
        make_model(),
        SCALE_ENCODED,
        data=get_data("random_forest")
    )


if __name__ == "__main__":

    # Law ran el file directly, hay3mel training lel baseline
    # w report() hat3red el evaluation metrics.
    report(train())
