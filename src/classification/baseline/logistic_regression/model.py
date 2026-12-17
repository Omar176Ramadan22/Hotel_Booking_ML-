"""Original unweighted 15-feature Logistic Regression baseline (from branch logistic-reg)."""
from sklearn.linear_model import LogisticRegression

from ...preprocessing.preprocessing import build_pipeline


def make_baseline(X):
    estimator = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                   l1_ratio=0.0, max_iter=3000, random_state=42)
    return build_pipeline(estimator, X, scale_encoded=True)


def train():
    """Fit on the original 37,130 development rows. Returns (pipeline, X, y)."""
    from ...tuned.logistic_regression.model import fit
    return fit("baseline")


if __name__ == "__main__":
    from ...tuned.logistic_regression.model import report
    report("Baseline Logistic Regression", train()[0])
