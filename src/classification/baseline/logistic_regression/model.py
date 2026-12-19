"""Original unweighted 15-feature Logistic Regression baseline (from branch logistic-reg)."""

from sklearn.linear_model import LogisticRegression

# Bnest5dem build_pipeline 3lshan negma3 el preprocessing wel model fe pipeline wa7da.
from ...preprocessing.preprocessing import build_pipeline


def make_baseline(X):
    # X feha el 15 selected features, mn8er el target (IsCanceled).

    estimator = LogisticRegression(
        C=1.0,           # Inverse of regularization strength.
                         # C a2al -> regularization a2wa -> coefficients as8ar.

        penalty="l2",    # L2 regularization بتقلل حجم el coefficients
                         # 3lshan n7aded el overfitting.

        solver="lbfgs",  # Optimization algorithm by7seb a7san coefficients
                         # 3lshan ye2alel el loss function.

        l1_ratio=0.0,    # Pure L2 regularization, mafesh L1 contribution.

        max_iter=3000,   # Maximum number of iterations lel solver
                         # 3lshan yewsal lel convergence.

        random_state=42  # Fixed seed 3lshan reproducibility.
    )

    # scale_encoded=True 3lshan ne3mel scaling lel encoded features.
    # El scaling bysa3ed Logistic Regression fel optimization.
    return build_pipeline(estimator, X, scale_encoded=True)


def train():
    """Fit on the original 37,130 development rows. Returns (pipeline, X, y)."""

    from ...tuned.logistic_regression.model import fit

    # Bnady 3ala el shared fit function 3lshan nedarab el baseline
    # 3ala nafs el training data beta3et el tuned model lel fair comparison.
    # Baseline hena mn8er feature transformations aw class weights.
    return fit("baseline")


if __name__ == "__main__":
    # El code da byetnafaz law ran el file directly,
    # mesh law 3amalnalo import mn file tany.

    from ...tuned.logistic_regression.model import report

    # train() betraga3 (pipeline, X, y).
    # train()[0] ya3ny ba5od el trained pipeline bas.
    # report() bet3red el evaluation metrics beta3et el baseline.
    report("Baseline Logistic Regression", train()[0])
