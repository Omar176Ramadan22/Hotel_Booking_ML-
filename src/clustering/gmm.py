import time
import pandas as pd
from src.clustering.evaluate import score_labels

from sklearn.mixture import GaussianMixture

NAME = "gmm"


def baseline_model(seed=42):
    # el baseline: 4 clusters w full covariance, before any tuning
    return GaussianMixture(n_components=4, covariance_type="full", random_state=seed)

def fit_and_score(model, X, stage, params):
    # fit the model w n7seb el time
    start = time.time()
    labels = model.fit_predict(X)
    fit_time = time.time() - start

    # one row for the results table
    row = {"algorithm": NAME, "stage": stage, "params": params, "k": model.n_components}
    row.update(score_labels(X, labels))   # adds silhouette, davies_bouldin, ...
    row["bic"] = model.bic(X)             # for the BIC plot later
    row["fit_time_s"] = fit_time
    return row


def search(X, seed=42):
    rows = []

    # first the baseline so we can compare
    rows.append(fit_and_score(baseline_model(seed), X, "baseline", "full"))

    # then try every K w kol covariance type
    for cov in ["full", "diag", "tied"]:
        for k in range(2, 11):
            model = GaussianMixture(n_components=k, covariance_type=cov, random_state=seed)
            rows.append(fit_and_score(model, X, "tuned", cov))

    return pd.DataFrame(rows)
