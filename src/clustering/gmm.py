import time
import pandas as pd
import os
import matplotlib.pyplot as plt
from src.clustering.evaluate import score_labels
from src.clustering.evaluate import score_labels, pick_best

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


def best_model(search_table, seed=42):
    # only the tuned rows, the baseline is just for comparison
    tuned = search_table[search_table["stage"] == "tuned"]

    # pick_best chooses the winner using our rule
    best = pick_best(tuned)

    # make a new (unfitted) model with the winning settings
    return GaussianMixture(n_components=int(best["k"]),
                           covariance_type=best["params"],
                           random_state=seed)

def plots(X, search_table, out_dir="outputs/figures"):
    # save the GMM figures in outputs/figures
    os.makedirs(out_dir, exist_ok=True)
    tuned = search_table[search_table["stage"] == "tuned"]

    # 1) BIC vs K, one line for each covariance type
    plt.figure(figsize=(7, 4))
    for cov in ["full", "diag", "tied"]:
        part = tuned[tuned["params"] == cov]
        plt.plot(part["k"], part["bic"], marker="o", label=cov)
    plt.xlabel("number of clusters (K)")
    plt.ylabel("BIC (lower is better)")
    plt.title("GMM: BIC vs K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "clustering_gmm_bic.png"))
    plt.close()

    # 2) silhouette vs K, nafs el fekra
    plt.figure(figsize=(7, 4))
    for cov in ["full", "diag", "tied"]:
        part = tuned[tuned["params"] == cov]
        plt.plot(part["k"], part["silhouette"], marker="o", label=cov)
    plt.xlabel("number of clusters (K)")
    plt.ylabel("silhouette (higher is better)")
    plt.title("GMM: silhouette vs K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "clustering_gmm_silhouette.png"))
    plt.close()