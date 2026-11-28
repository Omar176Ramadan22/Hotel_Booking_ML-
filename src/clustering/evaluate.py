# evaluate.py
# Scores to compare the clusterings. No labels (like IsCanceled) are used here.

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

SEED = 42


def score_labels(X, labels):
    X = np.asarray(X)
    labels = np.asarray(labels)

    # DBSCAN marks noise points with -1. They are not a real cluster,
    # so we count them separately and leave them out of the scores.
    is_noise = labels == -1
    X_kept = X[~is_noise]
    labels_kept = labels[~is_noise]

    sizes = pd.Series(labels_kept).value_counts()
    shares = sizes / len(labels)          # share of ALL bookings

    result = {
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "n_clusters": len(sizes),
        "noise_share": float(is_noise.mean()),
        "min_cluster_share": float(shares.min()) if len(sizes) > 0 else 0.0,
        "biggest_cluster_share": float(shares.max()) if len(sizes) > 0 else 0.0,
    }

    # the scores need at least 2 clusters
    if len(sizes) < 2:
        return result

    # silhouette is slow on 53k rows, so we use a sample of at most 10k
    sample_size = min(10000, len(X_kept))
    result["silhouette"] = float(silhouette_score(X_kept, labels_kept,
                                                  sample_size=sample_size, random_state=SEED))
    result["davies_bouldin"] = float(davies_bouldin_score(X_kept, labels_kept))     # lower is better
    result["calinski_harabasz"] = float(calinski_harabasz_score(X_kept, labels_kept))  # higher is better
    return result


def pick_best(search_table, min_share=0.01, max_noise=0.10, min_clusters=3):
    # Only settings with a real result (2 or more clusters).
    # We also ask for at least 3 clusters (min_clusters=3), because a split into
    # just 2 groups is rarely a useful segmentation. Use min_clusters=2 to allow it.
    valid = search_table.dropna(subset=["silhouette"])
    valid = valid[valid["n_clusters"] >= min_clusters]

    # Remove settings with a tiny cluster (less than 1% of the bookings)
    # or too much noise. The repeat guests are about 2.9% of the bookings,
    # so a limit of 3% would wrongly remove every setting that finds them.
    good = valid[(valid["min_cluster_share"] >= min_share) & (valid["noise_share"] <= max_noise)]

    # if nothing passed, use all valid settings, but tell the user
    if len(good) == 0:
        print("WARNING: no setting passed the filters, so all settings are used")
        good = valid

    good = good.copy()

    # Rank the settings on silhouette (higher is better) and davies_bouldin (lower is better),
    # then add the two ranks. The smallest total wins.
    good["rank_silhouette"] = good["silhouette"].rank(ascending=False)
    good["rank_davies_bouldin"] = good["davies_bouldin"].rank(ascending=True)
    good["rank_total"] = good["rank_silhouette"] + good["rank_davies_bouldin"]

    # if two settings have the same total, the higher silhouette wins
    good = good.sort_values(["rank_total", "silhouette"], ascending=[True, False])
    return good.iloc[0]
