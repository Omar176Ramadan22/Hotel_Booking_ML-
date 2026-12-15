"""Simple K-Means and Agglomerative models for hotel bookings."""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

from src.clustering.evaluation import score_labels, pick_best

SEED = 42
AGGLOMERATIVE_SAMPLE_SIZE = 10_000


# =====================================================
# K-MEANS
# =====================================================

def kmeans_baseline_model(seed=SEED):
    # Ben3mel baseline model be 4 clusters w 10 starts.
    return KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=10,
        random_state=seed,
    )


def kmeans_fit_and_score(model, X_train, X_validation, stage="tuned"):
    # Ben3alem 3ala training bas.
    start = time.time()
    model.fit(X_train)
    fit_time = time.time() - start

    # Ben2ayes el validation data ba3d el training.
    labels = model.predict(X_validation)
    scores = score_labels(X_validation, labels)

    result = {
        "algorithm": "kmeans",
        "stage": stage,
        "params": str(model.get_params()),
        "n_clusters": model.n_clusters,
        "n_init": model.n_init,
        "fit_time_s": round(fit_time, 3),
        "inertia": model.inertia_,
    }
    result.update(scores)
    return result


def kmeans_search(X_train, X_validation, seed=SEED):
    # Ben2ayes el baseline awel 7aga.
    results = [
        kmeans_fit_and_score(
            kmeans_baseline_model(seed), X_train, X_validation, "baseline"
        )
    ]

    # Benegarreb K men 2 le 10, w n_init 10, 20, 30.
    for k in range(2, 11):
        for n_init in [10, 20, 30]:
            if k == 4 and n_init == 10:
                continue  # 3ashan el baseline ma yet3adsh tany.

            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init=n_init,
                random_state=seed,
            )
            results.append(
                kmeans_fit_and_score(model, X_train, X_validation)
            )

    return pd.DataFrame(results)


def kmeans_best_model(search_table, seed=SEED):
    # Ben5tar a7san tuned setting men validation results bas.
    tuned = search_table[search_table["stage"] == "tuned"]
    best = pick_best(tuned)

    return KMeans(
        n_clusters=int(best["n_clusters"]),
        init="k-means++",
        n_init=int(best["n_init"]),
        random_state=seed,
    )


def kmeans_fit_final(X_development, model):
    # Ben3alem el model 3ala train + validation ba3d ma ne5las tuning.
    model.fit(X_development)
    return model, model.labels_


def kmeans_predict(model, X_new):
    # K-Means 3ando predict 3ashan yedee label le bookings gedeeda.
    return model.predict(X_new)


# =====================================================
# AGGLOMERATIVE CLUSTERING
# =====================================================

def agglomerative_baseline_model(seed=SEED):
    # El baseline: 4 clusters w Ward linkage.
    return {"n_clusters": 4, "linkage": "ward", "seed": seed}


def agglomerative_get_sample(X, seed=SEED):
    # Benesta5dem 10,000 rows bas 3ashan el hierarchical clustering te2eel.
    X = np.asarray(X, dtype=float)

    if len(X) <= AGGLOMERATIVE_SAMPLE_SIZE:
        return X

    rng = np.random.RandomState(seed)
    indexes = rng.choice(
        len(X), AGGLOMERATIVE_SAMPLE_SIZE, replace=False
    )
    return X[indexes]


def agglomerative_fit(X_train, n_clusters=4, linkage_method="ward"):
    # Ben3alem Agglomerative 3ala sample el training.
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
    )
    labels = model.fit_predict(X_train)

    # Ben7seb center le kol cluster 3ashan ne3raf n3mel predict ba3den.
    cluster_ids = np.unique(labels)
    centers = np.array([
        X_train[labels == cluster_id].mean(axis=0)
        for cluster_id in cluster_ids
    ])

    return {"model": model, "labels": labels,
            "centers": centers, "cluster_ids": cluster_ids}


def agglomerative_predict(model, X_new):
    # Agglomerative mafihosh predict asli, fa benesta5dem a2rab centroid.
    distances = np.sum(
        (X_new[:, np.newaxis, :] - model["centers"][np.newaxis, :, :]) ** 2,
        axis=2,
    )
    closest_center = np.argmin(distances, axis=1)
    return model["cluster_ids"][closest_center]


def agglomerative_fit_and_score(
    settings, X_train, X_validation, stage="tuned", seed=SEED
):
    # Ben5tar nafs 10,000 training rows fe kol trial.
    X_sample = agglomerative_get_sample(X_train, seed)

    start = time.time()
    model = agglomerative_fit(
        X_sample,
        settings["n_clusters"],
        settings["linkage"],
    )
    fit_time = time.time() - start

    # Ben3mel assignment lel validation bel nearest centroid.
    labels = agglomerative_predict(model, X_validation)
    scores = score_labels(X_validation, labels)

    result = {
        "algorithm": "agglomerative",
        "stage": stage,
        "params": str(settings),
        "n_clusters": settings["n_clusters"],
        "linkage": settings["linkage"],
        "training_sample_rows": len(X_sample),
        "fit_time_s": round(fit_time, 3),
    }
    result.update(scores)
    return result


def agglomerative_search(X_train, X_validation, seed=SEED):
    # Ben2ayes el baseline.
    baseline = agglomerative_baseline_model(seed)
    results = [
        agglomerative_fit_and_score(
            baseline, X_train, X_validation, "baseline", seed
        )
    ]

    # Benegarreb 3 le 8 clusters w 3 linkage methods.
    for k in range(3, 9):
        for method in ["ward", "complete", "average"]:
            if k == 4 and method == "ward":
                continue  # el baseline et7eseb already.

            settings = {
                "n_clusters": k,
                "linkage": method,
            }
            results.append(
                agglomerative_fit_and_score(
                    settings, X_train, X_validation, seed=seed
                )
            )

    return pd.DataFrame(results)


def agglomerative_best_model(search_table, seed=SEED):
    # Ben5tar a7san tuned setting men validation results bas.
    tuned = search_table[search_table["stage"] == "tuned"]
    best = pick_best(tuned)

    return {
        "n_clusters": int(best["n_clusters"]),
        "linkage": best["linkage"],
        "seed": seed,
    }


def agglomerative_fit_final(X_development, settings, seed=SEED):
    # Benesta5dem 10,000 rows men training + validation lel final fit.
    X_sample = agglomerative_get_sample(X_development, seed)
    model = agglomerative_fit(
        X_sample,
        settings["n_clusters"],
        settings["linkage"],
    )
    return model, model["labels"]


# =====================================================
# REQUIRED CLUSTER VISUALIZATIONS
# =====================================================

def save_pca_plot(X_development, X_test, test_labels, output_path):
    # Ben3mel PCA 3ashan nersom el clusters fe 2D.
    pca = PCA(n_components=2, random_state=SEED)
    pca.fit(X_development)
    points = pca.transform(X_test)

    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], c=test_labels, s=10, alpha=0.6)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("Clusters on Test Data (PCA)")
    plt.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_agglomerative_dendrogram(X_train, output_path, seed=SEED):
    # Dendrogram le sample smaller 3ashan el drawing teb2a wad7a.
    X_sample = agglomerative_get_sample(X_train, seed)
    X_sample = X_sample[:min(1000, len(X_sample))]

    tree = linkage(X_sample, method="ward")

    plt.figure(figsize=(12, 6))
    dendrogram(tree, truncate_mode="lastp", p=30)
    plt.title("Agglomerative Dendrogram (Ward)")
    plt.xlabel("Merged groups")
    plt.ylabel("Distance")
    plt.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
