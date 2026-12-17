# models.py
# el 3 clustering models: K-Means, Agglomerative w GMM
# kol model leeh nafs el functions: baseline_model, fit_and_score, search, best_model, fit_final, predict
# 3shan run.py yenadeehom kolohom b nafs el tare2a

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

from src.clustering.evaluation import score_labels, pick_best

SEED = 42
AGGLOMERATIVE_SAMPLE_SIZE = 10_000


# =====================================================
# K-MEANS
# =====================================================

# K-Means baseline: 4 clusters w 10 initial starting points.
def kmeans_baseline_model(seed=SEED):
    # Ben3mel baseline model be 4 clusters w 10 starts.
    return KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=10,
        random_state=seed,
    )


# Benfit K-Means 3ala training w ben2ayemo 3ala validation.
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


# Benegarreb K w n_init mokhtalefin w benesaggel validation metrics.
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


# Benrega3 K-Means model b a7san settings men search table.
def kmeans_best_model(search_table, seed=SEED):
    # Ben2aren baseline m3 kol tuned configurations sawa.
    best = pick_best(search_table)

    return KMeans(
        n_clusters=int(best["n_clusters"]),
        init="k-means++",
        n_init=int(best["n_init"]),
        random_state=seed,
    )


# Ben3eed fit lel model 3ala development data (train + validation).
def kmeans_fit_final(X_development, model):
    # Ben3alem el model 3ala train + validation ba3d ma ne5las tuning.
    model.fit(X_development)
    return model, model.labels_


# Benetla3 cluster label le new bookings.
def kmeans_predict(model, X_new):
    # K-Means 3ando predict 3ashan yedee label le bookings gedeeda.
    return model.predict(X_new)


# =====================================================
# AGGLOMERATIVE CLUSTERING
# =====================================================

# Agglomerative baseline: 4 clusters w Ward linkage.
def agglomerative_baseline_model(seed=SEED):
    # El baseline: 4 clusters w Ward linkage.
    return {"n_clusters": 4, "linkage": "ward", "seed": seed}


# Agglomerative sa3b w ta2eel, fa benesta5dem sample mo7adad mn el training.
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


# Benfit hierarchical clustering w ben7seb center le kol cluster lel prediction el ta2reby.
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


# Mafish predict asli lel Agglomerative, fa benekhtar a2rab cluster center.
def agglomerative_predict(model, X_new):
    # Agglomerative mafihosh predict asli, fa benesta5dem a2rab centroid.
    distances = np.sum(
        (X_new[:, np.newaxis, :] - model["centers"][np.newaxis, :, :]) ** 2,
        axis=2,
    )
    closest_center = np.argmin(distances, axis=1)
    return model["cluster_ids"][closest_center]


# Benfit Agglomerative 3ala training sample w ben2ayem validation bel nearest center.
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


# Benegarreb adad clusters w linkage methods mokhtalefa.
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

# Benrega3 settings el Agglomerative elly kasbet a7san combined rank.
def agglomerative_best_model(search_table, seed=SEED):
    # Ben2aren baseline m3 kol tuned configurations sawa.
    best = pick_best(search_table)

    return {
        "n_clusters": int(best["n_clusters"]),
        "linkage": best["linkage"],
        "seed": seed,
    }

# Ben3eed training 3ala development sample w benetla3 labels le kol development rows.
def agglomerative_fit_final(X_development, settings, seed=SEED):
    # Benfit Agglomerative 3ala sample representative men development data.
    X_sample = agglomerative_get_sample(X_development, seed)

    model = agglomerative_fit(
        X_sample,
        settings["n_clusters"],
        settings["linkage"],
    )

    # Ben3ayen cluster le kol development booking b a2rab centroid.
    development_labels = agglomerative_predict(
        model,
        X_development
    )

    return model, development_labels

# =====================================================
# GMM (GAUSSIAN MIXTURE MODEL)
# =====================================================
# Kol GMM component byemthel normal distribution, w kol booking leha probability fe kol component.
# Mesh bas a2rab center zay K-Means; GMM byest5dem probabilities.

# el settings elly hanegarrabha (9 x 4 x 3 = 108 trial)
N_COMPONENTS_LIST = range(2, 11)
COVARIANCE_TYPES = ["full", "diag", "tied", "spherical"]
REG_COVAR_LIST = [1e-6, 1e-4, 1e-3]


# Function wa7da betbny GMM b settings mo3ayana w seed sabet.
def gmm_make_model(n_components, covariance_type, reg_covar, seed=SEED):
    # makan wa7ed bn3mel feeh el GMM 3shan kol el models ykon leha nafs el seed
    return GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        random_state=seed,
    )


# GMM baseline: 4 components w full covariance.
def gmm_baseline_model(seed=SEED):
    # el baseline: 4 clusters, full covariance, w el reg_covar el soghayar
    return gmm_make_model(4, "full", 1e-6, seed)


# Benfit GMM 3ala training w ben2ayem predictions 3ala validation.
def gmm_fit_and_score(model, X_train, X_validation, stage="tuned"):
    # Ben3alem el model 3ala training data bas.
    start = time.time()
    model.fit(X_train)
    fit_time = time.time() - start

    # Ben2ayem cluster assignments 3ala validation data.
    labels = model.predict(X_validation)
    scores = score_labels(X_validation, labels)

    result = {
        "algorithm": "gmm",
        "stage": stage,
        "n_clusters": model.n_components,
        "covariance_type": model.covariance_type,
        "reg_covar": model.reg_covar,
        "converged": model.converged_,
        "fit_time_s": round(fit_time, 3),

        # Ben7seb AIC w BIC 3ala nafs el training data elly et3alem 3aleha el model.
        "aic": model.aic(X_train),
        "bic": model.bic(X_train),
    }

    result.update(scores)
    return result


# Benegarreb 108 combinations men components, covariance w regularization.
def gmm_search(X_train, X_validation, seed=SEED):
    # el baseline awel 7aga 3shan n2arn beeh
    results = [
        gmm_fit_and_score(gmm_baseline_model(seed), X_train, X_validation, "baseline")
    ]

    # grid search 3ady: kol el combinations (108 bs, so mesh me7tageen optuna)
    for k in N_COMPONENTS_LIST:
        for cov in COVARIANCE_TYPES:
            for reg in REG_COVAR_LIST:
                if k == 4 and cov == "full" and reg == 1e-6:
                    continue  # da el baseline, et7seb already

                model = gmm_make_model(k, cov, reg, seed)
                results.append(gmm_fit_and_score(model, X_train, X_validation))

    return pd.DataFrame(results)


# Benekhtar a7san GMM configuration men el models elly converged.
def gmm_best_model(search_table, seed=SEED):
    # Benesib bas el GMM models elly converged benaga7.
    valid = search_table[
        search_table["converged"] == True
    ].copy()

    if valid.empty:
        raise ValueError("No converged GMM configurations were found.")

    # Compare baseline and tuned configurations.
    best = pick_best(valid)

    return gmm_make_model(
        int(best["n_clusters"]),
        best["covariance_type"],
        float(best["reg_covar"]),
        seed,
    )

# Ben3eed fit lel GMM 3ala kol development data.
def gmm_fit_final(X_development, model):
    # ba3d el tuning bn3allem 3ala train + validation ma3 ba3d
    model.fit(X_development)
    return model, model.predict(X_development)


# Benetla3 cluster elly leeh a3la probability lel booking.
def gmm_predict(model, X_new):
    # GMM 3ando predict, bydy kol booking el cluster elly leeh a3la probability
    return model.predict(X_new)


# Benersom charts 3ashan n2aren GMM search results.
def gmm_plots(search_table, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Benesib bas el tuned GMM models elly converged benaga7.
    tuned = search_table[
        (search_table["stage"] == "tuned") &
        (search_table["converged"] == True)
    ].copy()

    if tuned.empty:
        raise ValueError("No converged GMM configurations to plot.")

    # Bengeeb a7san configuration men el validation results.
    best = pick_best(tuned)

    # Benesib a7san reg_covar 3ashan el charts teb2a ashal fel mo2arana.
    tuned = tuned[tuned["reg_covar"] == best["reg_covar"]]

    for column, label in [
        ("silhouette", "Silhouette (higher is better)"),
        ("aic", "AIC (lower is better)"),
        ("bic", "BIC (lower is better)")
    ]:
        plt.figure(figsize=(7, 4))

        for cov in COVARIANCE_TYPES:
            part = tuned[
                tuned["covariance_type"] == cov
            ].sort_values("n_clusters")

            plt.plot(
                part["n_clusters"],
                part[column],
                marker="o",
                label=cov
            )

        plt.xlabel("Number of components (K)")
        plt.ylabel(label)
        plt.title(
            "GMM: " + column +
            " vs K (reg_covar = " +
            str(best["reg_covar"]) + ")"
        )
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            Path(output_dir) / ("gmm_" + column + ".png"),
            dpi=150
        )
        plt.close()
# =====================================================
# El visualizations el matlooba lel clustering.
# =====================================================

# Benfit PCA 3ala development data w benersom test bookings fe 2D.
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


# Benersom dendrogram 3ala sample soghayar 3ashan el drawing mayeb2ash ta2eel.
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


# =====================================================
# Dictionary de betgama3 functions beta3 kol model fe makan wa7ed.
# =====================================================
# experiments.py byesta5dem el dictionary da 3ashan yendeh kol models b nafs el taree2a.
# Khod balak: Agglomerative best_model byeraga3 settings dictionary, mesh sklearn model.
# agglomerative_fit_final w agglomerative_predict 3arfeen yet3amalo m3ah, fa el workflow tamam.

MODELS = {
    "kmeans": {
        "baseline_model": kmeans_baseline_model,
        "fit_and_score": kmeans_fit_and_score,
        "search": kmeans_search,
        "best_model": kmeans_best_model,
        "fit_final": kmeans_fit_final,
        "predict": kmeans_predict,
    },
    "gmm": {
        "baseline_model": gmm_baseline_model,
        "fit_and_score": gmm_fit_and_score,
        "search": gmm_search,
        "best_model": gmm_best_model,
        "fit_final": gmm_fit_final,
        "predict": gmm_predict,
    },
    "agglomerative": {
        "baseline_model": agglomerative_baseline_model,
        "fit_and_score": agglomerative_fit_and_score,
        "search": agglomerative_search,
        "best_model": agglomerative_best_model,
        "fit_final": agglomerative_fit_final,
        "predict": agglomerative_predict,
    },
}
