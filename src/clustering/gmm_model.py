# gmm_model.py
# GMM (Gaussian Mixture Model): kol cluster howa normal distribution,
# w kol booking leeh probability yeb2a f kol cluster (msh bas a2rab center zay kmeans)
# nafs shakl functions Atef bta3et kmeans w agglomerative 3shan run.py yenadeehom kolohom nafs el tare2a

import time
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.mixture import GaussianMixture

from src.clustering.evaluation import score_labels, pick_best

SEED = 42

# el settings elly hanegarrabha (9 x 4 x 3 = 108 trial)
N_COMPONENTS_LIST = range(2, 11)
COVARIANCE_TYPES = ["full", "diag", "tied", "spherical"]
REG_COVAR_LIST = [1e-6, 1e-4, 1e-3]


def gmm_make_model(n_components, covariance_type, reg_covar, seed=SEED):
    # makan wa7ed bn3mel feeh el GMM 3shan kol el models ykon leha nafs el seed
    return GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        random_state=seed,
    )


def gmm_baseline_model(seed=SEED):
    # el baseline: 4 clusters, full covariance, w el reg_covar el soghayar
    return gmm_make_model(4, "full", 1e-6, seed)


def gmm_fit_and_score(model, X_train, X_validation, stage="tuned"):
    # bn3allem 3ala training bas
    start = time.time()
    model.fit(X_train)
    fit_time = time.time() - start

    # w bn2ayes 3ala validation (GMM 3ando predict asli)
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
        # AIC w BIC: lower is better. bn7sebhom 3ala validation kaman
        # 3shan kol el settings yet2arno 3ala nafs el bookings
        "aic": model.aic(X_validation),
        "bic": model.bic(X_validation),
    }
    result.update(scores)
    return result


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


def gmm_best_model(search_table, seed=SEED):
    # bn5tar a7san tuned setting mn el validation results bas (no test data)
    tuned = search_table[search_table["stage"] == "tuned"]
    best = pick_best(tuned)

    # model gedeed msh fitted bel settings el kesbana
    return gmm_make_model(
        int(best["n_clusters"]),
        best["covariance_type"],
        float(best["reg_covar"]),
        seed,
    )


def gmm_fit_final(X_development, model):
    # ba3d el tuning bn3allem 3ala train + validation ma3 ba3d
    model.fit(X_development)
    return model, model.predict(X_development)


def gmm_predict(model, X_new):
    # GMM 3ando predict, bydy kol booking el cluster elly leeh a3la probability
    return model.predict(X_new)


def gmm_plots(search_table, output_dir):
    # 3 rasmat: silhouette, AIC, BIC vs number of components, khat le kol covariance type
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    tuned = search_table[search_table["stage"] == "tuned"]

    # bnersem bas el reg_covar bta3 el model el kesban 3shan el rasma tefdal wad7a
    best = pick_best(tuned)
    tuned = tuned[tuned["reg_covar"] == best["reg_covar"]]

    for column, label in [("silhouette", "silhouette (higher is better)"),
                          ("aic", "AIC (lower is better)"),
                          ("bic", "BIC (lower is better)")]:
        plt.figure(figsize=(7, 4))
        for cov in COVARIANCE_TYPES:
            part = tuned[tuned["covariance_type"] == cov].sort_values("n_clusters")
            plt.plot(part["n_clusters"], part[column], marker="o", label=cov)
        plt.xlabel("number of components (K)")
        plt.ylabel(label)
        plt.title("GMM: " + column + " vs K (reg_covar = " + str(best["reg_covar"]) + ")")
        plt.legend()
        plt.tight_layout()
        plt.savefig(Path(output_dir) / ("gmm_" + column + ".png"), dpi=150)
        plt.close()
