# agglomerative.py
# Agglomerative Clustering: bngarab k (2 le 10) w 3 anwa3 linkage, w nersem el dendrogram, 3ala sample 10k.
# Leh sample? el algorithm byhseb el masafa bayn kol 2 bookings: 53k booking = 22 GB RAM, 10k = a2al mn 1 GB.
#
# Shaghalo mn el folder el asasy bta3 el project:
#     python -m src.clustering.agglomerative

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # byersem fe files, mesh me7tag window
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage as build_tree, dendrogram
from sklearn.cluster import AgglomerativeClustering

from src.clustering.features import load_cluster_data
from src.clustering.preprocess import build_cluster_pipeline
from src.clustering.evaluate import score_labels, pick_best

# ---------- Settings ----------
SAMPLE_SIZE = 10000                          # 3add el bookings fel sample
SEED = 42                                    # 3shan el sample yeb2a nafso kol mara
K_VALUES = list(range(2, 11))                # el k elly hngarabha: 2, 3, ... 10
LINKAGES = ["ward", "complete", "average"]   # tare2et el 2ias bayn el clusters (single msh hena: bey3mel cluster kbeera wa7da)
BASELINE_K = 4                               # k bta3 el baseline
BASELINE_LINKAGE = "ward"                    # linkage bta3 el baseline
TABLES_DIR = Path("outputs/tables")
FIGURES_DIR = Path("outputs/figures")


def run_agglomerative(X, k, linkage):
    # run wa7da be k w linkage mo3ayanin, w btargga3 row wa7da bel scores
    labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)

    row = score_labels(X, labels)      # silhouette, davies_bouldin, ...
    row["k"] = k
    row["linkage"] = linkage
    return row


def plot_k(sweep, column, title, ylabel, best_k, file_name):
    # rasma wa7da: khat le kol linkage, el score 3ala el y, w k 3ala el x, w khat 3and a7sn k
    plt.figure(figsize=(6.5, 4))
    for linkage in LINKAGES:
        part = sweep[sweep["linkage"] == linkage]
        plt.plot(part["k"], part[column], marker="o", label=linkage)
    plt.axvline(best_k, color="gray", linestyle="--", label="chosen k = " + str(best_k))
    plt.title(title)
    plt.xlabel("k (number of clusters)")
    plt.ylabel(ylabel)
    plt.xticks(K_VALUES)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / file_name, dpi=150)
    plt.close()


def plot_dendrogram(X_sample, linkage, best_k):
    # dendrogram = shagaret el merge: kol marra cluster2 benzeed w by-merge-o. 10k leaf mesh ma2rooa,
    # fa bnersem a5er 30 merge bas (truncate_mode="lastp")
    tree = build_tree(X_sample, method=linkage)

    # el khat el a7mar bye2ta3 el shagara le best_k clusters
    cut_height = (tree[-best_k, 2] + tree[-(best_k - 1), 2]) / 2

    plt.figure(figsize=(9, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, no_labels=True)
    plt.axhline(cut_height, color="red", linestyle="--", label="cut for k = " + str(best_k))
    plt.title("Dendrogram (" + linkage + ", last 30 merges, sample of " + str(len(X_sample)) + ")")
    plt.xlabel("groups of bookings (the 30 last merges only)")
    plt.ylabel("distance when merged")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "agglomerative_dendrogram.png", dpi=150)
    plt.close()


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. El data w el preprocessing
    data = load_cluster_data()
    X = build_cluster_pipeline().fit_transform(data)

    # 2. Sample 10k booking 3ashwa2y (be seed sabet) w nesta5dem nafs el sample ll kol 7aga
    chosen = np.random.RandomState(SEED).choice(len(X), size=SAMPLE_SIZE, replace=False)
    X_sample = X[chosen]
    print("Sample:", X_sample.shape)

    # 3. Baseline: ward + k = 4 bas
    baseline = run_agglomerative(X_sample, BASELINE_K, BASELINE_LINKAGE)

    # 4. Tuning: bngarab kol linkage m3a kol k, w kol wa7da row fel table
    rows = []
    for linkage in LINKAGES:
        for k in K_VALUES:
            row = run_agglomerative(X_sample, k, linkage)
            rows.append(row)
            print(linkage, "| k =", k, "| silhouette", round(row["silhouette"], 3))
    sweep = pd.DataFrame(rows)

    # 5. Nekhtar a7sn (linkage, k) bel scores bas (abadan mesh bel IsCanceled).
    # pick_best bytla3 ay setting feeha cluster a2al mn 1% (complete w average bey3mlo kteer keda
    # w el silhouette bta3hom bykoon 3ali we7esh bsabab el clusters di).
    best = pick_best(sweep)
    best_k = int(best["k"])
    best_linkage = best["linkage"]

    # 6. Baseline ma3 el tuned fe table wa7ed
    tuned = run_agglomerative(X_sample, best_k, best_linkage)
    comparison = pd.DataFrame([baseline, tuned])
    comparison.insert(0, "version", ["baseline (ward, k = " + str(BASELINE_K) + ")", "tuned (best linkage + k)"])
    comparison = comparison[["version", "linkage", "k", "silhouette", "davies_bouldin", "calinski_harabasz",
                             "min_cluster_share", "biggest_cluster_share"]]

    # 7. Nehfaz el tables w el plots
    sweep.to_csv(TABLES_DIR / "agglomerative_sweep.csv", index=False)
    comparison.to_csv(TABLES_DIR / "agglomerative_baseline_vs_tuned.csv", index=False)
    plot_k(sweep, "silhouette", "Agglomerative: silhouette vs k (higher is better)",
           "silhouette", best_k, "agglomerative_silhouette_vs_k.png")
    plot_k(sweep, "davies_bouldin", "Agglomerative: Davies-Bouldin vs k (lower is better)",
           "davies-bouldin", best_k, "agglomerative_davies_bouldin_vs_k.png")
    plot_dendrogram(X_sample, best_linkage, best_k)

    print()
    print(sweep[["linkage", "k", "silhouette", "davies_bouldin", "min_cluster_share"]].round(3).to_string(index=False))
    print()
    print(comparison.round(3).to_string(index=False))
    print()
    print("Chosen:", best_linkage, "with k =", best_k)


if __name__ == "__main__":
    main()