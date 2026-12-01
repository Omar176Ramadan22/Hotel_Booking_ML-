# kmeans_sweep.py
# K-Means: baseline, b3den bngarab k men 2 le 10, nekhtar a7sn k, w nefham kol cluster (group) eh.
# Mafeesh train/test split 3shan el clustering mafeeh target: bn3mel fit 3ala kol el bookings.
#
# Shaghalo mn el folder el asasy bta3 el project:
#     python -m src.clustering.kmeans_sweep

from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")            # byersem fe files, mesh me7tag window
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from src.clustering.features import load_cluster_data, NUMERIC_COLUMNS, FLAG_COLUMNS
from src.clustering.preprocess import build_cluster_pipeline
from src.clustering.evaluate import score_labels, pick_best

# ---------- Settings ----------
K_VALUES = list(range(2, 11))     # el k elly hngarabha: 2, 3, ... 10
BASELINE_K = 4                    # k bta3 el baseline 
SEED = 42                         # nafs el seed kol mara, 3shan el natega tebqa sabta
TABLES_DIR = Path("outputs/tables")
FIGURES_DIR = Path("outputs/figures")


def run_kmeans(X, k):
    # run wa7da men K-Means be k mo3ayan: btargga3 el labels (raqam el cluster le kol booking) w row bel scores
    model = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = model.fit_predict(X)

    row = score_labels(X, labels)      # silhouette, davies_bouldin, ...
    row["k"] = k
    row["inertia"] = float(model.inertia_)
    return labels, row


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. El data w el preprocessing (log, scale, one-hot): X = arqam bas
    data = load_cluster_data()
    X = build_cluster_pipeline().fit_transform(data)
    print("Data ready:", X.shape)

    # 2. Baseline: k = 4 bas
    _, baseline = run_kmeans(X, BASELINE_K)

    # 3. Sweep: bngarab kol k, w kol k yeb2a row fel table
    rows = []
    for k in K_VALUES:
        _, row = run_kmeans(X, k)
        rows.append(row)
        print("k =", k, "| silhouette", round(row["silhouette"], 3))
    sweep = pd.DataFrame(rows)

    # 4. Nekhtar a7sn k bel scores bas (abadan mesh bel IsCanceled)
    best_k = int(pick_best(sweep)["k"])

    # 5. Baseline ma3 el tuned (el k el gdeed) fe table wa7ed
    labels, tuned = run_kmeans(X, best_k)
    comparison = pd.DataFrame([baseline, tuned])
    comparison.insert(0, "version", ["baseline (k = " + str(BASELINE_K) + ")", "tuned (best k)"])
    comparison = comparison[["version", "k", "silhouette", "davies_bouldin", "calinski_harabasz",
                             "inertia", "min_cluster_share", "biggest_cluster_share"]]

    # 6. Nefham kol cluster: el motawaset bta3 kol column fe kol cluster (data el asleya, abl el scaling)
    profile = data[NUMERIC_COLUMNS + FLAG_COLUMNS].copy()
    profile["cluster"] = labels
    profile = profile.groupby("cluster").mean().round(2)
    profile["bookings"] = pd.Series(labels).value_counts().sort_index()
    profile["share_%"] = (profile["bookings"] / len(labels) * 100).round(1)

    # 7. Nehfaz el tables
    sweep.to_csv(TABLES_DIR / "kmeans_k_sweep.csv", index=False)
    comparison.to_csv(TABLES_DIR / "kmeans_baseline_vs_tuned.csv", index=False)
    profile.to_csv(TABLES_DIR / "kmeans_cluster_profile.csv")

    # 8. Nersem 3 plots: kol wa7da score 3ala el y w k 3ala el x, w khat 3and a7sn k
    plots = [
        ("inertia", "Elbow plot (look for where the drop slows down)", "kmeans_elbow.png"),
        ("silhouette", "Silhouette vs k (higher is better)", "kmeans_silhouette_vs_k.png"),
        ("davies_bouldin", "Davies-Bouldin vs k (lower is better)", "kmeans_davies_bouldin_vs_k.png"),
    ]
    for column, title, file_name in plots:
        plt.figure(figsize=(6.5, 4))
        plt.plot(sweep["k"], sweep[column], marker="o")
        plt.axvline(best_k, color="gray", linestyle="--", label="chosen k = " + str(best_k))
        plt.title(title)
        plt.xlabel("k (number of clusters)")
        plt.ylabel(column)
        plt.xticks(sweep["k"])
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / file_name, dpi=150)
        plt.close()

    print()
    print(sweep[["k", "silhouette", "davies_bouldin", "inertia", "min_cluster_share"]].round(3).to_string(index=False))
    print()
    print(comparison.round(3).to_string(index=False))
    print()
    print("The groups (average of each column):")
    print(profile.to_string())
    print()
    print("Chosen k:", best_k)


if __name__ == "__main__":
    main()