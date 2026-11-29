# run.py
# runs all the clustering algorithms w y3mel el comparison table

import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA
from src.clustering.features import load_cluster_data
from src.clustering.preprocess import build_cluster_preprocessor
from src.clustering.evaluate import pick_best
from src.clustering.profile import cluster_profiles, name_clusters
from src.clustering import gmm

# the algorithms we run. when Atef's files are merged we add kmeans, agglomerative bardo here
ALGORITHMS = [gmm]


def run_all(out_dir="outputs"):
    # same data and preprocessing for every algorithm, so the comparison is fair
    data = load_cluster_data()
    X = build_cluster_preprocessor().fit_transform(data)

    comparison = []
    for algo in ALGORITHMS:
        print("running", algo.NAME, "...")

        # try all the settings and save the full table + the plots
        table = algo.search(X)
        table.to_csv(out_dir + "/tables/clustering_search_" + algo.NAME + ".csv", index=False)
        algo.plots(X, table, out_dir + "/figures")

        # for the comparison: the baseline row and the best tuned row
        baseline = table[table["stage"] == "baseline"].iloc[0]
        best = pick_best(table[table["stage"] == "tuned"])
        comparison.append(baseline)
        comparison.append(best)

    comparison = pd.DataFrame(comparison).reset_index(drop=True)
    comparison.to_csv(out_dir + "/tables/clustering_comparison.csv", index=False)
    return data, X, comparison



def final_model(data, X, comparison, out_dir="outputs"):
    # choose the winner between the algorithms (only the tuned rows)
    winner = pick_best(comparison[comparison["stage"] == "tuned"])
    print("winner:", winner["algorithm"], winner["params"], "k =", winner["k"])

    # find the file of the winning algorithm
    for algo in ALGORITHMS:
        if algo.NAME == winner["algorithm"]:
            chosen = algo

    # rebuild the best model from its search table w n3melo fit on all the data
    table = pd.read_csv(out_dir + "/tables/clustering_search_" + chosen.NAME + ".csv")
    model = chosen.best_model(table)
    labels = model.fit_predict(X)

    # describe w name the clusters
    profile = name_clusters(cluster_profiles(data, labels))
    profile.to_csv(out_dir + "/tables/clustering_profiles.csv")

    # PCA: squeeze the 48 columns into 2 so we can draw the clusters
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.sum() * 100

    plt.figure(figsize=(7, 5))
    for cluster in sorted(set(labels)):
        mask = labels == cluster
        plt.scatter(points[mask, 0], points[mask, 1], s=2, alpha=0.4,
                    label=profile.loc[cluster, "name"])
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(chosen.NAME + " clusters on 2 PCA components (" + str(round(explained, 1)) + "% of variance)")
    plt.legend(markerscale=5)
    plt.tight_layout()
    plt.savefig(out_dir + "/figures/clustering_pca_2d.png")
    plt.close()

    return model, labels, profile


def run_cluster(out_dir="outputs"):
    # 1) try all algorithms + comparison table
    data, X, comparison = run_all(out_dir)

    # 2) the winner: profiles, names, PCA plot
    model, labels, profile = final_model(data, X, comparison, out_dir)

    # 3) save the fitted preprocessor + model + names so the app can use them later
    preprocessor = build_cluster_preprocessor().fit(data)
    joblib.dump({"preprocessor": preprocessor, "model": model, "names": profile["name"].to_dict()},
                "artifacts/clustering_model.joblib")

    # print a short summary
    print(comparison[["algorithm", "stage", "params", "k", "silhouette", "davies_bouldin"]].round(3))
    print(profile[["name", "size", "share_%"]])