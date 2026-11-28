# run.py
# runs all the clustering algorithms w y3mel el comparison table

import pandas as pd
from src.clustering.features import load_cluster_data
from src.clustering.preprocess import build_cluster_preprocessor
from src.clustering.evaluate import pick_best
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