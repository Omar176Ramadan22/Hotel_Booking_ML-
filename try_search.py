# try_search.py  (just for testing, do not commit)
import pandas as pd
from sklearn.cluster import KMeans

from src.clustering.features import load_cluster_data
from src.clustering.preprocess import build_cluster_pipeline
from src.clustering.evaluate import score_labels, pick_best

data = load_cluster_data("data/H2.csv")
X = build_cluster_pipeline().fit_transform(data)

rows = []
for k in range(2, 11):
    labels = KMeans(n_clusters=k, random_state=42, n_init=5).fit_predict(X)
    result = score_labels(X, labels)
    result["k"] = k
    rows.append(result)

table = pd.DataFrame(rows)
print(table[["k", "silhouette", "davies_bouldin", "min_cluster_share"]].round(3))

best = pick_best(table)
print("Best k:", int(best["k"]))