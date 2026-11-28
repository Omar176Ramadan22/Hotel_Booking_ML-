# profile.py
# describe each cluster so we can understand it w ndilo esm

import pandas as pd
from src.clustering.features import NUMERIC_COLUMNS, FLAG_COLUMNS, CATEGORICAL_COLUMNS


def cluster_profiles(data, labels):
    # data = the 14 original columns (before scaling), labels = cluster of each booking
    df = data.copy()
    df["cluster"] = labels

    # how big is each cluster
    size = df["cluster"].value_counts().sort_index()
    share = (size / len(df) * 100).round(1)

    # numbers and flags: the average in each cluster
    averages = df.groupby("cluster")[NUMERIC_COLUMNS + FLAG_COLUMNS].mean().round(2)

    # text columns: the most common value in each cluster
    most_common = df.groupby("cluster")[CATEGORICAL_COLUMNS].agg(lambda col: col.mode()[0])

    # put everything in one table, one row per cluster
    profile = pd.concat([size.rename("size"), share.rename("share_%"), averages, most_common], axis=1)
    return profile