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


def name_clusters(profile):
    # simple rules based on what we saw in the profile table
    names = []
    for cluster, row in profile.iterrows():
        if row["HasKids"] >= 0.5:
            name = "Families with kids"
        elif row["MarketSegment"] == "Corporate" or row["IsRepeatedGuest"] >= 0.2:
            name = "Business / repeat guests (short, last-minute)"
        elif row["LeadTime"] >= 60:
            name = "Couples booking early online"
        else:
            name = "Other bookings"
        names.append(name)

    # add the names as the first column
    profile = profile.copy()
    profile.insert(0, "name", names)
    return profile