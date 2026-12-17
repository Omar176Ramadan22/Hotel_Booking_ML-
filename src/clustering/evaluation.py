# evaluation.py
# el functions el moshtaraka elly kol el clustering models (kmeans, gmm, agglomerative) bteste5demha
# 3shan kolohom yet2aymo b nafs el tare2a w el comparison yeb2a fair

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]


# 1) el scores bta3et clustering wa7ed
def score_labels(X, labels):
    X = np.asarray(X)
    labels = np.asarray(labels)

    number_of_clusters = len(np.unique(labels))
    cluster_sizes = pd.Series(labels).value_counts(normalize=True)   # share of each cluster

    scores = {
        "found_clusters": number_of_clusters,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "min_cluster_share": cluster_sizes.min(),
        "biggest_cluster_share": cluster_sizes.max(),
    }

    # lw el model ady cluster wa7ed bs, el scores msh bt3raf tetghseb
    # so we leave them NaN badal ma el search kollo y2a3, w pick_best hayshel el row da
    if number_of_clusters < 2 or number_of_clusters >= len(labels):
        return scores

    scores["silhouette"] = silhouette_score(X, labels)                  # higher is better
    scores["davies_bouldin"] = davies_bouldin_score(X, labels)          # lower is better
    scores["calinski_harabasz"] = calinski_harabasz_score(X, labels)    # higher is better
    return scores


# 2) n5tar a7san setting mn el validation results (never the test)
def pick_best(search_table, min_cluster_share=0.01):
    # shel el rows elly el scores bta3etha NaN (model ady cluster wa7ed)
    results = search_table.dropna(subset=["silhouette", "davies_bouldin", "calinski_harabasz"]).copy()

    # shel el settings elly 3amla cluster soghayar awy (a2al mn 1% mn el bookings)
    results = results[results["min_cluster_share"] >= min_cluster_share].copy()

    if len(results) == 0:
        print("WARNING: no setting passed the filters")
        return None

    # n3mel rank le kol metric, rank 1 = el a7san
    results["silhouette_rank"] = results["silhouette"].rank(ascending=False)
    results["davies_rank"] = results["davies_bouldin"].rank(ascending=True)
    results["calinski_rank"] = results["calinski_harabasz"].rank(ascending=False)

    # el average rank el as8ar yeksab, w lw t3adol el silhouette el a3la yeksab
    results["average_rank"] = (results["silhouette_rank"] + results["davies_rank"]
                               + results["calinski_rank"]) / 3
    results = results.sort_values(["average_rank", "silhouette"], ascending=[True, False])
    return results.iloc[0]


# 3) n2ool kol cluster feeh eh, bel values el asleya (msh el scaled)
def build_cluster_profile(original_data, labels):
    numeric_columns = ["LeadTime", "TotalNights", "TotalGuests", "ADR", "TotalOfSpecialRequests"]
    binary_columns = ["IsRepeatedGuest", "HasKids", "HadPreviousCancellation"]
    categorical_columns = ["MarketSegment", "CustomerType", "Meal", "ArrivalDateMonth", "BookingMonth"]

    data = original_data.copy()
    data["Cluster"] = np.asarray(labels)

    profile_rows = []
    for cluster_id, group in data.groupby("Cluster"):
        row = {
            "Cluster": cluster_id,
            "Bookings": len(group),
            "Share_Percent": round(len(group) / len(data) * 100, 2),
        }

        # median 3shan el data feeha values kbeera awy (zay lead time) btbawaz el mean
        for column in numeric_columns:
            row[column + "_Median"] = group[column].median()

        # el mean bta3 column 0/1 = nesbet el bookings elly 3andaha 1
        for column in binary_columns:
            row[column + "_Percent"] = round(group[column].mean() * 100, 2)

        # akter category motakarrera f el cluster w nesbetha ad eh
        for column in categorical_columns:
            counts = group[column].value_counts()
            row["Top_" + column] = counts.index[0]
            row["Top_" + column + "_Percent"] = round(counts.iloc[0] / counts.sum() * 100, 2)

        profile_rows.append(row)

    return pd.DataFrame(profile_rows)


# 4) n2aren el shahr elly el nas 7agazo feeh bel shahr elly geyo feeh
def monthly_comparison(data):
    df = data.copy()
    df["BookingMonth"] = df["BookingDate"].dt.month
    df["ArrivalMonth"] = df["ArrivalDate"].dt.month
    df["ArrivalYear"] = df["ArrivalDate"].dt.year

    all_months = list(range(1, 13))

    # 3add el bookings f kol shahr
    booking_counts = df["BookingMonth"].value_counts().reindex(all_months, fill_value=0)
    arrival_counts = df["ArrivalMonth"].value_counts().reindex(all_months, fill_value=0)

    summary = pd.DataFrame({
        "Month": MONTH_NAMES,
        "Bookings_Made": booking_counts.values,
        "Bookings_Arriving": arrival_counts.values,
    })
    summary["Booking_Share_Percent"] = (summary["Bookings_Made"] / len(df) * 100).round(2)
    summary["Arrival_Share_Percent"] = (summary["Bookings_Arriving"] / len(df) * 100).round(2)

    # el data mn July 2015 l August 2017, so July w August show up 3 years w el ba2y 2 bs
    # so we divide each month by how many years we saw it
    years_seen = df.groupby("ArrivalMonth")["ArrivalYear"].nunique().reindex(all_months)
    summary["Avg_Arrivals_Per_Year"] = (arrival_counts / years_seen).round(0).values

    # booking months: only one full year (Sep 2015 - Aug 2016)
    # leh? 99.3% of bookings have lead time under 365 days, so we see almost all their arrivals
    full_year = df[(df["BookingDate"] >= "2015-09-01") & (df["BookingDate"] < "2016-09-01")]
    full_year_counts = full_year["BookingMonth"].value_counts().reindex(all_months, fill_value=0)
    summary["Bookings_Made_Sep15_Aug16"] = full_year_counts.values

    # median lead time: el nas bt7goz badry ad eh f kol month
    summary["Median_LeadTime_BookingMonth"] = df.groupby("BookingMonth")["LeadTime"].median().reindex(all_months).values
    summary["Median_LeadTime_ArrivalMonth"] = df.groupby("ArrivalMonth")["LeadTime"].median().reindex(all_months).values

    # matrix: kol row = shahr el 7agz, kol column = shahr el wesool
    # crosstab bey3ed, w normalize="index" by7awel kol row l percentages
    matrix = pd.crosstab(df["BookingMonth"], df["ArrivalMonth"], normalize="index")
    matrix = matrix.reindex(index=all_months, columns=all_months, fill_value=0) * 100
    matrix.index = MONTH_NAMES
    matrix.columns = MONTH_NAMES
    matrix = matrix.round(2)

    # el trend shahr b shahr (year + month) 3shan nshoof el patterns bet8ayar ezay
    booking_trend = df.groupby(df["BookingDate"].dt.to_period("M")).size().rename("Bookings_Made")
    arrival_trend = df.groupby(df["ArrivalDate"].dt.to_period("M")).size().rename("Bookings_Arriving")
    yearly_trend = pd.concat([booking_trend, arrival_trend], axis=1)

    # fill el months elly mafihash wala booking b 0 3shan el trend may2fezsh
    every_month = pd.period_range(yearly_trend.index.min(), yearly_trend.index.max(), freq="M")
    yearly_trend = yearly_trend.reindex(every_month).fillna(0).astype(int)
    yearly_trend.index.name = "Year_Month"

    return {
        "summary": summary,
        "booking_arrival_matrix": matrix,
        "yearly_trend": yearly_trend,
    }
