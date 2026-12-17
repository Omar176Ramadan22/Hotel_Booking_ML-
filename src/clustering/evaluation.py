"""El file da by2ayem el clusters w by3mel profiles lel hotel bookings."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


SEED = 42

# -------------------------------------------------
# 1. Ben7seb metrics men cluster labels.
# -------------------------------------------------

# El function de bt7seb el 3 clustering metrics w cluster-size/noise information.
def score_labels(X, labels):
    """Ben7seb clustering metrics 3ala nafs el sample 3ashan el comparison yeb2a fair."""

    X = np.asarray(X)
    labels = np.asarray(labels)

    if len(X) != len(labels):
        raise ValueError("X and labels must have the same number of rows.")

    if not np.isfinite(X).all():
        raise ValueError("X contains missing or infinite values.")

    unique_labels = np.unique(labels)
    noise_mask = labels == -1

    X_used = X[~noise_mask]
    labels_used = labels[~noise_mask]

    cluster_sizes = pd.Series(labels_used).value_counts()
    n_clusters = len(cluster_sizes)

    result = {
        "n_clusters": int(n_clusters),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "noise_share": float(noise_mask.mean()),
        "min_cluster_share": 0.0,
        "biggest_cluster_share": 0.0,
    }

    if len(cluster_sizes) > 0:
        shares = cluster_sizes / len(labels)

        result["min_cluster_share"] = float(shares.min())
        result["biggest_cluster_share"] = float(shares.max())

    # El metrics de matet7sebsh law fe cluster wa7ed bas aw kol row fe cluster lwa7do.
    if n_clusters < 2 or n_clusters >= len(labels_used):
        return result

    result["silhouette"] = float(
        silhouette_score(X_used, labels_used)
    )

    result["davies_bouldin"] = float(
        davies_bouldin_score(X_used, labels_used)
    )

    result["calinski_harabasz"] = float(
        calinski_harabasz_score(X_used, labels_used)
    )

    return result


# -------------------------------------------------
# 2. Ben5tar a7san settings lel model men validation results.
# -------------------------------------------------

# El function de betfilter el configurations elly mesh monaseba w bet5tar a7san rank.
def pick_best(
    search_table,
    min_share=0.01,
    max_noise=0.10,
    min_clusters=2,
):
    """Ben5tar a7san configuration b est5dam 3 metrics b nafs el ahammeya."""

    # Benesib el configurations elly 3andaha el 3 metrics sah w mesh NaN.
    valid = search_table.dropna(
        subset=[
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "min_cluster_share",
            "noise_share",
        ]
    ).copy()

    # Beneshil el configurations elly cluster size aw noise beta3hom mesh monaseb.
    valid = valid[
        (valid["n_clusters"] >= min_clusters)
        & (valid["min_cluster_share"] >= min_share)
        & (valid["noise_share"] <= max_noise)
    ]

    if valid.empty:
        raise ValueError(
            "No clustering configuration passed the evaluation filters."
        )

    # Benratteb el results 3ala kol metric.
    # Rank 1 ma3naha a7san result fe el metric da.
    valid["silhouette_rank"] = valid["silhouette"].rank(
        ascending=False,
        method="average"
    )

    valid["davies_bouldin_rank"] = valid["davies_bouldin"].rank(
        ascending=True,
        method="average"
    )

    valid["calinski_harabasz_rank"] = valid["calinski_harabasz"].rank(
        ascending=False,
        method="average"
    )

    # Bengama3 el ranks el talata b nafs el weight.
    valid["combined_rank"] = (
        valid["silhouette_rank"]
        + valid["davies_bouldin_rank"]
        + valid["calinski_harabasz_rank"]
    )

    # As8ar combined rank howa el a7san.
    # Law fe ta3adol, benfadel el model elly clusters beta3to balanced, ba3den Silhouette a3la.
    valid = valid.sort_values(
        [
            "combined_rank",
            "min_cluster_share",
            "silhouette",
        ],
        ascending=[True, False, False],
    )

    return valid.iloc[0]


# El function de bt2aren algorithms 3ala nafs representation w validation data.
def pick_best_model(model_candidates):
    """Ben5tar a7san algorithm men rows el models 3ala nafs el representation.

    Lazem kol row yeb2a feha validation metrics w esm el algorithm.
    Mesh ben2aren models men representations mokhtalefa ma3 ba3d.
    """
    if "algorithm" not in model_candidates.columns:
        raise ValueError("Model candidates must include an 'algorithm' column.")

    if "representation" in model_candidates.columns:
        representations = model_candidates["representation"].dropna().unique()
        if len(representations) > 1:
            raise ValueError(
                "Compare algorithms within one representation at a time."
            )

    return pick_best(model_candidates)


# El function de betgama3 natayeg kaza model/representation fe table wa7da.
def collect_results(result_tables):
    """Bengama3 search tables fe DataFrame wa7ed w benzawed esm el model w representation.

    Kol item byeb2a tuple: algorithm name, representation name, w result table.
    """
    frames = []

    for algorithm, representation, table in result_tables:
        frame = table.copy()
        frame["algorithm"] = algorithm
        frame["representation"] = representation
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)



# -------------------------------------------------
# 3. Ben3mel profile le kol cluster b values el bookings el asleya msh scaled.
# -------------------------------------------------

# El function de betshra7 kol cluster b median, percentages w aktar categories.
def build_cluster_profile(
    original_data,
    labels,
    numeric_columns=None,
    binary_columns=None,
    categorical_columns=None,
):
    """Benelakhas kol cluster b values el booking el asleya abl scaling."""

    if len(original_data) != len(labels):
        raise ValueError(
            "Original data and cluster labels must have equal lengths."
        )

    data = original_data.copy()
    data["Cluster"] = np.asarray(labels)

    if numeric_columns is None:
        numeric_columns = [
            "LeadTime",
            "TotalNights",
            "TotalGuests",
            "ADR",
            "TotalOfSpecialRequests",
        ]

    if binary_columns is None:
        binary_columns = [
            "IsRepeatedGuest",
            "HasKids",
            "HadPreviousCancellation",
        ]

    if categorical_columns is None:
        categorical_columns = [
            "MarketSegment",
            "CustomerType",
            "Meal",
            "DistributionChannel",
            "ReservedRoomType",
            "ArrivalDateMonth",
            "BookingMonth",
        ]

    numeric_columns = [
        c for c in numeric_columns if c in data.columns
    ]

    binary_columns = [
        c for c in binary_columns if c in data.columns
    ]

    categorical_columns = [
        c for c in categorical_columns if c in data.columns
    ]

    grouped = data.groupby("Cluster")

    # Ben7seb 3adad el bookings w nesbet kol cluster men kol el data.
    profile = grouped.size().to_frame("Bookings")

    profile["Share_Percent"] = (
        profile["Bookings"] / len(data) * 100
    ).round(2)

    # Benest5dem median 3ashan ba3d el values zay LeadTime momken teb2a skewed.
    for column in numeric_columns:
        profile[f"{column}_Median"] = (
            grouped[column].median().round(2)
        )

    # Ben7seb nesbet el bookings elly el binary flag beta3ha = 1.
    for column in binary_columns:
        profile[f"{column}_Percent"] = (
            grouped[column].mean() * 100
        ).round(2)

    # Benetla3 aktar category motakarrera w nesbetaha gowwa el cluster.
    for column in categorical_columns:

        modes = grouped[column].agg(
            lambda s: (
                s.mode(dropna=True).iloc[0]
                if not s.mode(dropna=True).empty
                else "Unknown"
            )
        )

        profile[f"Top_{column}"] = modes

        top_shares = grouped[column].agg(
            lambda s: (
                s.value_counts(normalize=True).max() * 100
                if s.notna().any()
                else np.nan
            )
        )

        profile[f"Top_{column}_Share_Percent"] = (
            top_shares.round(2)
        )

    return profile.reset_index()


# -------------------------------------------------
# 4. Ben2aren shahr el booking el ta2reby m3 shahr el arrival.
# -------------------------------------------------

# El function de bt2aren booking month el ta2reby m3 arrival month.
def monthly_comparison(data):
    """Ben2aren shahr el booking el ta2reby m3 shahr el wesool el actual."""

    required = ["BookingDate", "ArrivalDate"]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing date columns: {missing}"
        )

    df = data.copy()

    df["BookingMonthNumber"] = (
        pd.to_datetime(df["BookingDate"]).dt.month
    )

    df["ArrivalMonthNumber"] = (
        pd.to_datetime(df["ArrivalDate"]).dt.month
    )

    month_names = {
        i: pd.Timestamp(2000, i, 1).month_name()
        for i in range(1, 13)
    }

    booking_counts = (
        df["BookingMonthNumber"]
        .value_counts()
        .reindex(range(1, 13), fill_value=0)
    )

    arrival_counts = (
        df["ArrivalMonthNumber"]
        .value_counts()
        .reindex(range(1, 13), fill_value=0)
    )

    summary = pd.DataFrame({
        "Month": [month_names[i] for i in range(1, 13)],
        "Bookings_Made": booking_counts.values,
        "Bookings_Arriving": arrival_counts.values,
    })

    summary["Booking_Share_Percent"] = (
        summary["Bookings_Made"] / len(df) * 100
    ).round(2)

    summary["Arrival_Share_Percent"] = (
        summary["Bookings_Arriving"] / len(df) * 100
    ).round(2)

    # Law el number positive, yeb2a nesbet el arrivals aktar men nesbet el bookings fel shahr da.
    summary["Arrival_Minus_Booking_PP"] = (
        summary["Arrival_Share_Percent"]
        - summary["Booking_Share_Percent"]
    ).round(2)

    # Matrix: kol row shahr el booking, w kol column shahr el arrival; values percentages.
    matrix = pd.crosstab(
        df["BookingMonthNumber"],
        df["ArrivalMonthNumber"],
        normalize="index",
    ).reindex(
        index=range(1, 13),
        columns=range(1, 13),
        fill_value=0,
    ) * 100

    matrix.index = [month_names[i] for i in matrix.index]
    matrix.columns = [month_names[i] for i in matrix.columns]

    # Ben7afez bel year 3ashan ne2dar netabe3 el trend shahr b shahr 3abr el sneen.
    booking_trend = (
        df.groupby(df["BookingDate"].dt.to_period("M"))
        .size()
        .rename("Bookings_Made")
    )

    arrival_trend = (
        df.groupby(df["ArrivalDate"].dt.to_period("M"))
        .size()
        .rename("Bookings_Arriving")
    )

    yearly_trend = pd.concat(
        [booking_trend, arrival_trend],
        axis=1,
    ).fillna(0).astype(int)

    yearly_trend.index.name = "Year_Month"

    return {
        "summary": summary,
        "booking_arrival_matrix": matrix,
        "yearly_trend": yearly_trend,
    }
