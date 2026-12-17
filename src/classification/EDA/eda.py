"""Training-only EDA, feature-to-target summaries, and diagnostic plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..config import TARGET, get_output_dir
from ..preprocessing.preprocessing import FEATURE_NOTES, POST_BOOKING, get_data
from ..utils import display, save_and_show


MIN_GROUP_SIZE = 30
MAX_PLOT_GROUPS = 15
NUMERIC_BINS = 10


def _feature_groups(series, numeric_bins=NUMERIC_BINS):
    """Return readable groups, binning only high-cardinality numeric columns."""
    values = series.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(values) and values.nunique(dropna=True) > 20:
        bins = min(numeric_bins, int(values.nunique(dropna=True)))
        groups = pd.qcut(values, q=bins, duplicates="drop")
        labels = groups.astype("string").fillna("Missing")
        return labels, f"Training quantile bins (up to {bins})"
    labels = values.astype("string").fillna("Missing")
    return labels, "Observed category/value"


def feature_cancellation_rates(X_train, y_train, min_group_size=MIN_GROUP_SIZE):
    """Group each training feature with IsCanceled and compute its mean rate.

    Since IsCanceled is binary, the grouped mean is the empirical cancellation
    rate. High-cardinality numeric fields are binned using training values only.
    Counts are retained so rare groups are not misread as stable patterns.
    """
    target = pd.Series(y_train).reset_index(drop=True).astype("int8")
    frames = []
    for feature in X_train.columns:
        groups, grouping_method = _feature_groups(X_train[feature])
        grouped = (
            pd.DataFrame({"Group": groups, TARGET: target})
            .groupby("Group", dropna=False, observed=True)[TARGET]
            .agg(Bookings="size", Cancellations="sum", Cancellation_Rate="mean")
            .reset_index()
        )
        grouped.insert(0, "Feature", feature)
        grouped["Grouping_Method"] = grouping_method
        grouped["At_Least_Minimum_Support"] = grouped["Bookings"] >= min_group_size
        grouped["Use_Note"] = (
            "Leakage diagnostic only; excluded from primary predictors"
            if feature in POST_BOOKING
            else "Association only; not a causal effect"
        )
        frames.append(grouped)
    if not frames:
        return pd.DataFrame(columns=[
            "Feature", "Group", "Bookings", "Cancellations", "Cancellation_Rate",
            "Grouping_Method", "At_Least_Minimum_Support", "Use_Note",
        ])
    return pd.concat(frames, ignore_index=True)


def _plot_target_rates(rate_table, output_dir, min_group_size=MIN_GROUP_SIZE):
    """Plot supported cancellation-rate groups for every model input column."""
    plot_features = []
    for feature, rows in rate_table.groupby("Feature", sort=False):
        supported = rows.loc[rows["Bookings"] >= min_group_size]
        if supported.empty:
            continue
        if len(supported) > MAX_PLOT_GROUPS:
            supported = supported.nlargest(MAX_PLOT_GROUPS, "Cancellation_Rate")
        plot_features.append((feature, supported.sort_values("Cancellation_Rate")))

    per_page = 6
    for start in range(0, len(plot_features), per_page):
        page = plot_features[start:start + per_page]
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for ax, (feature, rows) in zip(axes.ravel(), page):
            sns.barplot(data=rows, x="Group", y="Cancellation_Rate", ax=ax, color="steelblue")
            ax.set_title(f"{feature}: training cancellation rate")
            ax.set_xlabel("Feature group")
            ax.set_ylabel("Mean(IsCanceled)")
            ax.tick_params(axis="x", rotation=45)
        for ax in axes.ravel()[len(page):]:
            ax.set_visible(False)
        fig.suptitle("Feature-level cancellation rates — training data only", y=1.01)
        fig.tight_layout()
        save_and_show(
            fig, f"feature_target_rates_{start // per_page + 1:02d}.png",
            output_dir=output_dir,
        )


def _build_feature_audit(df, primary_cols):
    rows = []
    for column in df.columns:
        if column == TARGET:
            decision = "Target only"
        elif column in POST_BOOKING:
            decision = "Exclude: post-booking or high-risk leakage"
        elif column not in primary_cols:
            decision = "Exclude from primary model; see feature note"
        else:
            decision = "Keep provisionally; verify capture time"
        rows.append({
            "Feature": column,
            "Decision": decision,
            "Feature_Note": FEATURE_NOTES.get(column, "Document provenance before deployment"),
        })
    return pd.DataFrame(rows)


def run(data=None, output_dir=None, min_group_size=MIN_GROUP_SIZE):
    """Run the exploratory audit and save tables and figures for one run."""
    data = data or get_data()
    output_dir = Path(output_dir) if output_dir else get_output_dir()
    # EDA deliberately includes excluded/leakage-risk fields for audit visibility.
    # Modeling uses only data.X_train_primary.
    X_train = data.X_train_all.copy()
    y_train = pd.Series(data.y_train, index=X_train.index, name=TARGET)

    target_counts = y_train.value_counts().reindex([0, 1], fill_value=0)
    target_summary = pd.DataFrame({
        "Bookings": target_counts,
        "Share": target_counts / len(y_train),
    }, index=["Not canceled", "Canceled"])
    display(target_summary.round(4))

    missingness = pd.DataFrame({
        "Missing_Count": X_train.isna().sum(),
        "Missing_Percent": (100 * X_train.isna().mean()).round(2),
        "Data_Type": X_train.dtypes.astype(str),
        "Unique_Values": X_train.nunique(dropna=True),
    }).sort_values(["Missing_Percent", "Unique_Values"], ascending=[False, False])
    display(missingness)

    feature_frame = getattr(data, "df_features", data.df)
    feature_audit = _build_feature_audit(feature_frame, data.primary_cols)
    display(feature_audit)

    numeric = X_train.select_dtypes(include=np.number)
    categorical = X_train.select_dtypes(exclude=np.number)
    numeric_summary = numeric.describe().T
    numeric_summary["Unique_Values"] = numeric.nunique(dropna=True)
    categorical_summary = pd.DataFrame({
        "Unique_Values": categorical.nunique(dropna=True),
        "Most_Common_Share_Percent": [
            100 * categorical[column].value_counts(dropna=False, normalize=True).iloc[0]
            if categorical[column].notna().any() or categorical[column].isna().any() else 0
            for column in categorical.columns
        ],
    })
    display(numeric_summary.round(3))
    display(categorical_summary.round(3))

    numeric_for_corr = numeric.loc[:, numeric.nunique(dropna=True) > 1].copy()
    numeric_for_corr[TARGET] = y_train
    target_correlations = numeric_for_corr.corr(numeric_only=True)[TARGET].drop(TARGET)
    target_correlations = target_correlations.reindex(
        target_correlations.abs().sort_values(ascending=False).index
    )
    display(target_correlations.rename("Pearson_Correlation_With_IsCanceled").to_frame().round(4))

    iqr_rows = []
    for feature in numeric.columns:
        values = pd.to_numeric(numeric[feature], errors="coerce").dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        iqr_rows.append({
            "Feature": feature, "Lower_Fence": lower, "Upper_Fence": upper,
            "IQR_Outlier_Count": count,
            "IQR_Outlier_Percent": 100 * count / len(values),
        })
    iqr_report = pd.DataFrame(iqr_rows).sort_values("IQR_Outlier_Percent", ascending=False)
    display(iqr_report.round(3))

    rate_table = feature_cancellation_rates(X_train, y_train, min_group_size)
    display(rate_table)

    target_summary.to_csv(output_dir / "target_balance.csv")
    missingness.to_csv(output_dir / "missingness_audit.csv")
    feature_audit.to_csv(output_dir / "feature_audit.csv", index=False)
    numeric_summary.to_csv(output_dir / "numeric_summary.csv")
    categorical_summary.to_csv(output_dir / "categorical_summary.csv")
    target_correlations.rename("Pearson_Correlation_With_IsCanceled").to_csv(
        output_dir / "target_correlations.csv"
    )
    iqr_report.to_csv(output_dir / "iqr_outlier_audit.csv", index=False)
    rate_table.to_csv(output_dir / "feature_cancellation_rates.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(["Not canceled", "Canceled"], target_counts.values,
                color=["steelblue", "indianred"])
    axes[0].set_ylabel("Training bookings")
    axes[0].set_title("Training target counts")
    missing_plot = missingness.loc[missingness["Missing_Percent"] > 0, "Missing_Percent"].sort_values()
    if len(missing_plot):
        axes[1].barh(missing_plot.index, missing_plot.values, color="darkorange")
    else:
        axes[1].text(.5, .5, "No missing values", ha="center", va="center")
    axes[1].set_xlabel("Missing rows (%)")
    axes[1].set_title("Training feature missingness")
    fig.tight_layout()
    save_and_show(fig, "01_target_and_missingness.png", output_dir=output_dir)

    if not numeric_for_corr.empty:
        fig, ax = plt.subplots(figsize=(12, 9))
        sns.heatmap(numeric_for_corr.corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Training-only numeric correlations, including target")
        fig.tight_layout()
        save_and_show(fig, "02_training_correlation_heatmap.png", output_dir=output_dir)

    if len(numeric.columns):
        columns = list(numeric.columns)
        per_page = 9
        for start in range(0, len(columns), per_page):
            page = columns[start:start + per_page]
            fig, axes = plt.subplots(3, 3, figsize=(15, 11))
            for ax, feature in zip(axes.ravel(), page):
                sns.histplot(data=X_train, x=feature, bins=35, ax=ax, color="steelblue")
                ax.set_title(feature)
            for ax in axes.ravel()[len(page):]:
                ax.set_visible(False)
            fig.suptitle("Numeric feature distributions — training rows", y=1.01)
            fig.tight_layout()
            save_and_show(
                fig, f"03_numeric_distributions_{start // per_page + 1:02d}.png",
                output_dir=output_dir,
            )

    _plot_target_rates(rate_table, output_dir, min_group_size)
    print("Grouped means are empirical cancellation rates, not causal effects.")
    print("All target-rate summaries use training rows only; leakage fields are diagnostic only.")
    print("EDA outputs:", output_dir.resolve())
    return {
        "target_summary": target_summary,
        "missingness": missingness,
        "feature_audit": feature_audit,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "target_correlations": target_correlations,
        "iqr_report": iqr_report,
        "feature_cancellation_rates": rate_table,
    }


def main():
    return run()


if __name__ == "__main__":
    main()
