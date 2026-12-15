"""Data preparation, grouped splitting, and fold-safe preprocessing."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import N_SPLITS, RANDOM_STATE, TARGET, find_data_path
from ..utils import display

FEATURE_NOTES = {
    "Hotel": "Hotel property type; verify availability at booking creation",
    "LeadTime": "Booking-to-arrival interval; verify its source timestamp",
    "ArrivalDateYear": "Planned arrival year; assess temporal drift",
    "ArrivalDateMonth": "Planned arrival month",
    "ArrivalDateWeekNumber": "Planned arrival week",
    "ArrivalDateDayOfMonth": "Planned arrival day",
    "StaysInWeekendNights": "Weekend nights requested at booking",
    "StaysInWeekNights": "Weekday nights requested at booking",
    "Adults": "Adult guest count; verify booking-time capture",
    "Children": "Child guest count; verify booking-time capture",
    "Babies": "Baby guest count; verify booking-time capture",
    "Meal": "Meal package selected for booking",
    "Country": "Guest country; verify capture timing",
    "MarketSegment": "Booking market segment",
    "DistributionChannel": "Booking distribution channel",
    "IsRepeatedGuest": "Historical guest indicator; verify history timing",
    "PreviousCancellations": "Prior cancellations known before this booking",
    "PreviousBookingsNotCanceled": "Prior completed bookings known before this booking",
    "ReservedRoomType": "Room type reserved at booking",
    "AssignedRoomType": "May reflect a post-booking room assignment",
    "BookingChanges": "May accumulate after booking creation",
    "DepositType": "Deposit arrangement; verify booking-time value",
    "Agent": "Agent identifier; high cardinality and timing uncertain",
    "Company": "Company identifier; high missingness and timing uncertain",
    "DaysInWaitingList": "Elapsed operational duration; post-booking risk",
    "CustomerType": "Customer classification; verify booking-time value",
    "ADR": "Price timing/provenance unverified; sensitivity analysis only",
    "RequiredCarParkingSpaces": "Excluded per audit; positive values had anomalous zero cancellations",
    "TotalOfSpecialRequests": "Timing unverified; sensitivity analysis only",
    "ReservationStatus": "Final outcome status; direct leakage",
    "ReservationStatusDate": "Outcome date; direct leakage",
    "total_nights": "Weekend nights + weekday nights; deterministic duplicate",
    "total_guests": "Adults + Children + Babies; compact party-size feature",
    "has_children": "Children > 0; deterministic duplicate",
    "has_company": "Company is present; inherits Company timing risk",
    "has_agent": "Agent is present; inherits Agent timing risk",
}

POST_BOOKING = [
    "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
    "BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces",
]
UNCERTAIN_TIMING = ["Agent", "Company", "has_agent", "has_company", "ADR", "TotalOfSpecialRequests"]
REDUNDANT_DERIVED = ["total_nights", "has_children"]
PRIMARY_EXCLUSIONS = set(POST_BOOKING + UNCERTAIN_TIMING + REDUNDANT_DERIVED)


def load_data():
    path = find_data_path()
    if path.name.lower() == "h2.csv" and (Path.cwd() / "src" / "data" / "load.py").exists():
        # Reuse the repository's canonical row-level cleaning when installed
        # inside that project. Standalone users can supply an already-clean CSV.
        try:
            from src.data.load import load_clean
            frame, cleaning_log = load_clean(path)
            print("Applied canonical src.data.load cleaning:")
            display(pd.DataFrame(cleaning_log))
        except ImportError:
            frame = pd.read_csv(path)
    else:
        frame = pd.read_csv(path)
    if TARGET not in frame.columns:
        raise KeyError(f"Missing target column: {TARGET}")
    frame = frame.loc[frame[TARGET].notna()].copy()
    labels = set(pd.to_numeric(frame[TARGET], errors="coerce").dropna().unique())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary target labels 0 and 1; got {labels}")
    frame[TARGET] = pd.to_numeric(frame[TARGET]).astype("int8")
    print("Data:", path.resolve())
    print("Shape:", frame.shape)
    print("Exact duplicate rows:", int(frame.duplicated().sum()))
    return frame, path


def engineer_features(frame):
    out = frame.copy()
    if {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(out.columns):
        weekend = pd.to_numeric(out["StaysInWeekendNights"], errors="coerce").fillna(0)
        weekday = pd.to_numeric(out["StaysInWeekNights"], errors="coerce").fillna(0)
        out["total_nights"] = weekend + weekday
    if {"Adults", "Children", "Babies"}.issubset(out.columns):
        guests = out[["Adults", "Children", "Babies"]].apply(pd.to_numeric, errors="coerce")
        out["total_guests"] = guests.fillna(0).sum(axis=1)
    if "Children" in out.columns:
        children = pd.to_numeric(out["Children"], errors="coerce").fillna(0)
        out["has_children"] = children.gt(0).astype("int8")
    if "Agent" in out.columns:
        out["has_agent"] = out["Agent"].notna().astype("int8")
    if "Company" in out.columns:
        out["has_company"] = out["Company"].notna().astype("int8")
    return out


def feature_audit(frame, primary_cols=None):
    primary_cols = set(primary_cols or [])
    rows = []
    for feature in frame.columns:
        if feature == TARGET:
            decision = "Target only"
        elif feature in POST_BOOKING:
            decision = "Exclude: post-booking or high-risk leakage"
        elif feature in UNCERTAIN_TIMING:
            decision = "Exclude from primary; assess via sensitivity"
        elif feature in REDUNDANT_DERIVED:
            decision = "Exclude: deterministic duplicate"
        elif primary_cols and feature not in primary_cols:
            decision = "Review: not in primary model"
        else:
            decision = "Keep provisionally; verify capture time"
        rows.append({
            "Feature": feature,
            "Decision": decision,
            "Definition_or_Rationale": FEATURE_NOTES.get(feature, "Document source and timing"),
            "In_Primary_Model": feature in primary_cols,
        })
    return pd.DataFrame(rows)


def _group_signatures(frame):
    normalized = frame.copy()
    for column in normalized.select_dtypes(include=["object", "string", "category"]).columns:
        normalized[column] = normalized[column].astype("string").fillna("<MISSING>")
    return pd.util.hash_pandas_object(normalized, index=False).astype("uint64").to_numpy()


def _best_group_fold(X, y, groups, n_splits, target_fraction, seed):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_rate = float(np.mean(y))
    candidates = list(splitter.split(X, y, groups))

    def score(split):
        _, held = split
        size_error = abs(len(held) / len(y) - target_fraction)
        rate_error = abs(float(np.mean(y[held])) - global_rate)
        return size_error + rate_error

    return min(candidates, key=score)


def build_preprocessor(reference):
    numeric_columns = reference.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = reference.select_dtypes(exclude=np.number).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=25,
            sparse_output=False,
        )),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ], remainder="drop", sparse_threshold=0)


def build_pipeline(model, reference, scale_encoded=False, extra_steps=None):
    steps = [
        ("preprocessor", build_preprocessor(reference)),
        ("variance", VarianceThreshold(threshold=0.0)),
    ]
    if extra_steps:
        steps.extend(extra_steps)
    if scale_encoded:
        steps.append(("encoded_scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


@lru_cache(maxsize=1)
def get_data():
    frame, path = load_data()
    engineered = engineer_features(frame)
    target = engineered[TARGET]
    predictors = engineered.drop(columns=[TARGET])
    # Require an explicit feature-dictionary entry before a field can enter the
    # primary model; undocumented future columns remain visible in the audit.
    primary_cols = [
        column for column in predictors.columns
        if column not in PRIMARY_EXCLUSIONS and column in FEATURE_NOTES
    ]
    X_primary = predictors[primary_cols].copy()
    groups = _group_signatures(X_primary)

    train_val_idx, test_idx = _best_group_fold(
        X_primary, target.to_numpy(), groups, n_splits=5,
        target_fraction=0.20, seed=42,
    )
    X_train_val, X_test = X_primary.iloc[train_val_idx], X_primary.iloc[test_idx]
    X_all_train_val, X_all_test = predictors.iloc[train_val_idx], predictors.iloc[test_idx]
    y_train_val, y_test = target.iloc[train_val_idx], target.iloc[test_idx]
    groups_train_val, groups_test = groups[train_val_idx], groups[test_idx]

    train_idx_local, val_idx_local = _best_group_fold(
        X_train_val, y_train_val.to_numpy(), groups_train_val,
        n_splits=8, target_fraction=0.125, seed=43,
    )
    X_train = X_train_val.iloc[train_idx_local]
    X_val = X_train_val.iloc[val_idx_local]
    X_all_train = X_all_train_val.iloc[train_idx_local]
    X_all_val = X_all_train_val.iloc[val_idx_local]
    y_train = y_train_val.iloc[train_idx_local]
    y_val = y_train_val.iloc[val_idx_local]
    groups_train = groups_train_val[train_idx_local]
    groups_val = groups_train_val[val_idx_local]

    cv_splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    cv_splits = list(cv_splitter.split(X_train, y_train, groups_train))
    split_summary = pd.DataFrame({
        "Rows": [len(y_train), len(y_val), len(y_test)],
        "Share": [len(y_train) / len(target), len(y_val) / len(target), len(y_test) / len(target)],
        "Cancellation_Rate": [y_train.mean(), y_val.mean(), y_test.mean()],
        "Unique_Groups": [len(np.unique(groups_train)), len(np.unique(groups_val)), len(np.unique(groups_test))],
    }, index=["Train", "Validation", "Test"])
    display(split_summary.round(4))

    assert not set(groups_train) & set(groups_val)
    assert not set(groups_train) & set(groups_test)
    assert not set(groups_val) & set(groups_test)
    for fold_train, fold_valid in cv_splits:
        assert not set(groups_train[fold_train]) & set(groups_train[fold_valid])

    return SimpleNamespace(
        df=frame,
        df_features=engineered,
        data_path=path,
        primary_cols=primary_cols,
        X_all=predictors,
        X_train_all=X_all_train,
        X_val_all=X_all_val,
        X_test_all=X_all_test,
        y_all=target,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        X_train_primary=X_train,
        X_val_primary=X_val,
        X_test_primary=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        groups_train=groups_train,
        groups_val=groups_val,
        groups_test=groups_test,
        cv_splits=cv_splits,
        all_groups=groups,
        split_summary=split_summary,
    )
