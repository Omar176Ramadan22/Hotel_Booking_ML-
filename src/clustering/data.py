"""El file da byegahhez el hotel booking data 3ashan el clustering."""

import calendar

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
    StandardScaler,
)

from src.data.load import load_clean


SEED = 42

# -------------------------------------------------
# 1. Hena bn7aded asamy el features elly hanesta5demha.
# -------------------------------------------------

NUMERIC_COLUMNS = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
    "TotalOfSpecialRequests",
]

LOG_COLUMNS = [
    "LeadTime",
    "TotalNights",
]

FLAG_COLUMNS = [
    "IsRepeatedGuest",
    "HasKids",
    "HadPreviousCancellation",
]

CATEGORICAL_COLUMNS = [
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "CustomerType",
    "ReservedRoomType",
]

CORE_4 = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
]

CUSTOMER_NUMERIC = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
    "TotalOfSpecialRequests",
]

CUSTOMER_FLAGS = [
    "IsRepeatedGuest",
    "HasKids",
    "HadPreviousCancellation",
]

CUSTOMER_CATEGORICAL = [
    "CustomerType",
    "MarketSegment",
]

SEASONAL_COLUMNS = [
    "LeadTime",
    "BookingMonthSin",
    "BookingMonthCos",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
]


# -------------------------------------------------
# 2. Ben2ra el raw data w ben3mel features gedeeda.
# -------------------------------------------------

# El function de bt2ra el CSV, bet3amel m3 el cleaning, w bet3mel features gedeeda.
def load_booking_data(path="data/H2.csv"):
    """Ben2ra el data ba3d el cleaning w benzawed features han7tagha."""

    df, cleaning_log = load_clean(path)
    df = df.copy()

    # Ben7awel el columns elly mafrood teb2a arqam le numeric values.
    numeric_source_columns = [
        "LeadTime",
        "ArrivalDateYear",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "Adults",
        "Children",
        "Babies",
        "ADR",
        "TotalOfSpecialRequests",
        "IsRepeatedGuest",
        "PreviousCancellations",
    ]

    for column in numeric_source_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # 3andena 4 values missing fe Children, fa han3taberhom zero.
    df["Children"] = df["Children"].fillna(0)

    # Hena ben7seb features gedeeda men columns mawgooda.
    df["TotalNights"] = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    df["TotalGuests"] = (
        df["Adults"]
        + df["Children"]
        + df["Babies"]
    )

    df["HasKids"] = (
        (df["Children"] + df["Babies"]) > 0
    ).astype(int)

    df["HadPreviousCancellation"] = (
        df["PreviousCancellations"] > 0
    ).astype(int)

    # -------------------------------------------------
    # 3. Ben7seb BookingDate ta2reby w benegahhez month data.
    # -------------------------------------------------

    month_map = {
        calendar.month_name[i]: i
        for i in range(1, 13)
    }

    arrival_month_number = (
        df["ArrivalDateMonth"]
        .astype(str)
        .str.strip()
        .str.title()
        .map(month_map)
    )

    arrival_date = pd.to_datetime(
        pd.DataFrame({
            "year": df["ArrivalDateYear"],
            "month": arrival_month_number,
            "day": df["ArrivalDateDayOfMonth"],
        }),
        errors="coerce",
    )

    if arrival_date.isna().any():
        raise ValueError(
            "Some bookings have invalid arrival dates."
        )

    df["ArrivalDate"] = arrival_date

    df["BookingDate"] = (
        df["ArrivalDate"]
        - pd.to_timedelta(df["LeadTime"], unit="D")
    )

    df["ArrivalMonthNumber"] = df["ArrivalDate"].dt.month
    df["BookingMonthNumber"] = df["BookingDate"].dt.month

    df["BookingMonth"] = (
        df["BookingDate"].dt.month_name()
    )

    # Cyclical encoding: December laz2a fe January, fa sin/cos byewado7o el qorb da.
    df["BookingMonthSin"] = np.sin(
        2 * np.pi * (df["BookingMonthNumber"] - 1) / 12
    )

    df["BookingMonthCos"] = np.cos(
        2 * np.pi * (df["BookingMonthNumber"] - 1) / 12
    )

    df["ArrivalMonthSin"] = np.sin(
        2 * np.pi * (df["ArrivalMonthNumber"] - 1) / 12
    )

    df["ArrivalMonthCos"] = np.cos(
        2 * np.pi * (df["ArrivalMonthNumber"] - 1) / 12
    )

    # Net2aked en kol el features elly hanesta5demha mafihash missing values.
    required = (
        NUMERIC_COLUMNS
        + FLAG_COLUMNS
        + CATEGORICAL_COLUMNS
        + SEASONAL_COLUMNS
    )

    missing = df[required].isna().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        raise ValueError(
            f"Missing values in clustering features:\n{missing}"
        )

    return df, cleaning_log


# -------------------------------------------------
# 4. Hena benbny el preprocessing transformers elly hanesta5demha.
# -------------------------------------------------

# El function de betgahhez transformer lel numeric, flags w categorical columns.
def build_mixed_preprocessor(
    numeric_columns,
    log_columns,
    flag_columns,
    categorical_columns,
):
    """Benbny preprocessing lel numeric, binary w categorical columns."""

    transformers = []

    if log_columns:
        log_then_scale = Pipeline([
            (
                "log",
                FunctionTransformer(
                    np.log1p,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scale", StandardScaler()),
        ])

        transformers.append(
            ("log_numeric", log_then_scale, log_columns)
        )

    other_numeric = [
        column
        for column in numeric_columns
        if column not in log_columns
    ]

    if other_numeric:
        transformers.append(
            ("numeric", StandardScaler(), other_numeric)
        )

    if flag_columns:
        transformers.append(
            ("flags", "passthrough", flag_columns)
        )

    if categorical_columns:
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=50,
            sparse_output=False,
        )

        transformers.append(
            ("categorical", encoder, categorical_columns)
        )

    return ColumnTransformer(
        transformers,
        remainder="drop",
    )


# -------------------------------------------------
# 5. Ben2asem el data le train, validation w test b nafs el seed.
# -------------------------------------------------

# El function de bt2asem el cleaned data le train, validation w test.
def split_data(df, seed=SEED):
    """Ben2asem el data 70% train, 15% validation w 15% test."""

    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(df))

    n_test = int(np.ceil(len(df) * 0.15))
    n_validation = int(np.ceil(len(df) * 0.15))

    test_indices = indices[:n_test]

    validation_indices = indices[
        n_test:n_test + n_validation
    ]

    train_indices = indices[
        n_test + n_validation:
    ]

    train = df.iloc[train_indices].copy()
    validation = df.iloc[validation_indices].copy()
    test = df.iloc[test_indices].copy()

    return train, validation, test


# -------------------------------------------------
# 6. Benegahhez el 4 feature representations kolohom.
# -------------------------------------------------

# El function de betgahhez el 4 representations w btesta5dem nafs el split le kolohom.
def prepare_experiments(path="data/H2.csv"):
    """Benegahhez 4 representations w besta5dem nafs el data split le kolohom."""

    df, cleaning_log = load_booking_data(path)

    train, validation, test = split_data(df)

    representations = {}

    # A. mixed_48: numeric + binary + categorical ba3d OneHotEncoding.
    full_preprocessor = build_mixed_preprocessor(
        NUMERIC_COLUMNS,
        LOG_COLUMNS,
        FLAG_COLUMNS,
        CATEGORICAL_COLUMNS,
    )

    representations["mixed_48"] = {
        "features": (
            NUMERIC_COLUMNS
            + FLAG_COLUMNS
            + CATEGORICAL_COLUMNS
        ),
        "preprocessor": full_preprocessor,
        "X_train": full_preprocessor.fit_transform(train),
        "X_validation": None,
        "X_test": None,
    }

    representations["mixed_48"]["X_validation"] = (
        full_preprocessor.transform(validation)
    )

    representations["mixed_48"]["X_test"] = (
        full_preprocessor.transform(test)
    )

    # B. selected_4: 4 basic features elly hanesta5demhom lel model.
    core_transformer = QuantileTransformer(
        n_quantiles=min(1000, len(train)),
        output_distribution="normal",
        random_state=SEED,
    )

    representations["selected_4"] = {
        "features": CORE_4,
        "preprocessor": core_transformer,
        "X_train": core_transformer.fit_transform(train[CORE_4]),
        "X_validation": core_transformer.transform(
            validation[CORE_4]
        ),
        "X_test": core_transformer.transform(test[CORE_4]),
    }

    # C. customer_profile: features betwasaf no3 el customer w el booking.
    customer_preprocessor = build_mixed_preprocessor(
        CUSTOMER_NUMERIC,
        LOG_COLUMNS,
        CUSTOMER_FLAGS,
        CUSTOMER_CATEGORICAL,
    )

    customer_columns = (
        CUSTOMER_NUMERIC
        + CUSTOMER_FLAGS
        + CUSTOMER_CATEGORICAL
    )

    representations["customer_profile"] = {
        "features": customer_columns,
        "preprocessor": customer_preprocessor,
        "X_train": customer_preprocessor.fit_transform(train),
        "X_validation": customer_preprocessor.transform(validation),
        "X_test": customer_preprocessor.transform(test),
    }

    # D. seasonal_timing: features btwasaf season w wa2t el booking/wesool.
    seasonal_transformer = StandardScaler()

    representations["seasonal_timing"] = {
        "features": SEASONAL_COLUMNS,
        "preprocessor": seasonal_transformer,
        "X_train": seasonal_transformer.fit_transform(
            train[SEASONAL_COLUMNS]
        ),
        "X_validation": seasonal_transformer.transform(
            validation[SEASONAL_COLUMNS]
        ),
        "X_test": seasonal_transformer.transform(
            test[SEASONAL_COLUMNS]
        ),
    }

    return {
        "data": df,
        "cleaning_log": cleaning_log,
        "train": train,
        "validation": validation,
        "test": test,
        "representations": representations,
    }
