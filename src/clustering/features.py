# features.py
# Which columns we use for clustering.
# Clustering has no target, so we don't split into train/test.

from src.data.load import load_clean

# Columns we do NOT use, and why.
# (It is a dictionary, so the leakage audit in the report can print it as a table.)
EXCLUDED_COLUMNS = {
    "IsCanceled": "the label itself",
    "ReservationStatus": "same information as IsCanceled",
    "ReservationStatusDate": "the date of the final outcome",
    "AssignedRoomType": "decided at check-in, a canceled booking never gets a room",
    "BookingChanges": "grows over the life of the booking",
    "DaysInWaitingList": "98.7% zeros and a few extreme values",
    "DepositType": "known at booking, but Non Refund bookings are canceled about 97% of the time",
    "RequiredCarParkingSpaces": "no booking with parking was canceled, so it hints at the outcome",
    "Agent": "an ID number, not a real value",
    "Company": "an ID number, 95% empty",
    "Country": "166 values, most of them very rare",
    "ArrivalDateYear": "only splits bookings by when they happened",
    "ArrivalDateWeekNumber": "ArrivalDateMonth already says it",
    "ArrivalDateDayOfMonth": "ArrivalDateMonth already says it",
    "PreviousCancellations": "97% zeros, replaced by the yes/no flag HadPreviousCancellation",
    "PreviousBookingsNotCanceled": "97% zeros, IsRepeatedGuest already covers it",
    "StaysInWeekendNights": "added into TotalNights",
    "StaysInWeekNights": "added into TotalNights",
    "Adults": "added into TotalGuests",
    "Children": "added into TotalGuests and HasKids",
    "Babies": "added into TotalGuests and HasKids",
}

# Number columns (will be scaled)
NUMERIC_COLUMNS = [
    "LeadTime",                # days between booking and arrival
    "TotalNights",             # weekend + week nights
    "TotalGuests",             # adults + children + babies
    "ADR",                     # price per night
    "TotalOfSpecialRequests",
]

# The number columns with a long tail on the right. They get a log before scaling.
# ADR is NOT here: it is already balanced, and the log turns the 722 free
# bookings (ADR = 0) into far-away outliers.
LOG_COLUMNS = [
    "LeadTime",
    "TotalNights",
]

# 0/1 columns (we leave them as 0/1, no scaling)
FLAG_COLUMNS = [
    "IsRepeatedGuest",
    "HasKids",                 # 1 if children or babies > 0
    "HadPreviousCancellation", # 1 if PreviousCancellations > 0
]

# Text columns (will be one-hot encoded)
CATEGORICAL_COLUMNS = [
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "CustomerType",
    "ReservedRoomType",
]


def check_columns():
    # safety check: a column we excluded must never sneak into the chosen lists
    chosen = NUMERIC_COLUMNS + FLAG_COLUMNS + CATEGORICAL_COLUMNS
    for column in chosen:
        if column in EXCLUDED_COLUMNS:
            raise ValueError(column + " is in the excluded list, so it cannot be used for clustering")

    # every log column must also be a number column
    for column in LOG_COLUMNS:
        if column not in NUMERIC_COLUMNS:
            raise ValueError(column + " is in LOG_COLUMNS but not in NUMERIC_COLUMNS")


def load_cluster_data(path="data/H2.csv"):
    check_columns()

    # load and clean the data the same way as the rest of the team
    df, log = load_clean(path)
    df = df.copy()

    # 4 rows have no value for Children, treat them as 0
    df["Children"] = df["Children"].fillna(0)

    # make the new columns
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["HasKids"] = ((df["Children"] + df["Babies"]) > 0).astype(int)
    df["HadPreviousCancellation"] = (df["PreviousCancellations"] > 0).astype(int)

    # keep only the columns we chose
    columns = NUMERIC_COLUMNS + FLAG_COLUMNS + CATEGORICAL_COLUMNS
    data = df[columns]

    # the algorithms cannot handle missing values
    if data.isna().sum().sum() > 0:
        raise ValueError("there are still missing values in the clustering data")

    return data
