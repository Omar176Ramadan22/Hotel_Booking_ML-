"""Input layer stored inside every saved artifact, so callers pass raw booking fields."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .input_validation import validate_frame

GUESTS = ["Adults", "Children", "Babies"]
ID_COLUMNS = ("Agent", "Company")


class SelectColumns(TransformerMixin, BaseEstimator):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        return X[list(self.columns)]


class BookingInput(TransformerMixin, BaseEstimator):
    """Raw booking DataFrame -> exactly the frame the fitted model was trained on.

    Derives total_guests, orders columns, coerces numeric types, and writes
    Agent/Company IDs in the same string form that was seen during training.
    """

    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        X = X[list(self.features)]
        self.feature_names_in_ = np.asarray(self.features, dtype=object)
        self.n_features_in_ = len(self.features)
        self.numeric_ = X.select_dtypes(include=np.number).columns.tolist()
        self.float_ids_ = {}
        for name in ID_COLUMNS:
            if name in X:
                seen = X[name][X[name] != "Missing"].astype(str)
                self.float_ids_[name] = bool(seen.str.endswith(".0").all())
        return self

    def transform(self, X):
        frame = validate_frame(X)
        if ("total_guests" in self.features and "total_guests" not in frame
                and set(GUESTS).issubset(frame.columns)):
            frame["total_guests"] = frame[GUESTS].apply(pd.to_numeric).fillna(0).sum(axis=1)
        missing = [c for c in self.features if c not in frame]
        if missing:
            raise ValueError(f"Missing required booking columns: {', '.join(missing)}")
        frame = frame[list(self.features)].copy()
        for name in frame:
            if name in self.float_ids_:
                frame[name] = frame[name].map(lambda v, f=self.float_ids_[name]: self._id(v, f)).astype(object)
            elif name in self.numeric_:
                frame[name] = pd.to_numeric(frame[name])
            else:
                frame[name] = frame[name].map(self._text).astype(object)
        return frame

    @staticmethod
    def _text(value):
        if value is None or pd.isna(value):
            return np.nan
        text = str(value).strip()
        return text if text else np.nan

    @staticmethod
    def _id(value, as_float):
        if value is None or pd.isna(value) or str(value).strip() in ("", "Missing", "NULL"):
            return "Missing"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value).strip()
        if not np.isfinite(number) or number != int(number):
            return str(value).strip()
        return str(number) if as_float else str(int(number))
