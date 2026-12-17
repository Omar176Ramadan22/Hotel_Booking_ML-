"""Fold-local feature representations for the Logistic Regression experiments."""
from calendar import month_name

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer


class BookingFeatures(TransformerMixin, BaseEstimator):
    spline_columns = ["LeadTime", "StaysInWeekNights", "TotalOfSpecialRequests"]
    frequency_columns = ["Country", "Agent", "Company"]
    month_numbers = {name.lower(): i for i, name in enumerate(month_name) if i}

    def __init__(self, methods=()):
        self.methods = methods

    def fit(self, X, y=None):
        if "spline" in self.methods:
            self.median_ = SimpleImputer(strategy="median")
            values = self.median_.fit_transform(X[self.spline_columns])
            self.spline_ = SplineTransformer(n_knots=4, degree=3, extrapolation="constant",
                                            include_bias=False).fit(values)
        if "frequency" in self.methods:
            self.frequencies_ = {
                name: self.category(X[name]).value_counts(normalize=True)
                for name in self.frequency_columns
            }
        return self

    @staticmethod
    def category(series):
        return series.astype("string").fillna("__missing__")

    def transform(self, X):
        result = X.copy()
        if "domain" in self.methods:
            canceled = X["PreviousCancellations"]
            completed = X["PreviousBookingsNotCanceled"]
            result["history_cancel_rate"] = (canceled + 1) / (canceled + completed + 2)
            result["prior_booking_count"] = canceled + completed
            result["guest_weeknights"] = X["total_guests"] * X["StaysInWeekNights"]
        if "log" in self.methods:
            for name in ("LeadTime", "PreviousBookingsNotCanceled", "PreviousCancellations"):
                result[f"log_{name}"] = np.log1p(X[name].clip(lower=0))
        if "cycle" in self.methods:
            values = self.category(X["ArrivalDateMonth"]).str.strip().str.lower()
            month = pd.to_numeric(values, errors="coerce").fillna(values.map(self.month_numbers))
            phase = 2 * np.pi * (month - 1) / 12
            result["month_sin"] = np.sin(phase).astype(float)
            result["month_cos"] = np.cos(phase).astype(float)
        if "poly2" in self.methods:
            for name in ("LeadTime", "StaysInWeekNights", "total_guests"):
                result[f"square_{name}"] = X[name] ** 2
            result["lead_time_x_weeknights"] = X["LeadTime"] * X["StaysInWeekNights"]
        if "spline" in self.methods:
            basis = self.spline_.transform(self.median_.transform(X[self.spline_columns]))
            for index, name in enumerate(self.spline_.get_feature_names_out(self.spline_columns)):
                result[name] = basis[:, index]
        if "interactions" in self.methods:
            result["lead_time_x_requests"] = X["LeadTime"] * X["TotalOfSpecialRequests"]
            for segment in ("Online TA", "Offline TA/TO", "Direct", "Groups"):
                in_segment = self.category(X["MarketSegment"]).str.strip().eq(segment)
                result[f"lead_time_x_{segment}"] = X["LeadTime"] * in_segment.astype(float)
            result["segment_x_deposit"] = (
                self.category(X["MarketSegment"]) + "|" + self.category(X["DepositType"])
            ).astype(object)
        if "frequency" in self.methods:
            for name, frequencies in self.frequencies_.items():
                result[name] = self.category(X[name]).map(frequencies).fillna(0).astype(float)
        return result
