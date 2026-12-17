"""Reusable validation primitives for tabular inference."""
import math
from numbers import Real

import numpy as np
import pandas as pd


def validate_frame(rows, required=()):
    """Return a defensive copy after validating the table and required fields."""
    if not isinstance(rows, pd.DataFrame) or rows.empty:
        raise ValueError("Booking input must be a non-empty pandas DataFrame.")
    if not rows.columns.is_unique:
        raise ValueError("Booking input must have unique column names.")
    validate_required(rows, required)
    return rows.copy()


def validate_required(rows, required):
    missing = set(required) - set(rows.columns)
    if missing:
        raise ValueError(f"Missing required booking columns: {', '.join(sorted(missing))}.")


def reject(rows, mask, message):
    """Raise a row-aware validation error for a failed predicate."""
    positions = np.flatnonzero(mask)
    if positions.size:
        labels = rows.index[positions[:5]].tolist()
        raise ValueError(f"{message} Affected row labels: {labels}.")


def is_finite_number(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
