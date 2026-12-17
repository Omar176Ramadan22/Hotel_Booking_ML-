
import numpy as np
import pandas as pd
import pytest

from src.classification.preprocessing.preprocessing import (
    engineer_features,
    feature_audit,
    build_preprocessor,
    build_pipeline,
    PRIMARY_EXCLUSIONS,
    POST_BOOKING,
    UNCERTAIN_TIMING,
    REDUNDANT_DERIVED,
    _group_signatures,
)


@pytest.fixture
def sample_data():
    n = 30

    return pd.DataFrame({
        "LeadTime": list(range(1, 31)),
        "Adults": [2] * n,
        "Children": [0, 1, 2] * 10,
        "Babies": [0] * n,
        "StaysInWeekendNights": [1] * n,
        "StaysInWeekNights": list(range(1, 31)),
        "Agent": [1, None] * 15,
        "Company": [None, 10] * 15,
        "ADR": [100 + i for i in range(n)],
        "Meal": ["BB"] * 28 + ["HB", "SC"],
        "Country": ["EGY"] * 30,
        "IsCanceled": [0, 1] * 15,
    })


# 1. Feature Engineering
def test_engineer_features(sample_data):
    result = engineer_features(sample_data)

    assert "total_nights" in result.columns
    assert "total_guests" in result.columns
    assert "has_children" in result.columns
    assert "has_agent" in result.columns
    assert "has_company" in result.columns

    assert result["total_nights"].iloc[0] == 2
    assert result["total_guests"].iloc[0] == 2
    assert result["has_children"].iloc[1] == 1

    assert result["has_agent"].tolist() == (
        [1, 0] * 15
    )


# 2. Original Data Must Not Change
def test_engineer_features_preserves_original(sample_data):
    original = sample_data.copy()

    engineer_features(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


# 3. Feature Exclusions
def test_feature_exclusions():
    assert "ReservationStatus" in POST_BOOKING
    assert "ReservationStatusDate" in POST_BOOKING

    assert "ADR" in UNCERTAIN_TIMING
    assert "Agent" in UNCERTAIN_TIMING

    assert "total_nights" in REDUNDANT_DERIVED
    assert "has_children" in REDUNDANT_DERIVED

    assert PRIMARY_EXCLUSIONS == (
        set(POST_BOOKING)
        | set(UNCERTAIN_TIMING)
        | set(REDUNDANT_DERIVED)
    )


# 4. Feature Audit
def test_feature_audit(sample_data):
    result = feature_audit(sample_data)

    assert "Feature" in result.columns
    assert "Decision" in result.columns
    assert len(result) == len(sample_data.columns)

    target_row = result[result["Feature"] == "IsCanceled"]

    assert target_row.iloc[0]["Decision"] == "Target only"


# 5. Preprocessor Fit and Transform
def test_preprocessor(sample_data):
    features = engineer_features(sample_data).drop(
        columns=["IsCanceled"]
    )

    preprocessor = build_preprocessor(features)

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > 0

    assert np.isfinite(transformed).all()


# 6. Missing Values Handling
def test_missing_values(sample_data):
    features = engineer_features(sample_data).drop(
        columns=["IsCanceled"]
    )

    preprocessor = build_preprocessor(features)

    transformed = preprocessor.fit_transform(features)

    assert not np.isnan(transformed).any()


# 7. Unknown Categories
def test_unknown_categories(sample_data):
    features = engineer_features(sample_data).drop(
        columns=["IsCanceled"]
    )

    preprocessor = build_preprocessor(features)

    preprocessor.fit(features)

    new_data = features.iloc[[0]].copy()
    new_data["Meal"] = "NEW_CATEGORY"

    transformed = preprocessor.transform(new_data)

    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()


# 8. Complete Pipeline
def test_complete_pipeline(sample_data):
    features = engineer_features(sample_data).drop(
        columns=["IsCanceled"]
    )

    pipeline = build_pipeline(
        model="passthrough",
        reference=features,
    )

    transformed = pipeline.fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()


# 9. Group Signatures
def test_group_signatures(sample_data):
    features = engineer_features(sample_data).drop(
        columns=["IsCanceled"]
    )

    groups = _group_signatures(features)

    assert len(groups) == len(features)
    assert len(np.unique(groups)) == len(features)


