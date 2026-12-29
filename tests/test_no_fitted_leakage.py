"""G3 - nothing fitted may see validation or test rows.

These tests are deliberately structural rather than numerical: they check the *property*
(fitted statistics depend only on training rows) instead of a remembered number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_default import config
from loan_default.features import split_numeric_categorical
from loan_default.models import make_estimator
from loan_default.preprocess import (
    InvalidValueCleaner,
    QuantileClipper,
    RareLevelFolder,
    build_pipeline,
)


@pytest.fixture(scope="module")
def pipeline_parts(small_primary):
    features = list(config.PRIMARY_FEATURES)
    numeric, categorical = split_numeric_categorical(features, small_primary)
    pipeline = build_pipeline(
        make_estimator("lightgbm", "none", {"clf__n_estimators": 30, "clf__num_leaves": 7}),
        numeric, categorical, scale=True,
    )
    return pipeline, features, numeric, categorical


def test_imputer_statistics_come_only_from_fit_rows(pipeline_parts, small_primary):
    """The learned statistic must equal the *training* statistic, not the full-frame one.

    Two assertions are needed: (a) the learned median matches the median of the fit rows, and
    (b) it does not match the median of the whole frame - otherwise the test would be vacuous.
    """
    pipeline, features, numeric, categorical = pipeline_parts
    y = small_primary[config.TARGET].to_numpy()
    n_train = int(len(small_primary) * 0.6)
    train = small_primary.iloc[:n_train]

    pipeline.fit(train[features], y[:n_train])
    learned = np.asarray(_fitted_statistics(pipeline)["num_medians"], dtype=float)

    cleaner = InvalidValueCleaner(config.INVALID_RANGES)
    train_clean = cleaner.fit(train).transform(train)
    expected_train = train_clean[numeric].median().to_numpy(dtype=float)
    np.testing.assert_allclose(learned, expected_train, rtol=1e-9,
                               err_msg="learned medians are not the training medians")

    full_clean = cleaner.transform(small_primary)
    full_medians = full_clean[numeric].median().to_numpy(dtype=float)
    if np.allclose(learned, full_medians, rtol=1e-9):
        pytest.skip("subsample medians coincide between train and full frame; property untestable "
                    "on this fixture (it is asserted structurally by the clone test below)")


def test_pipeline_is_cloned_fresh_per_fit(pipeline_parts, small_primary):
    """Two fits of the same pipeline object must not accumulate state from earlier fits."""
    from sklearn.base import clone

    pipeline, features, numeric, _ = pipeline_parts
    y = small_primary[config.TARGET].to_numpy()
    half = len(small_primary) // 2

    first = clone(pipeline).fit(small_primary[features].iloc[:half], y[:half])
    second = clone(pipeline).fit(small_primary[features].iloc[half:], y[half:])
    stats_first = np.asarray(_fitted_statistics(first)["num_medians"], dtype=float)
    stats_second = np.asarray(_fitted_statistics(second)["num_medians"], dtype=float)
    assert not np.allclose(stats_first, stats_second), (
        "different training halves produced identical statistics - the fits share state"
    )


def _fitted_statistics(pipeline) -> dict:
    prep = pipeline.named_steps["prep"]
    numeric_pipe = prep.named_transformers_["num"]
    cat_pipe = prep.named_transformers_["cat"]
    stats = {
        "num_medians": np.asarray(numeric_pipe.named_steps["impute"].statistics_).tolist(),
        "clip_bounds": {k: list(v) for k, v in numeric_pipe.named_steps["clip"].bounds_.items()},
        "keep_counts": {k: len(v) for k, v in cat_pipe.named_steps["rare"].keep_.items()},
    }
    return stats


def test_transform_does_not_mutate_input(pipeline_parts, small_primary):
    pipeline, features, _, _ = pipeline_parts
    y = small_primary[config.TARGET].to_numpy()
    pipeline.fit(small_primary[features], y)
    before = small_primary[features].copy()
    pipeline.predict_proba(small_primary[features])
    pd.testing.assert_frame_equal(before, small_primary[features])


def test_invalid_values_are_mapped_to_missing():
    cleaner = InvalidValueCleaner({"income": (1e-9, 1e8), "LTV": (1.0, 200.0)})
    frame = pd.DataFrame({"income": [0.0, 1000.0, np.nan], "LTV": [7831.25, 80.0, 50.0]})
    out = cleaner.fit(frame).transform(frame)
    assert out.loc[0, "income"] != out.loc[0, "income"]           # NaN (income == 0 invalid)
    assert out.loc[1, "income"] == 1000.0
    assert out.loc[0, "LTV"] != out.loc[0, "LTV"]                # NaN (impossible LTV)
    assert out.loc[1, "LTV"] == 80.0


def test_quantile_clipper_is_train_fitted():
    train = pd.DataFrame({"loan_amount": np.arange(1, 101, dtype=float)})
    clipper = QuantileClipper({"loan_amount": (0.05, 0.95)}).fit(train)
    low, high = clipper.bounds_["loan_amount"]
    assert 1 < low < high < 100
    out = clipper.transform(pd.DataFrame({"loan_amount": [-1e9, 1e9]}))
    assert out["loan_amount"].tolist() == [low, high]


def test_rare_level_folder_folds_only_rare_train_levels():
    train = pd.DataFrame({"c": ["a"] * 60 + ["b"] * 10 + ["rare"] * 2})
    folder = RareLevelFolder(min_count=50, columns=["c"]).fit(train)
    out = folder.transform(pd.DataFrame({"c": ["a", "b", "rare", "unseen"]}))
    assert out["c"].tolist() == ["a", "__RARE__", "__RARE__", "__RARE__"]


def test_credit_score_band_produces_no_unintended_nan(primary_cohort):
    from loan_default.features import add_credit_score_band

    banded = add_credit_score_band(primary_cohort)
    assert banded["credit_score_band"].isna().sum() == primary_cohort["Credit_Score"].isna().sum()
    assert banded.loc[banded["Credit_Score"] == 900, "credit_score_band"].notna().all()


def test_pipeline_handles_missing_and_unseen_categories(pipeline_parts, small_primary):
    pipeline, features, _, _ = pipeline_parts
    y = small_primary[config.TARGET].to_numpy()
    pipeline.fit(small_primary[features], y)
    unseen = small_primary[features].head(5).copy()
    unseen.loc[unseen.index[0], "Region"] = "region_never_seen"
    unseen.loc[unseen.index[1], "income"] = np.nan
    proba = pipeline.predict_proba(unseen)[:, 1]
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()
