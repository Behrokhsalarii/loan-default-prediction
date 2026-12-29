"""G3/G4/G6 - split determinism, protocol fairness and the threshold policy."""

from __future__ import annotations

import numpy as np
import pytest

from loan_default import config
from loan_default.evaluate import unit_cost_per_1000
from loan_default.models import (
    COMPARISON_MODELS,
    MODEL_SPECS,
    make_estimator,
    make_resampler,
    positive_weight_note,
)
from loan_default.protocol import make_splits


def test_splits_are_deterministic(primary_cohort):
    a = make_splits(primary_cohort)
    b = make_splits(primary_cohort)
    np.testing.assert_array_equal(a.train, b.train)
    np.testing.assert_array_equal(a.validation, b.validation)
    np.testing.assert_array_equal(a.test, b.test)


def test_splits_are_disjoint_and_cover_the_cohort(primary_cohort):
    s = make_splits(primary_cohort)
    all_idx = np.concatenate([s.train, s.validation, s.test])
    assert len(np.unique(all_idx)) == len(primary_cohort)
    assert set(s.train).isdisjoint(s.validation)
    assert set(s.train).isdisjoint(s.test)
    assert set(s.validation).isdisjoint(s.test)


def test_splits_are_stratified(primary_cohort):
    s = make_splits(primary_cohort)
    y = primary_cohort[config.TARGET].to_numpy()
    prevalence = [y[idx].mean() for idx in (s.train, s.validation, s.test)]
    assert max(prevalence) - min(prevalence) < 0.002


def test_split_fractions_are_as_configured(primary_cohort):
    s = make_splits(primary_cohort)
    n = len(primary_cohort)
    assert s.train.__len__() / n == pytest.approx(0.60, abs=0.002)
    assert s.validation.__len__() / n == pytest.approx(0.20, abs=0.002)
    assert s.test.__len__() / n == pytest.approx(0.20, abs=0.002)


def test_split_is_labelled_provisional(primary_cohort):
    s = make_splits(primary_cohort)
    assert "PROVISIONAL" in s.provisional_status.upper()


def test_every_comparison_model_has_a_documented_spec():
    for family in COMPARISON_MODELS:
        assert family in MODEL_SPECS
        assert MODEL_SPECS[family].note, f"{family} has no documented rationale"


def test_imbalance_policies_are_distinct_and_documented():
    lr_none = make_estimator("logistic_regression", "none")
    lr_balanced = make_estimator("logistic_regression", "class_weight")
    assert getattr(lr_none, "class_weight", None) is None
    assert lr_balanced.class_weight == "balanced"
    assert make_resampler("none") is None
    assert make_resampler("smote") is not None
    for policy in config.IMBALANCE_POLICIES:
        assert positive_weight_note(policy, "lightgbm")


def test_threshold_policy_is_not_the_default_half():
    assert config.THRESHOLD_POLICY["selected_on"] == (
        "validation probabilities of the selected calibrated model"
    )
    assert config.PRIMARY_COST_RATIO in config.COST_RATIOS
    assert len(config.COST_RATIOS) >= 5


def test_cost_ratios_are_monotone_in_recall():
    """A cheaper false alarm should never buy a lower recall at the optimum."""
    y = np.array([1] * 40 + [0] * 160)
    p = np.concatenate([np.linspace(0.2, 0.9, 40), np.linspace(0.05, 0.6, 160)])
    recalls = []
    for ratio in config.COST_RATIOS:
        from loan_default.evaluate import select_threshold

        recalls.append(select_threshold(y, p, ratio=ratio)["recall"])
    assert recalls == sorted(recalls), f"recall not monotone in the cost ratio: {recalls}"


def test_exposure_assumptions_are_explicit():
    assumptions = config.EXPOSURE_COST_ASSUMPTIONS
    for key in ("EAD", "LGD", "review_cost", "margin_forgone_on_false_alarm"):
        assert key in assumptions
    assert 0 < assumptions["LGD"] < 1


def test_frozen_threshold_is_used_consistently(artifact, small_primary):
    frame = small_primary[artifact.feature_schema].head(100)
    cost = unit_cost_per_1000(
        (artifact.predict_proba(frame) > artifact.threshold).astype(int),
        artifact.predict_proba(frame), artifact.threshold, artifact.cost_ratio,
    )
    assert cost["threshold"] == artifact.threshold
