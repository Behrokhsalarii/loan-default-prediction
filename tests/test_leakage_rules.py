"""G2 - the leakage decision is enforced by code, not by good intentions."""

from __future__ import annotations

import pytest

from loan_default import config
from loan_default.data import single_field_missingness_rules
from loan_default.features import LeakageError, admissibility_matrix, assert_feature_safety


def test_primary_features_exclude_quarantined_fields():
    assert set(config.PRIMARY_FEATURES).isdisjoint(config.QUARANTINED_FEATURES)
    assert set(config.PRIMARY_FEATURES).isdisjoint(config.AUDIT_ONLY_FEATURES)
    assert config.TARGET not in config.PRIMARY_FEATURES
    assert config.ID_COLUMN not in config.PRIMARY_FEATURES


@pytest.mark.parametrize("column", list(config.QUARANTINED_FEATURES))
def test_quarantined_field_raises(column):
    with pytest.raises(LeakageError, match="quarantined"):
        assert_feature_safety([*config.PRIMARY_FEATURES, column])


@pytest.mark.parametrize("column", ["Gender", "age"])
def test_protected_attribute_raises(column):
    with pytest.raises(LeakageError, match="protected attribute"):
        assert_feature_safety([*config.PRIMARY_FEATURES, column])


def test_target_and_identifier_raise():
    with pytest.raises(LeakageError):
        assert_feature_safety([config.TARGET])
    with pytest.raises(LeakageError):
        assert_feature_safety([config.ID_COLUMN])


def test_quarantine_can_only_be_bypassed_explicitly():
    """The ablation ladder needs the contaminated rung to be fittable - nothing else may be."""
    features = [*config.PRIMARY_FEATURES, "Interest_rate_spread"]
    assert_feature_safety(features, allow_quarantine=True)          # allowed for the ladder
    with pytest.raises(LeakageError):
        assert_feature_safety(features, allow_quarantine=False)     # production path


def test_admissibility_matrix_is_complete(raw_frame):
    matrix = admissibility_matrix()
    assert set(matrix["column"]) == set(raw_frame.columns)
    assert set(matrix["decision"]) <= {"use", "exclude", "quarantine", "audit_only", "target"}
    # every quarantined/excluded/audit-only decision must carry a rationale
    assert (matrix["rationale"].str.len() > 20).all()


def test_interest_rate_spread_is_a_perfect_label_proxy(raw_frame):
    """The finding that motivates the quarantine, asserted as a regression test."""
    rules = {r["column"]: r for r in single_field_missingness_rules(raw_frame)}
    spread = rules["Interest_rate_spread"]
    assert spread["missing_pct_defaults"] == pytest.approx(100.0, abs=1e-6)
    assert spread["missing_pct_non_defaults"] == pytest.approx(0.0, abs=1e-6)
    assert spread["rule_accuracy"] == pytest.approx(1.0, abs=1e-9)
    assert spread["leakage_flag"]


def test_primary_cohort_has_no_admissible_leakage_channel(primary_cohort):
    """Inside the primary cohort, no *admissible* field may carry a missingness label proxy."""
    rules = single_field_missingness_rules(primary_cohort)
    admissible = set(config.PRIMARY_FEATURES)
    offenders = [r for r in rules if r["column"] in admissible and r["leakage_flag"]]
    assert offenders == [], f"admissible fields with a leaky missingness rule: {offenders}"
