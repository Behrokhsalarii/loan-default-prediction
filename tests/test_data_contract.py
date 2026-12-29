"""E1 - the data contract is a test, not a paragraph."""

from __future__ import annotations

import pandas as pd

from loan_default import config
from loan_default.data import apply_repairs, build_cohorts, cohort_flow, is_duplicate_of_ltv
from loan_default.utils import sha256_file


def test_raw_file_hash_is_pinned(raw_frame):
    digest = sha256_file(config.RAW_PATH)
    assert digest == config.EXPECTED_RAW_SHA256, (
        "The raw file does not match the pinned hash: every reported number is conditioned on "
        "this exact file."
    )


def test_shape_and_grain(raw_frame):
    assert raw_frame.shape == config.EXPECTED_RAW_SHAPE
    assert raw_frame[config.ID_COLUMN].is_unique
    assert int(raw_frame.duplicated().sum()) == 0


def test_target_is_binary_and_complete(raw_frame):
    assert set(raw_frame[config.TARGET].unique()) == {0, 1}
    assert raw_frame[config.TARGET].isna().sum() == 0
    assert int(raw_frame[config.TARGET].sum()) == 36_639


def test_required_columns_present(raw_frame):
    missing = [c for c in config.ADMISSIBILITY if c not in raw_frame.columns]
    assert missing == []


def test_single_vintage(raw_frame):
    assert sorted(raw_frame["year"].unique()) == [2019]


def test_cohort_counts_match_the_report(primary_cohort, cohorts):
    assert len(primary_cohort) == 133_372
    assert int(primary_cohort[config.TARGET].sum()) == 21_342
    assert cohorts["equi_only"].n == 15_298
    assert cohorts["equi_only"].n_positives == 15_297
    assert abs(cohorts["all_rows"].prevalence - 0.2464) < 1e-3


def test_cohort_flow_is_monotone(raw_frame, cohorts):
    flow = cohort_flow(len(raw_frame), cohorts)
    rows = [row["rows"] for row in flow]
    assert rows == sorted(rows, reverse=True)
    assert flow[-1]["rows"] == 133_372


def test_repairs_are_logged_and_deterministic(raw_frame):
    repaired_a, log_a = apply_repairs(raw_frame)
    repaired_b, log_b = apply_repairs(raw_frame)
    pd.testing.assert_frame_equal(repaired_a, repaired_b)
    assert log_a.as_list() == log_b.as_list()
    assert log_a.total_rows_touched() > 0


def test_income_zero_is_treated_as_invalid(repaired_frame):
    """A zero-income mortgage applicant is a data error, not a risk signal."""
    assert (repaired_frame["income"] == 0).sum() == 0


def test_ltv_is_an_exact_function_of_amount_and_property_value(raw_frame):
    check = is_duplicate_of_ltv(raw_frame)
    assert check["verified_duplicate"]
    assert check["correlation"] > 0.999999


def test_region_and_security_type_are_canonicalised(repaired_frame):
    assert set(repaired_frame["Region"].dropna().unique()) <= {
        "north", "south", "central", "north_east"
    }
    assert "Indriect" not in set(repaired_frame["Security_Type"].dropna().unique())
