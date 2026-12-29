"""Shared pytest fixtures.

Design rule: the suite must pass on a clean clone *with or without* a prior training run. The
shipped artifact is used when it exists; otherwise a small artifact is fitted on a subsample so
that the round-trip and schema tests still exercise the real code path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loan_default import config  # noqa: E402
from loan_default.data import apply_repairs, build_cohorts, load_raw  # noqa: E402
from loan_default.features import split_numeric_categorical  # noqa: E402
from loan_default.models import make_estimator  # noqa: E402
from loan_default.preprocess import build_pipeline  # noqa: E402
from loan_default.protocol import make_splits  # noqa: E402


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    if not config.RAW_PATH.exists():
        pytest.skip(f"Raw data not present at {config.RAW_PATH}; run scripts/00_fetch_data.py")
    frame, _ = load_raw()
    return frame


@pytest.fixture(scope="session")
def repaired_frame(raw_frame) -> pd.DataFrame:
    repaired, _ = apply_repairs(raw_frame)
    return repaired


@pytest.fixture(scope="session")
def cohorts(repaired_frame):
    return build_cohorts(repaired_frame)


@pytest.fixture(scope="session")
def primary_cohort(cohorts) -> pd.DataFrame:
    return cohorts[config.PRIMARY_COHORT_NAME].frame


@pytest.fixture(scope="session")
def small_primary(primary_cohort) -> pd.DataFrame:
    """A stratified 6,000-row subsample of the primary cohort (keeps the suite fast)."""
    target_n = min(6000, len(primary_cohort))
    frac = target_n / len(primary_cohort)
    parts = [
        group.sample(n=max(int(len(group) * frac), 1), random_state=config.SEED)
        for _, group in primary_cohort.groupby(config.TARGET)
    ]
    return pd.concat(parts).sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)


@pytest.fixture(scope="session")
def shipped_artifact():
    path = config.ARTIFACTS / "loan_default_scorer_v1.joblib"
    if not path.exists():
        return None
    from loan_default.artifacts import ScoringArtifact

    return ScoringArtifact.load(path)


@pytest.fixture(scope="session")
def tiny_artifact(small_primary):
    """Fit a minimal but *real* artifact through the production code path."""
    from loan_default.artifacts import ScoringArtifact
    from loan_default.evaluate import fit_calibrator

    features = list(config.PRIMARY_FEATURES)
    numeric, categorical = split_numeric_categorical(features, small_primary)
    pipeline = build_pipeline(
        make_estimator("lightgbm", "none", {"clf__n_estimators": 40, "clf__num_leaves": 7}),
        numeric, categorical, scale=False,
    )
    y = small_primary[config.TARGET].to_numpy()
    pipeline.fit(small_primary[features], y)
    p = pipeline.predict_proba(small_primary[features])[:, 1]
    calibrator = fit_calibrator("platt", p, y)
    return ScoringArtifact(
        pipeline=pipeline,
        feature_schema=features,
        threshold=0.2,
        cost_ratio=5,
        calibrator=calibrator,
        metadata={"model_family": "lightgbm", "model_params": {}, "cohort": "test_fixture"},
    )


@pytest.fixture(scope="session")
def artifact(shipped_artifact, tiny_artifact):
    """Prefer the shipped artifact; fall back to the tiny fixture."""
    return shipped_artifact if shipped_artifact is not None else tiny_artifact


@pytest.fixture(scope="session")
def splits(primary_cohort):
    return make_splits(primary_cohort)


@pytest.fixture
def sample_record() -> dict:
    """A raw, production-shaped record: no engineered columns, missing values present."""
    return {
        "loan_limit": "cf",
        "approv_in_adv": "nopre",
        "loan_type": "type1",
        "loan_purpose": "p3",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "nob/c",
        "loan_amount": 300000.0,
        "term": 360.0,
        "Neg_ammortization": "not_neg",
        "interest_only": "not_int",
        "lump_sum_payment": "not_lpsm",
        "property_value": np.nan,
        "construction_type": "sb",
        "occupancy_type": "pr",
        "Secured_by": "home",
        "total_units": "1U",
        "income": 5400.0,
        "credit_type": "CIB",
        "Credit_Score": 712.0,
        "co-applicant_credit_type": "CIB",
        "submission_of_application": "to_inst",
        "LTV": 78.5,
        "Region": "north",
        "Security_Type": "direct",
        "dtir1": np.nan,
    }
