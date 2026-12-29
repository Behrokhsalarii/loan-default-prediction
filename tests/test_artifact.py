"""G9 - the single artifact contract: schema, round-trip, and the failure modes it forbids."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from loan_default import config
from loan_default.artifacts import ScoringArtifact, score_records


def test_feature_schema_matches_the_frozen_policy(artifact):
    assert artifact.feature_schema == list(config.PRIMARY_FEATURES)


def test_artifact_contains_no_separate_scaler_or_encoder_files():
    """A separately saved scaler is a defect, not a component: misuse must be impossible."""
    suspicious = [p.name for p in config.ARTIFACTS.glob("*.pkl")]
    assert suspicious == [], f"unexpected loose pickles in artifacts/: {suspicious}"
    scalers = [p.name for p in config.ARTIFACTS.glob("*scaler*")]
    assert scalers == []


def test_raw_row_round_trip(artifact, sample_record):
    """Scoring a raw record reproduces the pipeline's own probability exactly."""
    frame = pd.DataFrame([sample_record])[artifact.feature_schema]
    direct = artifact.predict_proba(frame)[0]
    via_api = score_records([sample_record], artifact=artifact)[0]["probability_of_default"]
    assert via_api == pytest.approx(direct, abs=1e-6)
    assert 0.0 <= direct <= 1.0


def test_round_trip_reproduces_a_batch(artifact, small_primary):
    frame = small_primary[artifact.feature_schema].head(200)
    first = artifact.predict_proba(frame)
    second = artifact.predict_proba(frame)
    np.testing.assert_allclose(first, second, rtol=0, atol=0)


def test_missing_values_are_handled_by_the_policy(artifact, sample_record):
    record = dict(sample_record)
    record["income"] = np.nan
    record["LTV"] = np.nan
    record["dtir1"] = np.nan
    out = score_records([record], artifact=artifact)[0]
    assert np.isfinite(out["probability_of_default"])
    assert 0 <= out["probability_of_default"] <= 1


def test_unseen_category_is_handled(artifact, sample_record):
    record = dict(sample_record)
    record["Region"] = "atlantis"
    record["loan_purpose"] = "p99"
    out = score_records([record], artifact=artifact)[0]
    assert np.isfinite(out["probability_of_default"])


def test_impossible_values_are_cleaned(artifact, sample_record):
    """income == 0 and a 7,831% LTV must not produce a nonsense score."""
    record = dict(sample_record)
    record["income"] = 0.0
    record["LTV"] = 7831.25
    out = score_records([record], artifact=artifact)[0]
    assert np.isfinite(out["probability_of_default"])
    assert 0 <= out["probability_of_default"] <= 1


def test_missing_column_is_a_hard_error(artifact, sample_record):
    record = dict(sample_record)
    record.pop("Credit_Score")
    with pytest.raises(ValueError, match="missing required feature columns"):
        score_records([record], artifact=artifact)


def test_decisions_use_the_frozen_threshold(artifact, small_primary):
    frame = small_primary[artifact.feature_schema].head(300)
    out = artifact.decide(frame)
    assert set(out["decision"]) <= {"approve", "refer_for_review"}
    assert (out["threshold_used"] == artifact.threshold).all()
    recomputed = np.where(out["probability_of_default"] >= artifact.threshold,
                          "refer_for_review", "approve")
    assert (out["decision"].to_numpy() == recomputed).all()


def test_artifact_round_trips_through_disk(tiny_artifact, tmp_path, sample_record):
    path = tmp_path / "artifact.joblib"
    tiny_artifact.save(path)
    loaded = ScoringArtifact.load(path)
    frame = pd.DataFrame([sample_record])[loaded.feature_schema]
    np.testing.assert_allclose(loaded.predict_proba(frame),
                               tiny_artifact.predict_proba(frame), atol=1e-12)


def test_shipped_artifact_is_loadable_with_its_metadata():
    path = config.ARTIFACTS / "loan_default_scorer_v1.joblib"
    if not path.exists():
        pytest.skip("Full artifact not built yet (run make train).")
    artifact = joblib.load(path)
    assert isinstance(artifact, ScoringArtifact)
    assert artifact.threshold > 0
    assert artifact.metadata["model_family"] in {"logistic_regression", "random_forest",
                                                 "xgboost", "lightgbm"}
    assert artifact.feature_schema == list(config.PRIMARY_FEATURES)
