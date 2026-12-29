"""One deployable artifact, one machine-readable model card.

The original repository shipped three disconnected pickles (model, scaler, encoders). Applying
the scaler to the tree model - which had never seen scaled features - collapsed predictions to
all-zero. That class of failure is designed out here:

* a single ``ScoringArtifact`` holds the fitted pipeline (cleaning + preprocessing + model),
  the calibrator, the frozen threshold and the metadata;
* there is no separately saved scaler, so "misuse" is not expressible;
* raw records can be scored directly: missing values, unseen categories and invalid ranges are
  handled by the pipeline exactly as during training;
* the model card is written next to the artifact with hashes, versions, threshold, metrics,
  fairness summary and known limitations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from . import __version__, config
from .evaluate import IdentityCalibrator
from .utils import get_logger, sha256_dataframe, sha256_file

logger = get_logger(__name__)

ARTIFACT_FILENAME = "loan_default_scorer_v1.joblib"
MODEL_CARD_FILENAME = "model_card.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------
# Artifact
# --------------------------------------------------------------------------------------
@dataclass
class ScoringArtifact:
    """A single, self-contained scorer: pipeline + calibrator + frozen policy."""

    pipeline: Any
    feature_schema: list[str]
    threshold: float
    cost_ratio: int
    metadata: dict[str, Any] = field(default_factory=dict)
    calibrator: Any = field(default_factory=IdentityCalibrator)

    # -- schema handling ---------------------------------------------------------------
    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("score_records expects a pandas DataFrame (or a dict / list of dicts).")
        missing = [c for c in self.feature_schema if c not in frame.columns]
        if missing:
            raise ValueError(
                "Input is missing required feature columns: "
                f"{missing}. Expected schema: {self.feature_schema}"
            )
        extra = [c for c in frame.columns if c not in self.feature_schema]
        if extra:
            logger.warning("Ignoring %d column(s) not in the model schema: %s", len(extra), extra)
        return frame[self.feature_schema].copy()

    # -- scoring -----------------------------------------------------------------------
    def predict_proba_raw(self, frame: pd.DataFrame) -> np.ndarray:
        """Uncalibrated probability of default for raw records."""
        prepared = self._prepare(frame)
        return self.pipeline.predict_proba(prepared)[:, 1]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default in [0, 1]."""
        raw = self.predict_proba_raw(frame)
        return np.clip(self.calibrator.transform(raw), 0.0, 1.0)

    def decide(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Calibrated probability plus the frozen approve/refer decision."""
        proba = self.predict_proba(frame)
        return pd.DataFrame({
            "probability_of_default": proba,
            "decision": np.where(proba >= self.threshold, "refer_for_review", "approve"),
            "threshold_used": self.threshold,
        })

    # -- persistence -------------------------------------------------------------------
    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or config.ARTIFACTS / ARTIFACT_FILENAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        logger.info("Saved scoring artifact to %s (%.1f MB)", path, path.stat().st_size / 1e6)
        return path

    @staticmethod
    def load(path: str | Path | None = None) -> "ScoringArtifact":
        path = Path(path or config.ARTIFACTS / ARTIFACT_FILENAME)
        artifact = joblib.load(path)
        if not isinstance(artifact, ScoringArtifact):  # pragma: no cover - corruption guard
            raise TypeError(f"{path} does not contain a ScoringArtifact.")
        return artifact

    # -- documentation -----------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "package_version": __version__,
            "feature_schema": self.feature_schema,
            "n_features": len(self.feature_schema),
            "threshold": self.threshold,
            "cost_ratio": self.cost_ratio,
            "calibrator": self.calibrator.describe(),
            "model_family": self.metadata.get("model_family"),
            "model_params": self.metadata.get("model_params"),
            "trained_on": self.metadata.get("trained_on"),
            "trained_at_utc": self.metadata.get("trained_at_utc"),
        }


# --------------------------------------------------------------------------------------
# Public scoring API
# --------------------------------------------------------------------------------------
def score_records(
    records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    artifact: ScoringArtifact | None = None,
    artifact_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Score raw records with the saved artifact (the documented inference entry point).

    ``records`` may be a single dict, a list of dicts or a DataFrame. Missing feature values,
    unseen category levels and impossible numeric values are handled by the trained pipeline;
    a missing *column* is a hard error, because that means the caller is using the wrong schema.
    """
    artifact = artifact or ScoringArtifact.load(artifact_path)
    if isinstance(records, dict):
        frame = pd.DataFrame([records])
    elif isinstance(records, list):
        frame = pd.DataFrame(records)
    else:
        frame = records.copy()

    result = artifact.decide(frame)
    out = result.to_dict(orient="records")
    for row in out:
        row["threshold_used"] = float(row["threshold_used"])
        row["probability_of_default"] = float(round(row["probability_of_default"], 6))
    return out


# --------------------------------------------------------------------------------------
# Model card
# --------------------------------------------------------------------------------------
def build_model_card(
    *,
    artifact: ScoringArtifact,
    data_contract: dict[str, Any],
    training_summary: dict[str, Any],
    metrics: dict[str, Any],
    fairness_summary: dict[str, Any],
    explainability_summary: dict[str, Any],
    environment: dict[str, Any],
    extra: dict[str, Any] | None = None,
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble the machine-readable model card (gate G9)."""
    training_frame_hash = training_summary.get("training_data_hash")
    card = {
        "schema_version": "1.0.0",
        "generated_at_utc": utc_now(),
        "package_version": __version__,
        "project": {
            "name": config.SHORT_TITLE,
            "title": config.TITLE,
            "task": config.TASK,
            "task_definition": config.TASK_DEFINITION,
        },
        "intended_use": {
            "use": config.TASK_DEFINITION["intended_use"],
            "prohibited": config.TASK_DEFINITION["prohibited_uses"],
            "human_in_the_loop": (
                "The score prioritises a manual underwriting/review queue. It must not approve "
                "or decline an application without human review and an adverse-action "
                "reason-code procedure."
            ),
        },
        "data": {
            "source": data_contract.get("path"),
            "sha256": data_contract.get("sha256"),
            "licence_note": data_contract.get("licence_note"),
            "n_rows_raw": data_contract.get("n_rows"),
            "n_columns_raw": data_contract.get("n_columns"),
            "grain": data_contract.get("grain"),
            "cohort": training_summary.get("cohort"),
            "cohort_n": training_summary.get("cohort_n"),
            "cohort_prevalence": training_summary.get("cohort_prevalence"),
            "training_data_hash": training_frame_hash,
            "split": training_summary.get("split"),
        },
        "features": {
            "schema": artifact.feature_schema,
            "n_features": len(artifact.feature_schema),
            "numeric": list(config.NUMERIC_FEATURES),
            "categorical": list(config.CATEGORICAL_FEATURES),
            "quarantined": list(config.QUARANTINED_FEATURES),
            "excluded": list(config.EXCLUDED_FEATURES),
            "audit_only": list(config.AUDIT_ONLY_FEATURES),
            "admissibility_matrix": config.ADMISSIBILITY,
            "preprocessing": {
                "invalid_ranges": config.INVALID_RANGES,
                "winsorise": config.WINSORISE,
                "min_category_count": config.MIN_CATEGORY_COUNT,
                "categorical_encoding": "one-hot with train-fitted rare-level folding; unseen "
                                        "levels are ignored (all-zero block)",
                "numeric_imputation": "train-fitted median (inside the pipeline)",
                "scaling": "standardisation for the linear model only (a model requirement, "
                           "not a data transformation); no separate scaler artifact exists",
            },
        },
        "model": {
            "family": artifact.metadata.get("model_family"),
            "params": artifact.metadata.get("model_params"),
            "imbalance_policy": artifact.metadata.get("imbalance_policy"),
            "calibration": artifact.calibrator.describe(),
            "threshold": artifact.threshold,
            "cost_ratio": artifact.cost_ratio,
            "threshold_policy": config.THRESHOLD_POLICY,
            "cost_assumptions": config.EXPOSURE_COST_ASSUMPTIONS,
            "tuning": artifact.metadata.get("tuning"),
        },
        "metrics": metrics,
        "fairness": fairness_summary,
        "explainability": explainability_summary,
        "environment": environment,
        "known_limitations": [
            "Single 2019 vintage: no temporal or external validation is possible, so no drift, "
            "stability-over-time or out-of-time performance claim is made.",
            "Random stratified split is a provisional internal-validation design (no borrower "
            "identifier exists for a grouped split, no timestamp for a temporal split).",
            "Outcome horizon after T0 is undocumented in the source file.",
            "Labels are treated as observed; no censoring or recovery modelling is possible.",
            "The EQUI incomplete-application segment is excluded from the primary cohort and "
            "must be routed to a separate verification workflow in any real deployment.",
            "Gender and age are excluded from inputs; the fairness audit documents residual "
            "disparities and proxy risk but is not a legal clearance.",
            "Threshold and calibrator are specific to this vintage and must be refit on "
            "validation data from the deployment population.",
        ],
        "monitoring_plan": {
            "input_drift": "Population Stability Index per feature vs the training reference, "
                           "alert at PSI > 0.10 (investigate) / 0.25 (retrain).",
            "missingness_alerts": "Per-field missingness monitored separately: a jump in "
                                  "pricing-field missingness is a data-quality incident, not a "
                                  "risk signal (it was the leakage channel here).",
            "score_distribution": "Weekly score histogram, flag rate and referral volume vs the "
                                  "champion reference.",
            "calibration_tracking": "Once outcomes mature, monthly calibration slope/intercept "
                                    "and Brier score against realised default rates.",
            "fairness_monitoring": "Quarterly subgroup flag-rate/TPR/FPR dashboard with tolerance "
                                   "thresholds and a documented escalation path.",
            "retraining_triggers": "PSI > 0.25 on material features, calibration slope outside "
                                   "[0.8, 1.2], or a new vintage becoming available.",
            "governance": "Champion/challenger with a shadow period, independent validation "
                          "before promotion, versioned model card per release.",
        },
        "artifact": {
            "file": ARTIFACT_FILENAME,
            "sha256": artifact_sha256 or artifact.metadata.get("artifact_sha256"),
            "scoring_api": "loan_default.artifacts.score_records(records, artifact_path=...)",
            "round_trip_test": "tests/test_artifact.py::test_raw_row_round_trip",
        },
    }
    if extra:
        card["extra"] = extra
    return card


def write_model_card(card: dict[str, Any], path: str | Path | None = None) -> Path:
    from .utils import json_dump

    path = Path(path or config.ARTIFACTS / MODEL_CARD_FILENAME)
    return json_dump(card, path)


def artifact_hash(artifact_path: str | Path | None = None) -> str:
    return sha256_file(Path(artifact_path or config.ARTIFACTS / ARTIFACT_FILENAME))


def frame_hash(frame: pd.DataFrame) -> str:
    """Content hash of the training frame, stored in the model card for traceability."""
    return sha256_dataframe(frame.reset_index(drop=True))
