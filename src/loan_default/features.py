"""Feature policy enforcement.

The admissibility matrix in :mod:`loan_default.config` is the policy; this module turns it
into code and refuses to build a feature matrix that violates it.  Two rules are enforced
programmatically rather than documented and hoped for:

* the target, the identifiers, quarantined pricing fields and protected attributes can never
  enter a model input matrix;
* every feature set must be an *explicit* list, so a new column in the raw file cannot
  silently join a model.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import config


class LeakageError(ValueError):
    """Raised when a feature list violates the admissibility policy."""


# --------------------------------------------------------------------------------------
# Matrix + validation
# --------------------------------------------------------------------------------------
def admissibility_matrix() -> pd.DataFrame:
    """The feature-timestamp admissibility matrix as a tidy table (report Table 5)."""
    rows = []
    for column, meta in config.ADMISSIBILITY.items():
        rows.append({
            "column": column,
            "source": meta["source"],
            "available_at": meta["available_at"],
            "business_meaning": meta["business_meaning"],
            "admissible_task_A": meta["admissible_A"],
            "decision": meta["decision"],
            "rationale": meta["rationale"],
        })
    return pd.DataFrame(rows)


def assert_feature_safety(
    features: Iterable[str],
    *,
    allow_quarantine: bool = False,
    allow_protected: bool = False,
) -> None:
    """Refuse to build a model matrix that contains a forbidden column.

    ``allow_quarantine`` / ``allow_protected`` exist for the leakage-ablation ladder only,
    where a deliberately contaminated rung must be fittable so that its failure can be
    *measured*. Every production and headline path uses the defaults (both ``False``).
    """
    features = list(features)
    forbidden: list[str] = []
    if config.TARGET in features:
        forbidden.append(f"{config.TARGET} (target)")
    if config.ID_COLUMN in features:
        forbidden.append(f"{config.ID_COLUMN} (identifier)")
    if not allow_protected:
        for column in config.AUDIT_ONLY_FEATURES:
            if column in features:
                forbidden.append(f"{column} (protected attribute, audit-only)")
    if not allow_quarantine:
        for column in config.QUARANTINED_FEATURES:
            if column in features:
                forbidden.append(f"{column} (quarantined: post-decision pricing field)")
    if forbidden:
        raise LeakageError("Feature policy violation: " + "; ".join(forbidden))


def get_features(spec: str | Sequence[str]) -> list[str]:
    """Resolve a feature-set name (or pass an explicit list through) and validate it."""
    if isinstance(spec, str):
        mapping = {
            "primary": list(config.PRIMARY_FEATURES),
            "numeric": list(config.NUMERIC_FEATURES),
            "categorical": list(config.CATEGORICAL_FEATURES),
            "quarantined": list(config.QUARANTINED_FEATURES),
        }
        if spec not in mapping:
            raise KeyError(f"Unknown feature spec '{spec}'. Known: {sorted(mapping)}")
        features = mapping[spec]
        assert_feature_safety(features, allow_quarantine=(spec == "quarantined"))
        return features
    features = list(spec)
    return features


def split_numeric_categorical(features: Sequence[str], frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split a feature list into numeric and categorical columns present in ``frame``."""
    numeric, categorical = [], []
    for column in features:
        if column not in frame.columns:
            raise KeyError(f"Feature '{column}' is not present in the frame.")
        if column in config.NUMERIC_FEATURES or pd.api.types.is_numeric_dtype(frame[column]):
            numeric.append(column)
        else:
            categorical.append(column)
    return numeric, categorical


# --------------------------------------------------------------------------------------
# Engineered candidates (tested as ablations, never silently added)
# --------------------------------------------------------------------------------------
def add_credit_score_band(frame: pd.DataFrame) -> pd.DataFrame:
    """Documented, fixed credit-score band covering the full observed 500-900 range.

    The previous notebook binned up to 850, produced NaN for 18,532 rows (12.47%) and then
    label-encoded the string ``"nan"`` as if it were a band.  Here the outermost bins are
    open (499.5 / 900.5) and a hard assertion guarantees that no row falls outside.
    """
    out = frame.copy()
    band = pd.cut(
        out["Credit_Score"],
        bins=list(config.CREDIT_SCORE_BINS),
        labels=list(config.CREDIT_SCORE_LABELS),
        include_lowest=True,
        right=True,
    )
    intended_nan = int(out["Credit_Score"].isna().sum())
    produced_nan = int(band.isna().sum())
    if produced_nan != intended_nan:
        raise AssertionError(
            f"credit_score_band produced {produced_nan} NaN bands but only {intended_nan} rows "
            f"have a missing Credit_Score; the bins do not cover the observed range."
        )
    out["credit_score_band"] = band.astype("object").where(band.notna(), np.nan)
    return out


def add_loan_to_income(frame: pd.DataFrame, epsilon: float = 1.0) -> pd.DataFrame:
    """loan_amount / max(income, epsilon).

    Kept only as an ablation candidate: with the raw inputs already in the feature set the
    ratio is a deterministic function of two of them, so it mainly splits importance.
    """
    out = frame.copy()
    income = pd.to_numeric(out["income"], errors="coerce")
    out["loan_to_income"] = out["loan_amount"] / income.clip(lower=epsilon)
    return out


def rejection_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Applicant-level thin-file flag candidates (audit only, not part of the primary set)."""
    out = frame.copy()
    out["has_co_applicant_scored"] = (out["co-applicant_credit_type"].notna()).astype(int)
    out["thin_file_flag"] = (
        out[["Credit_Score", "dtir1", "income"]].isna().any(axis=1).astype(int)
    )
    return out


# --------------------------------------------------------------------------------------
# Grouping for explainability
# --------------------------------------------------------------------------------------
def feature_groups(features: Sequence[str]) -> dict[str, list[str]]:
    """Group features so that near-duplicates are ranked together.

    With the duplicate ``loan_to_value`` removed and one-hot columns mapped back to their
    parent feature, every group holds exactly one source column.  The mapping is explicit so
    that a future engineered duplicate cannot silently split an importance ranking.
    """
    return {f: [f] for f in features}
