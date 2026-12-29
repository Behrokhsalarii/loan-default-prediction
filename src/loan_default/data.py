"""Data contract: loading, provenance verification, repair log and cohort construction.

The functions here are the only place that reads the raw CSV.  Every transformation is
row-wise and stateless (no medians, no quantiles, no vocabularies) so that nothing fitted
can ever see validation or test rows.  Fitted transformations live in ``preprocess``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import config
from .utils import get_logger, sha256_file

logger = get_logger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = tuple(config.ADMISSIBILITY.keys())


# --------------------------------------------------------------------------------------
# Loading + provenance
# --------------------------------------------------------------------------------------
@dataclass
class DataContract:
    """Everything a reviewer needs to know about the file behind the numbers."""

    path: str
    sha256: str
    sha256_matches_expected: bool
    n_rows: int
    n_columns: int
    columns: list[str]
    dtypes: dict[str, str]
    duplicate_rows: int
    duplicate_ids: int
    missing_columns: list[str]
    target_prevalence: float
    n_defaults: int
    year_values: list[int]
    encoding: str = "utf-8"
    grain: str = "one row per mortgage application"
    licence_note: str = (
        "Kaggle 'Loan Default' dataset (yasserh/loan-default-dataset), redistributed here "
        "under the dataset's CC0 1.0 public-domain dedication as stated on the Kaggle page. "
        "The CC0 claim was verified on the dataset page, not against a signed licence deed; "
        "confirm before any commercial redistribution."
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "sha256_matches_expected": self.sha256_matches_expected,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": self.columns,
            "dtypes": self.dtypes,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_ids": self.duplicate_ids,
            "missing_columns": self.missing_columns,
            "target_prevalence": self.target_prevalence,
            "n_defaults": self.n_defaults,
            "year_values": self.year_values,
            "grain": self.grain,
            "licence_note": self.licence_note,
        }


def load_raw(path: str | Path | None = None, verify: bool = True) -> tuple[pd.DataFrame, DataContract]:
    """Read the raw CSV and verify its provenance hash.

    A hash mismatch raises ``ValueError`` rather than logging a warning: every number in the
    report is conditioned on this exact file.
    """
    path = Path(path or config.RAW_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Run `python scripts/00_fetch_data.py` "
            f"(documented in data/raw/provenance.md) or download the file manually."
        )

    digest = sha256_file(path)
    matches = digest == config.EXPECTED_RAW_SHA256
    if verify and not matches:
        raise ValueError(
            "Raw file SHA-256 does not match the expected hash.\n"
            f"  expected: {config.EXPECTED_RAW_SHA256}\n  actual:   {digest}\n"
            "Re-run scripts/00_fetch_data.py, or update EXPECTED_RAW_SHA256 (and every "
            "reported number) deliberately if a different file is intended."
        )

    df = pd.read_csv(path, low_memory=False)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Schema violation: missing required columns {missing}")

    contract = DataContract(
        path=str(path.relative_to(config.ROOT)) if path.is_relative_to(config.ROOT) else str(path),
        sha256=digest,
        sha256_matches_expected=matches,
        n_rows=int(df.shape[0]),
        n_columns=int(df.shape[1]),
        columns=list(df.columns),
        dtypes={c: str(df[c].dtype) for c in df.columns},
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_ids=int(df[config.ID_COLUMN].duplicated().sum()),
        missing_columns=missing,
        target_prevalence=float(df[config.TARGET].mean()),
        n_defaults=int(df[config.TARGET].sum()),
        year_values=sorted(int(v) for v in df["year"].dropna().unique()),
    )
    logger.info(
        "Loaded %s | shape=%s | SHA-256 %s | prevalence %.4f",
        contract.path, (contract.n_rows, contract.n_columns),
        "verified" if matches else "UNVERIFIED", contract.target_prevalence,
    )
    return df, contract


# --------------------------------------------------------------------------------------
# Repair log
# --------------------------------------------------------------------------------------
@dataclass
class RepairLog:
    """Counts of every documented data repair, so nothing is silently 'cleaned'."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    def add(self, rule: str, column: str, rows_affected: int, detail: str) -> None:
        self.entries.append(
            {"rule": rule, "column": column, "rows_affected": int(rows_affected), "detail": detail}
        )

    def as_list(self) -> list[dict[str, Any]]:
        return self.entries

    def total_rows_touched(self) -> int:
        return int(sum(e["rows_affected"] for e in self.entries))


def apply_repairs(df: pd.DataFrame) -> tuple[pd.DataFrame, RepairLog]:
    """Apply the documented, row-wise repairs and log every count.

    Repairs are deliberately *minimal*: canonicalise spellings, and map business-impossible
    values to missing.  Nothing is imputed here (imputation is a train-fitted step) and no
    row is dropped (dropping is a cohort decision, logged separately).
    """
    out = df.copy()
    log = RepairLog()

    # 1) Category canonicalisation (typos / inconsistent casing).
    for column, mapping in config.CATEGORY_CANONICALISATION.items():
        if column not in out.columns:
            continue
        before = out[column].astype("object")
        after = before.replace(mapping)
        changed = int((before.fillna("__NA__") != after.fillna("__NA__")).sum())
        if changed:
            out[column] = after
            log.add(
                rule="canonicalise_category",
                column=column,
                rows_affected=changed,
                detail=f"mapping={mapping}",
            )

    # 2) Impossible numeric values -> missing (documented business ranges).
    for column, (low, high) in config.INVALID_RANGES.items():
        if column not in out.columns:
            continue
        values = pd.to_numeric(out[column], errors="coerce")
        invalid = values.notna() & ((values < low) | (values > high))
        n_invalid = int(invalid.sum())
        if n_invalid:
            out.loc[invalid, column] = np.nan
            log.add(
                rule="invalid_range_to_missing",
                column=column,
                rows_affected=n_invalid,
                detail=f"outside [{low}, {high}] -> missing (train-fitted median imputation later)",
            )

    # 3) Type normalisation of the target (documented as 0/1).
    unexpected = sorted(set(pd.unique(out[config.TARGET].dropna())) - {0, 1})
    if unexpected:
        raise ValueError(f"Target contains undocumented values: {unexpected}")
    out[config.TARGET] = out[config.TARGET].astype(int)

    logger.info("Repair log: %d rules, %d row-level changes", len(log.entries), log.total_rows_touched())
    return out, log


# --------------------------------------------------------------------------------------
# Cohorts
# --------------------------------------------------------------------------------------
def _complete_case_mask(df: pd.DataFrame) -> pd.Series:
    features = [f for f in config.PRIMARY_FEATURES if f in df.columns]
    return df[features].notna().all(axis=1)


COHORT_PREDICATES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all_rows": lambda df: pd.Series(True, index=df.index),
    "complete_application": lambda df: df["credit_type"] != "EQUI",
    "complete_case": lambda df: (df["credit_type"] != "EQUI") & _complete_case_mask(df),
    "equi_only": lambda df: df["credit_type"] == "EQUI",
}


@dataclass
class Cohort:
    """A named population with its own denominator and prevalence."""

    name: str
    description: str
    role: str
    frame: pd.DataFrame

    @property
    def n(self) -> int:
        return int(len(self.frame))

    @property
    def n_positives(self) -> int:
        return int(self.frame[config.TARGET].sum())

    @property
    def prevalence(self) -> float:
        return float(self.frame[config.TARGET].mean())

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "description": self.description,
            "n_rows": self.n,
            "n_defaults": self.n_positives,
            "n_non_defaults": self.n - self.n_positives,
            "prevalence": self.prevalence,
        }


def build_cohorts(df: pd.DataFrame) -> dict[str, Cohort]:
    """Materialise every registered cohort, preserving the raw index for auditability."""
    cohorts: dict[str, Cohort] = {}
    for name, spec in config.COHORTS.items():
        mask = COHORT_PREDICATES[name](df)
        frame = df.loc[mask.fillna(False)].copy()
        if frame.empty:
            raise ValueError(f"Cohort '{name}' is empty - check the predicate.")
        cohorts[name] = Cohort(
            name=name,
            description=spec["description"],
            role=spec["role"],
            frame=frame,
        )
        logger.info(
            "cohort %-22s n=%7d  defaults=%6d  prevalence=%.4f",
            name, cohorts[name].n, cohorts[name].n_positives, cohorts[name].prevalence,
        )
    return cohorts


def cohort_flow(raw_n: int, cohorts: dict[str, Cohort]) -> list[dict[str, Any]]:
    """Row counts at every exclusion step (gate G1: the numbers must match the filters)."""
    primary = cohorts[config.PRIMARY_COHORT_NAME]
    equi = cohorts["equi_only"]
    return [
        {"step": 0, "stage": "Raw file rows", "rows": raw_n, "removed": 0,
         "note": "148,670 x 34, single 2019 vintage"},
        {"step": 1, "stage": "Duplicate rows / duplicate IDs removed", "rows": raw_n, "removed": 0,
         "note": "0 exact duplicates, 0 duplicate IDs"},
        {"step": 2, "stage": "Rows with a defined Status (eligible population)", "rows": raw_n,
         "removed": 0, "note": "Status is complete for all rows"},
        {"step": 3, "stage": "Excluded incomplete-application segment (credit_type == EQUI)",
         "rows": primary.n, "removed": equi.n,
         "note": f"EQUI n={equi.n:,}, prevalence {equi.prevalence:.4%} - completeness artifact"},
        {"step": 4, "stage": "PRIMARY MODELLING COHORT (complete applications)", "rows": primary.n,
         "removed": 0,
         "note": f"prevalence {primary.prevalence:.4%} ({primary.n_positives:,} defaults)"},
    ]


def missingness_table(df: pd.DataFrame, group_col: str = config.TARGET) -> pd.DataFrame:
    """Missingness (%) per column, overall and by group (Status by default)."""
    rows = []
    for column in df.columns:
        share = df[column].isna().mean() * 100
        by_group = df.groupby(group_col)[column].apply(lambda s: s.isna().mean() * 100)
        row = {"column": column, "missing_pct_overall": round(float(share), 4)}
        for g, v in by_group.items():
            row[f"missing_pct_{group_col}={g}"] = round(float(v), 4)
        row["n_unique"] = int(df[column].nunique(dropna=True))
        row["dtype"] = str(df[column].dtype)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("missing_pct_overall", ascending=False)


def single_field_missingness_rules(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Accuracy of the 'missing => default' rule for every column with missing values.

    This is the leakage diagnostic that motivates quarantining the pricing fields: any rule
    whose accuracy approaches the positive-class-share-complement is carrying the label.
    """
    baseline = max(df[config.TARGET].mean(), 1 - df[config.TARGET].mean())
    out: list[dict[str, Any]] = []
    for column in df.columns:
        if column == config.TARGET or not df[column].isna().any():
            continue
        missing = df[column].isna()
        predicted = missing.astype(int)
        accuracy = float((predicted == df[config.TARGET]).mean())
        defaults_missing = float(df.loc[df[config.TARGET] == 1, column].isna().mean())
        nondefaults_missing = float(df.loc[df[config.TARGET] == 0, column].isna().mean())
        out.append({
            "column": column,
            "missing_pct": round(float(missing.mean() * 100), 4),
            "missing_pct_defaults": round(defaults_missing * 100, 4),
            "missing_pct_non_defaults": round(nondefaults_missing * 100, 4),
            "rule_accuracy": round(accuracy, 6),
            "majority_baseline_accuracy": round(baseline, 6),
            "lift_over_baseline": round(accuracy - baseline, 6),
            "leakage_flag": bool(accuracy - baseline > 0.05),
        })
    return sorted(out, key=lambda r: -r["rule_accuracy"])


def joint_missingness_patterns(df: pd.DataFrame, columns: list[str], top: int = 12) -> list[dict[str, Any]]:
    """Most frequent joint missingness patterns across a set of columns, by Status."""
    present = [c for c in columns if c in df.columns]
    pattern = df[present].isna().astype(int).astype(str).agg("".join, axis=1)
    counts = pattern.value_counts().head(top)
    out = []
    for pattern_str, n in counts.items():
        subset = df.loc[pattern == pattern_str]
        out.append({
            "pattern": pattern_str,
            "columns": present,
            "n_rows": int(n),
            "share_of_cohort": round(float(n / len(df)), 6),
            "prevalence_in_pattern": round(float(subset[config.TARGET].mean()), 6),
            "missing_columns": [c for c, bit in zip(present, pattern_str) if bit == "1"],
        })
    return out


def is_duplicate_of_ltv(df: pd.DataFrame, tol: float = 1e-6) -> dict[str, Any]:
    """Prove (or refute) that LTV is exactly 100 * loan_amount / property_value."""
    sub = df.dropna(subset=["LTV", "loan_amount", "property_value"])
    implied = 100 * sub["loan_amount"] / sub["property_value"]
    diff = (sub["LTV"] - implied).abs()
    return {
        "n_rows_compared": int(len(sub)),
        "correlation": float(np.corrcoef(sub["LTV"], implied)[0, 1]),
        "max_abs_difference": float(diff.max()),
        "share_within_tolerance": float((diff < tol).mean()),
        "verified_duplicate": bool((diff < tol).all()),
    }
