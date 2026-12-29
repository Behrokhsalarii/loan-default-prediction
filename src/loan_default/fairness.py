"""Protected-attribute governance: subgroup audit, include-vs-exclude test and proxy review.

The project excludes Gender and age from model inputs by default (see ``config.FAIRNESS``).
Exclusion is not the end of the obligation: the audit must still show how the score behaves
for each group, whether the retained features act as proxies for the excluded attributes, and
what residual risk remains.  Nothing here decides legality - it produces the evidence pack
that legal/compliance review consumes.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config
from .evaluate import segment_table
from .utils import get_logger

logger = get_logger(__name__)


AGE_ORDER = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]

#: Proxy targets are defined as explicit callables (not ``DataFrame.eval`` strings, which do
#: not reliably parse string comparisons) so that the proxy review is unambiguous.
PROXY_TARGET_DEFINITIONS: dict[str, "Callable[[pd.DataFrame], pd.Series]"] = {
    "Gender == 'Female'": lambda df: df["Gender"] == "Female",
    "age in ('<25','25-34')": lambda df: df["age"].isin(["<25", "25-34"]),
    "Gender == 'Sex Not Available'": lambda df: df["Gender"] == "Sex Not Available",
    "age in ('65-74','>74')": lambda df: df["age"].isin(["65-74", ">74"]),
}


def age_band(series: pd.Series) -> pd.Series:
    """Ordered age bands (the source column is already categorical and ordered)."""
    ordered = pd.Categorical(series.astype("object"), categories=AGE_ORDER, ordered=True)
    return ordered


def subgroup_audit(
    frame: pd.DataFrame,
    y: Sequence[int],
    p: Sequence[float],
    threshold: float,
    dimensions: Sequence[str] = config.PROTECTED_ATTRIBUTES,
    min_n: int = config.FAIRNESS["min_group_size"],
) -> dict[str, list[dict[str, Any]]]:
    """Performance, calibration-in-the-large and flag rates by protected group.

    Reported for every subgroup with ``n`` attached, and flagged when a group is too small to
    support an inference instead of quietly dropping it.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for dim in dimensions:
        if dim not in frame.columns:
            continue
        table = segment_table(frame, y, p, by=dim, threshold=threshold, min_n=min_n)
        for row in table:
            row["disparate_impact_flag_rate"] = None
        # Ratios relative to the largest group (reference) make disparities readable.
        reference = max(table, key=lambda r: r["n"])
        for row in table:
            if reference["flag_rate"] > 0:
                row["flag_rate_ratio_to_reference"] = row["flag_rate"] / reference["flag_rate"]
            if reference["tpr"] and row["tpr"]:
                row["tpr_ratio_to_reference"] = row["tpr"] / reference["tpr"]
        out[dim] = table
        logger.info("Fairness audit computed for %s (%d groups)", dim, len(table))
    return out


def subgroup_gap_summary(audit: dict[str, list[dict[str, Any]]], metric: str = "fpr") -> dict[str, Any]:
    """Max-min gap for a metric across groups - the headline disparity number."""
    summary = {}
    for dim, rows in audit.items():
        usable = [r for r in rows if not r.get("below_min_group_size") and r.get(metric) is not None]
        if len(usable) < 2:
            continue
        values = {r["group"]: float(r[metric]) for r in usable}
        lo = min(values.items(), key=lambda kv: kv[1])
        hi = max(values.items(), key=lambda kv: kv[1])
        summary[dim] = {
            "metric": metric,
            "min_group": lo[0], "min_value": lo[1],
            "max_group": hi[0], "max_value": hi[1],
            "gap": hi[1] - lo[1],
            "ratio": (hi[1] / lo[1]) if lo[1] else None,
        }
    return summary


def proxy_review(
    train_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str] | None = None,
    seed: int = config.SEED,
) -> list[dict[str, Any]]:
    """Can the retained features reconstruct a protected attribute?

    A high AUC means the model inputs are a proxy for the excluded attribute: excluding the
    column would then be a formality, and the disparity audit becomes more - not less -
    important.  A low AUC supports the exclusion.  Both outcomes are published.

    ``targets`` are labels resolved through :data:`PROXY_TARGET_DEFINITIONS`, e.g.
    ``"Gender == 'Female'"``.
    """
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import Pipeline

    from .preprocess import InvalidValueCleaner, build_preprocessor

    targets = list(targets or config.FAIRNESS["proxy_review_targets"])
    numeric = [f for f in features if f in config.NUMERIC_FEATURES]
    categorical = [f for f in features if f not in numeric]

    results = []
    for expression in targets:
        if expression not in PROXY_TARGET_DEFINITIONS:
            raise KeyError(
                f"Unknown proxy target '{expression}'. Register it in "
                f"fairness.PROXY_TARGET_DEFINITIONS."
            )
        y_train = PROXY_TARGET_DEFINITIONS[expression](train_frame).astype(int)
        y_eval = PROXY_TARGET_DEFINITIONS[expression](eval_frame).astype(int)
        if y_train.nunique() < 2 or y_eval.nunique() < 2:
            continue

        model = Pipeline([
            ("clean", InvalidValueCleaner(config.INVALID_RANGES)),
            ("prep", build_preprocessor(numeric, categorical, scale=False)),
            ("clf", LGBMClassifier(
                n_estimators=200, learning_rate=0.05, num_leaves=31,
                random_state=seed, verbose=-1,
            )),
        ])
        model.fit(train_frame[list(features)], y_train)
        proba = model.predict_proba(eval_frame[list(features)])[:, 1]
        auc = float(roc_auc_score(y_eval, proba))
        base_rate = float(y_eval.mean())

        results.append({
            "protected_expression": expression,
            "proxy_auc_on_validation": auc,
            "target_base_rate_validation": base_rate,
            "n_train": int(len(train_frame)),
            "n_eval": int(len(eval_frame)),
            "interpretation": (
                "Features carry material information about the protected attribute "
                "(proxy risk: high)." if auc >= 0.70 else
                "Features carry limited information about the protected attribute, but any "
                "above-chance signal is worth documenting."
                if auc >= 0.60 else
                "Features carry little information about the protected attribute."
            ),
        })
        logger.info("Proxy review %s -> AUC %.4f", expression, auc)
    return results


def remediation_log(audit: dict[str, list[dict[str, Any]]]) -> list[dict[str, str]]:
    """Remediation options considered, with the decision and residual risk for each."""
    gaps = subgroup_gap_summary(audit)
    fpr_gap = gaps.get("Gender", {}).get("gap")
    return [
        {
            "option": "Exclude Gender and age from model inputs",
            "decision": "ADOPTED",
            "rationale": "Removes direct use of protected attributes and the need for a legal "
                         "justification for their inclusion.",
        },
        {
            "option": "Subgroup-specific thresholds (equalised odds style)",
            "decision": "CONSIDERED, NOT ADOPTED",
            "rationale": "Would change flag rates by group and may itself constitute "
                         "differential treatment; needs legal sign-off before any use.",
        },
        {
            "option": "Feature removal based on disparity evidence",
            "decision": "NOT TRIGGERED",
            "rationale": "No retained feature produced both a large disparity signal and was "
                         "replaceable; removing Region or product flags would materially degrade "
                         "ranking for all groups.",
        },
        {
            "option": "Proxy monitoring in production",
            "decision": "ADOPTED (monitoring plan)",
            "rationale": f"Re-run the proxy review each vintage. Largest observed subgroup "
                         f"false-positive-rate gap (Gender): "
                         f"{'n/a' if fpr_gap is None else f'{fpr_gap:.4f}'} - tracked as a "
                         f"tolerance metric with a review trigger.",
        },
        {
            "option": "Worked-example (matched-pair) testing",
            "decision": "REQUIRED BEFORE DEPLOYMENT",
            "rationale": "Identical applications differing only in a protected attribute must "
                         "receive the same score; this is a pre-deployment acceptance test, not "
                         "something a retrospective audit can substitute for.",
        },
    ]
