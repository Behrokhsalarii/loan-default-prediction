"""Statistical tests that go beyond point estimates.

The only test implemented here is DeLong's test for two correlated ROC-AUCs. It answers a
question the report must be able to answer without hand-waving: *is the gap between two model
families larger than the sampling noise in the same test rows?* Correlated AUCs (same applicants,
different models) require the DeLong variance estimator; a naive two-sample test is wrong.

Reference: DeLong, DeLong & Clarke-Pearson (1988), *Comparing the areas under two or more
correlated receiver operating characteristic curves: a nonparametric approach*, Biometrics 44(3).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import stats


def _structural_components(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Placement values (V10, V01) used by the DeLong estimator."""
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]

    # Mid-rank based placement computation, O(n log n).
    positive = p_sorted[y_sorted == 1]
    negative = p_sorted[y_sorted == 0]
    m, n = len(positive), len(negative)
    if m == 0 or n == 0:
        raise ValueError("DeLong test requires both classes to be present.")

    # V10 for positives: proportion of negatives scored below each positive (ties count 0.5)
    v10 = np.searchsorted(negative, positive, side="left")
    v10 = v10 + 0.5 * (
        np.searchsorted(negative, positive, side="right") - np.searchsorted(negative, positive, side="left")
    )
    v10 = v10 / n

    # V01 for negatives: proportion of positives scored above each negative (ties count 0.5)
    v01 = np.searchsorted(positive, negative, side="right")
    v01 = (m - v01) + 0.5 * (
        np.searchsorted(positive, negative, side="right") - np.searchsorted(positive, negative, side="left")
    )
    v01 = v01 / m
    return v10, v01


MATERIAL_AUC_GAP = 0.005
"""AUC gap below which a difference is treated as operationally immaterial.

With tens of thousands of validation rows, a 0.0004 AUC difference can be statistically
detectable while being irrelevant to a credit policy. Both statements are reported: the test
decision and the materiality reading.
"""


def interpret_difference(
    difference: float, p_value: float | None, material_gap: float = MATERIAL_AUC_GAP
) -> str:
    """Translate a test result into a decision-relevant sentence."""
    if p_value is None:
        return "test statistic undefined on this sample"
    if p_value >= 0.05:
        return "difference is within sampling noise - decide on simplicity, not the third decimal"
    if abs(difference) < material_gap:
        return (f"statistically detectable but operationally immaterial "
                f"(abs(delta AUC) < {material_gap})")
    direction = "better" if difference > 0 else "worse"
    return f"materially {direction} than the comparator (delta AUC beyond {material_gap})"


def delong_test(
    y: Sequence[int], p_a: Sequence[float], p_b: Sequence[float]
) -> dict[str, Any]:
    """Compare two ROC-AUCs computed on the same rows.

    Returns the two AUCs, their difference, the z statistic and the two-sided p-value. A
    non-significant result is reported as such: two families that are statistically
    indistinguishable should be decided on simplicity, not on the third decimal place.
    """
    y = np.asarray(y, dtype=int)
    p_a = np.asarray(p_a, dtype=float)
    p_b = np.asarray(p_b, dtype=float)

    v10_a, v01_a = _structural_components(y, p_a)
    v10_b, v01_b = _structural_components(y, p_b)

    auc_a, auc_b = float(v10_a.mean()), float(v10_b.mean())
    m, n = len(v10_a), len(v01_a)

    var_a = v10_a.var(ddof=1) / m + v01_a.var(ddof=1) / n
    var_b = v10_b.var(ddof=1) / m + v01_b.var(ddof=1) / n
    cov = (
        np.cov(v10_a, v10_b, ddof=1)[0, 1] / m
        + np.cov(v01_a, v01_b, ddof=1)[0, 1] / n
    )

    variance_diff = var_a + var_b - 2 * cov
    diff = auc_a - auc_b
    if variance_diff <= 0:
        # Identical (or exactly collinear) models: the difference is exactly zero, so the
        # correct answer is p = 1 rather than an undefined statistic.
        z = 0.0 if abs(diff) < 1e-12 else np.nan
        p_value = 1.0 if z == 0.0 else np.nan
    else:
        z = diff / np.sqrt(variance_diff)
        p_value = float(2 * stats.norm.sf(abs(z)))

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "difference": diff,
        "std_error_difference": float(np.sqrt(variance_diff)) if variance_diff > 0 else None,
        "z_statistic": float(z) if np.isfinite(z) else None,
        "p_value": p_value if np.isfinite(p_value) else None,
        "significant_at_5pct": (p_value < 0.05) if np.isfinite(p_value) else None,
        "n": int(len(y)),
        "n_positives": int(y.sum()),
    }
