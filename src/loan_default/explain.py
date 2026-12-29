"""Explainability that survives the leakage fix.

Two independent views are produced on *validation* data only:

1. grouped permutation importance (model-agnostic, in ROC-AUC units);
2. SHAP values from the tree model, aggregated back to source features.

Both are computed on a model that has no quarantined pricing field and no median-spike
missingness channel, which is what makes them interpretable at all: the previous notebook's
importances were dominated (0.992) by ``Interest_rate_spread``, a label proxy.

Language discipline: every statement produced from these numbers is associational ("associated
with a higher predicted default probability"). No causal claim is made, because no causal
design exists here.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from .utils import get_logger

logger = get_logger(__name__)


# --------------------------------------------------------------------------------------
# Grouped permutation importance
# --------------------------------------------------------------------------------------
def grouped_permutation_importance(
    predict_proba: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: Sequence[int],
    groups: dict[str, list[str]],
    *,
    n_repeats: int = 5,
    seed: int = config.SEED,
    scoring: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
) -> pd.DataFrame:
    """Permutation importance where every dummy of a source feature is permuted jointly.

    Computed on the *transformed* validation matrix: preprocessing is deterministic and
    row-wise once imputation has been applied, so permuting transformed columns of a group
    together preserves the joint distribution of that feature and avoids the artificial
    "one hot dummy at a time" fragmentation that makes one-hot importances unreadable.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    baseline = float(scoring(y, predict_proba(X)))

    rows = []
    for group, columns in groups.items():
        present = [c for c in columns if c in X.columns]
        if not present:
            continue
        deltas = []
        for _ in range(n_repeats):
            permuted = X.copy()
            order = rng.permutation(len(X))
            permuted[present] = X[present].to_numpy()[order]
            score = float(scoring(y, predict_proba(permuted)))
            deltas.append(baseline - score)
        rows.append({
            "feature": group,
            "n_columns_in_group": len(present),
            "importance_mean_auc_drop": float(np.mean(deltas)),
            "importance_std_auc_drop": float(np.std(deltas)),
            "n_repeats": n_repeats,
        })

    table = pd.DataFrame(rows).sort_values("importance_mean_auc_drop", ascending=False)
    table.attrs["baseline_roc_auc"] = baseline
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------------------
def shap_values(
    estimator,
    X_transformed: pd.DataFrame,
    source_map: Sequence[str],
    *,
    max_rows: int = 3000,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """SHAP values for a tree model on a validation sample, aggregated to source features.

    ``source_map`` maps each transformed column to its source feature, so the reported ranking
    is at the level of business variables (Region, not Region_north / Region_south / ...).
    """
    import shap

    rng = np.random.default_rng(seed)
    n = min(max_rows, len(X_transformed))
    idx = rng.choice(len(X_transformed), size=n, replace=False)
    sample = X_transformed.iloc[idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(sample)
    if isinstance(values, list):          # binary classifiers returning a list per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                  # (n, features, 2) layout
        values = values[:, :, 1]

    frame = pd.DataFrame(values, columns=sample.columns)
    grouped = frame.T.groupby(np.asarray(source_map)).sum().T

    ranked = (
        grouped.abs().mean()
        .sort_values(ascending=False)
        .rename("mean_abs_shap")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    return {
        "n_rows": int(n),
        "grouped_mean_abs_shap": ranked.to_dict(orient="records"),
        "grouped_values": grouped,
        "sample": sample,
        "source_map": list(source_map),
        "base_value": float(np.mean(explainer.expected_value[1]
                                     if isinstance(explainer.expected_value, (list, np.ndarray))
                                     else explainer.expected_value)),
    }


def direction_summary(
    grouped_values: pd.DataFrame,
    sample_transformed: pd.DataFrame,
    features: Sequence[str],
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Sign of the association for the strongest features (associational language only).

    For each top feature the Spearman correlation between the feature's own SHAP contribution
    and a monotone proxy of its value is reported; for one-hot groups the proxy is the share of
    active dummies, which makes the direction readable without inventing an ordering for
    nominal levels.
    """
    from scipy.stats import spearmanr

    out = []
    strength = grouped_values.abs().mean().sort_values(ascending=False)
    for feature in list(strength.index)[:top_k]:
        contributions = grouped_values[feature].to_numpy()
        columns = [c for c in sample_transformed.columns
                   if c.split("__", 1)[-1] == feature or c.split("__", 1)[-1].startswith(feature + "_")]
        if columns:
            proxy = sample_transformed[columns].to_numpy(dtype=float).mean(axis=1)
        elif feature in sample_transformed.columns:
            proxy = sample_transformed[feature].to_numpy(dtype=float)
        else:
            continue
        if np.ptp(proxy) == 0:      # constant proxy (e.g. an always-zero dummy block)
            rho, pval = np.nan, np.nan
        else:
            rho, pval = spearmanr(proxy, contributions)
        out.append({
            "feature": feature,
            "mean_abs_shap": float(strength[feature]),
            "spearman_rho_shap_vs_value": float(rho) if np.isfinite(rho) else None,
            "p_value": float(pval) if np.isfinite(pval) else None,
            "association_direction": ("not monotone (constant or mixed proxy)"
                                      if not np.isfinite(rho) else
                                      "higher values associated with higher predicted risk"
                                      if rho > 0 else
                                      "higher values associated with lower predicted risk"),
        })
    return out


NON_CAUSAL_DISCLAIMER = (
    "All explainability statements in this project are associational. Permutation importance "
    "and SHAP quantify how the fitted score uses each input within this dataset; they do not "
    "identify causal effects, they do not justify policy interventions, and they are not "
    "adverse-action reason codes. A validated reason-code procedure (e.g. reason codes derived "
    "from monotone constrained contributions with documented grouping and human review) would "
    "be required before any adverse-action communication."
)
