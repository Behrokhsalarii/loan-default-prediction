"""Decision-grade evaluation: ranking, probability quality, calibration, cost, uncertainty.

Design principles:

* every metric is reported with its denominator (``n`` and prevalence travel with the number);
* ranking metrics alone are never treated as a result - calibration and an explicit cost
  policy decide whether a model is usable;
* the 0.5 cut-off is a reference point, not a policy;
* all confidence intervals come from a stratified bootstrap so that uncertainty is visible
  in every table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from . import config
from .utils import get_logger

logger = get_logger(__name__)

EPS = 1e-6


# --------------------------------------------------------------------------------------
# Core metrics
# --------------------------------------------------------------------------------------
def rank_metrics(y: Sequence[int], p: Sequence[float]) -> dict[str, float]:
    """Prevalence, ROC-AUC, PR-AUC/AP and probability-quality scores (no threshold)."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return {
        "n": int(len(y)),
        "n_positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_predicted_probability": float(p.mean()),
        "calibration_in_the_large": float(p.mean() - y.mean()),
        "pr_auc_lift_over_prevalence": float(average_precision_score(y, p) / max(y.mean(), EPS)),
    }


def expected_calibration_error(y: Sequence[int], p: Sequence[float], n_bins: int = 10) -> dict[str, float]:
    """Equal-frequency (quantile) ECE plus the maximum bin gap."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    order = np.argsort(p)
    y_sorted, p_sorted = y[order], p[order]
    bins = np.array_split(np.arange(len(p_sorted)), n_bins)
    ece, max_gap, table = 0.0, 0.0, []
    for b in bins:
        if len(b) == 0:
            continue
        mean_p = float(p_sorted[b].mean())
        frac_pos = float(y_sorted[b].mean())
        gap = abs(frac_pos - mean_p)
        ece += len(b) / len(p_sorted) * gap
        max_gap = max(max_gap, gap)
        table.append({"bin_n": int(len(b)), "mean_predicted": mean_p, "observed": frac_pos,
                      "gap": gap})
    return {"ece": float(ece), "max_bin_gap": float(max_gap), "bins": table}


def calibration_slope_intercept(y: Sequence[int], p: Sequence[float]) -> dict[str, float]:
    """Fit ``logit(y) = a + b * logit(p)``; b = 1 and a = 0 is perfect calibration."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logit, y)
    return {"calibration_intercept": float(model.intercept_[0]),
            "calibration_slope": float(model.coef_[0, 0])}


def probability_metrics(y: Sequence[int], p: Sequence[float], n_bins: int = 10) -> dict[str, Any]:
    """Everything needed to judge a probability, not just a ranking."""
    out = rank_metrics(y, p)
    out.update(calibration_slope_intercept(y, p))
    ece = expected_calibration_error(y, p, n_bins=n_bins)
    out["ece"] = ece["ece"]
    out["max_bin_gap"] = ece["max_bin_gap"]
    out["_bins"] = ece["bins"]
    return out


def reliability_curve(y: Sequence[int], p: Sequence[float], n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs observed default rate per equal-frequency bin."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    order = np.argsort(p)
    bins = np.array_split(np.arange(len(p))[order], n_bins)
    rows = []
    for i, b in enumerate(bins):
        if len(b) == 0:
            continue
        rows.append({"bin": i, "n": int(len(b)),
                     "mean_predicted": float(p[b].mean()),
                     "observed": float(y[b].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Uncertainty
# --------------------------------------------------------------------------------------
def bootstrap_ci(
    y: Sequence[int],
    p: Sequence[float],
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]],
    *,
    n_boot: int = config.N_BOOTSTRAP,
    seed: int = config.SEED,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Stratified percentile bootstrap CI for each metric.

    Stratification keeps the default rate fixed in every replicate, so the interval reflects
    sampling variation of the metric rather than variation in prevalence.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)

    values: dict[str, list[float]] = {name: [] for name in metric_fns}
    for _ in range(n_boot):
        take_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        take_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        idx = np.concatenate([take_pos, take_neg])
        for name, fn in metric_fns.items():
            try:
                values[name].append(float(fn(y[idx], p[idx])))
            except Exception:  # degenerate replicate (single class)
                continue

    point = {name: float(fn(y, p)) for name, fn in metric_fns.items()}
    out = {}
    for name, vals in values.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 10:
            out[name] = {"point": point[name], "ci_low": None, "ci_high": None,
                         "n_boot_effective": int(arr.size)}
            continue
        out[name] = {
            "point": point[name],
            "ci_low": float(np.quantile(arr, alpha / 2)),
            "ci_high": float(np.quantile(arr, 1 - alpha / 2)),
            "n_boot_effective": int(arr.size),
        }
    return out


#: Metrics carried through the bootstrap. The calibration slope/intercept is reported as a
#: point estimate next to these: refitting a logistic regression 1,000 times per table would
#: dominate the runtime for a quantity whose uncertainty is already visible through Brier/ECE.
DEFAULT_BOOTSTRAP_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "roc_auc": lambda y, p: roc_auc_score(y, p),
    "pr_auc": lambda y, p: average_precision_score(y, p),
    "brier": lambda y, p: brier_score_loss(y, p),
    "log_loss": lambda y, p: log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]),
    "ece": lambda y, p: expected_calibration_error(y, p)["ece"],
}


# --------------------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------------------
class _Calibrator:
    """Probability calibrator fitted on validation data only."""

    name = "none"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "_Calibrator":  # pragma: no cover - interface
        raise NotImplementedError

    def transform(self, p: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"method": self.name}


class IdentityCalibrator(_Calibrator):
    name = "none"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.clip(np.asarray(p, dtype=float), 0, 1)

    def describe(self):
        return {"method": "none", "note": "Raw model probabilities, no post-hoc calibration."}


class PlattCalibrator(_Calibrator):
    """Sigmoid (Platt) scaling: logistic regression on the log-odds of the model score."""

    name = "platt"

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression

        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        self.model_ = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        self.model_.fit(np.log(p / (1 - p)).reshape(-1, 1), np.asarray(y, dtype=int))
        return self

    def transform(self, p):
        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        return self.model_.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]

    def describe(self):
        return {"method": "platt",
                "intercept": float(self.model_.intercept_[0]),
                "slope": float(self.model_.coef_[0, 0]),
                "note": "Fitted on the validation split; must be refit per deployment vintage."}


class IsotonicCalibrator(_Calibrator):
    """Isotonic regression: flexible but data-hungry; needs a large validation split."""

    name = "isotonic"

    def fit(self, p, y):
        from sklearn.isotonic import IsotonicRegression

        self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self.model_.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def transform(self, p):
        return np.clip(self.model_.predict(np.asarray(p, dtype=float)), 0.0, 1.0)

    def describe(self):
        return {"method": "isotonic",
                "n_validation_rows": int(len(self.model_.X_thresholds_)),
                "note": "Fitted on the validation split; step function, can overfit small "
                        "validation sets."}


def fit_calibrator(method: str, p: np.ndarray, y: np.ndarray) -> _Calibrator:
    if method == "none":
        return IdentityCalibrator().fit(p, y)
    if method == "platt":
        return PlattCalibrator().fit(p, y)
    if method == "isotonic":
        return IsotonicCalibrator().fit(p, y)
    raise ValueError(f"Unknown calibration method '{method}'")


# --------------------------------------------------------------------------------------
# Confusion matrix and cost
# --------------------------------------------------------------------------------------
def confusion_at(y: Sequence[int], p: Sequence[float], threshold: float) -> dict[str, Any]:
    """Confusion counts and derived rates at a fixed threshold."""
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(p, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y)),
        "flag_rate": float(pred.mean()),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall_tpr": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "npv": float(tn / (tn + fn)) if (tn + fn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
    }


def unit_cost_per_1000(
    y: Sequence[int], p: Sequence[float], threshold: float, ratio: int
) -> dict[str, float]:
    """Expected cost per 1,000 applicants with C_FN = 1 and C_FP = 1 / ``ratio``.

    The unit-cost view is scale-free: ``ratio`` is the number of false alarms a lender is
    willing to accept to avoid one missed default.
    """
    cm = confusion_at(y, p, threshold)
    n = cm["n"]
    c_fn, c_fp = 1.0, 1.0 / ratio
    total = cm["fn"] * c_fn + cm["fp"] * c_fp
    return {
        "ratio": ratio,
        "threshold": float(threshold),
        "cost_per_1000": float(1000 * total / n),
        "cost_fn_component_per_1000": float(1000 * cm["fn"] * c_fn / n),
        "cost_fp_component_per_1000": float(1000 * cm["fp"] * c_fp / n),
        "flag_rate": cm["flag_rate"],
        "recall": cm["recall_tpr"],
        "precision": cm["precision"],
        "fpr": cm["fpr"],
    }


def exposure_cost_per_1000(
    y: Sequence[int],
    p: Sequence[float],
    threshold: float,
    exposure: Sequence[float],
    *,
    lgd: float = config.EXPOSURE_COST_ASSUMPTIONS["LGD"],
    review_cost: float = config.EXPOSURE_COST_ASSUMPTIONS["review_cost"],
    margin: float = config.EXPOSURE_COST_ASSUMPTIONS["margin_forgone_on_false_alarm"],
) -> dict[str, float]:
    """Expected cost per 1,000 applicants weighted by exposure (loan_amount as EAD proxy).

    Missed default: ``LGD * EAD`` (expected loss). False alarm: a manual review plus the margin
    forgone on a good application that is declined or delayed.  Both assumptions are stated in
    ``config.EXPOSURE_COST_ASSUMPTIONS`` so a reviewer can replace them.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    ead = np.asarray(exposure, dtype=float)
    pred = (p >= threshold).astype(int)
    fn_mask = (y == 1) & (pred == 0)
    fp_mask = (y == 0) & (pred == 1)
    loss_fn = float(np.sum(lgd * ead[fn_mask]))
    loss_fp = float(np.sum(review_cost + margin * ead[fp_mask]))
    n = len(y)
    return {
        "threshold": float(threshold),
        "lgd": lgd,
        "expected_loss_fn": loss_fn,
        "cost_fp": loss_fp,
        "total_cost": loss_fn + loss_fp,
        "cost_per_1000": float(1000 * (loss_fn + loss_fp) / n),
        "mean_ead_defaults": float(ead[y == 1].mean()) if (y == 1).any() else 0.0,
    }


def threshold_grid(p: Sequence[float], n_grid: int = 400) -> np.ndarray:
    """Candidate thresholds on the empirical quantiles of the score distribution."""
    p = np.asarray(p, dtype=float)
    quantiles = np.linspace(0.001, 0.999, n_grid)
    thresholds = np.unique(np.quantile(p, quantiles))
    return thresholds[(thresholds > 0) & (thresholds < 1)]


def scan_thresholds(
    y: Sequence[int],
    p: Sequence[float],
    ratios: Sequence[int] = config.COST_RATIOS,
    n_grid: int = 400,
    exposure: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Cost/flag-rate/recall surface over thresholds for every FN:FP ratio."""
    thresholds = threshold_grid(p, n_grid=n_grid)
    rows = []
    for t in thresholds:
        cm = confusion_at(y, p, t)
        row = {"threshold": float(t), "flag_rate": cm["flag_rate"],
               "recall": cm["recall_tpr"], "precision": cm["precision"], "fpr": cm["fpr"]}
        for r in ratios:
            row[f"cost_per_1000_ratio_{r}"] = cm["fn"] * 1.0 * 1000 / cm["n"] + \
                cm["fp"] * (1.0 / r) * 1000 / cm["n"]
        if exposure is not None:
            row["cost_per_1000_exposure"] = exposure_cost_per_1000(y, p, t, exposure)["cost_per_1000"]
        rows.append(row)
    return pd.DataFrame(rows)


def select_threshold(
    y: Sequence[int],
    p: Sequence[float],
    ratio: int = config.PRIMARY_COST_RATIO,
    n_grid: int = 400,
    capacity: float | None = None,
    exposure: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Choose the operating threshold on validation data under an explicit policy.

    Policy 1 (default): minimise expected cost per applicant at the stated FN:FP ratio.
    Policy 2 (alternative): minimise expected cost subject to a review-capacity constraint.
    """
    table = scan_thresholds(y, p, ratios=[ratio], n_grid=n_grid, exposure=exposure)
    col = f"cost_per_1000_ratio_{ratio}"
    if capacity is not None:
        feasible = table[table["flag_rate"] <= capacity]
        if feasible.empty:
            feasible = table.nsmallest(5, col)
    else:
        feasible = table
    best = feasible.loc[feasible[col].idxmin()]
    return {
        "ratio": ratio,
        "capacity": capacity,
        "threshold": float(best["threshold"]),
        "cost_per_1000": float(best[col]),
        "flag_rate": float(best["flag_rate"]),
        "recall": float(best["recall"]),
        "precision": float(best["precision"]),
        "fpr": float(best["fpr"]),
        "policy": ("capacity-constrained expected-cost minimisation" if capacity is not None
                   else "expected-cost minimisation"),
        "cost_curve": table[["threshold", "flag_rate", "recall", "precision", "fpr", col]]
        .rename(columns={col: "cost_per_1000"}).to_dict(orient="records"),
    }


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------
def segment_table(
    frame: pd.DataFrame,
    y: Sequence[int],
    p: Sequence[float],
    by: str,
    threshold: float,
    min_n: int = 200,
) -> list[dict[str, Any]]:
    """Per-group performance/flag-rate table used for both business segments and fairness.

    Differences across groups are published as findings to investigate; they are not treated
    as automatic proof of unlawful discrimination, and neither is their absence.
    """
    data = pd.DataFrame({
        "group": frame[by].astype("object").fillna("__MISSING__").to_numpy(),
        "y": np.asarray(y, dtype=int),
        "p": np.asarray(p, dtype=float),
    })
    rows = []
    for group, sub in data.groupby("group"):
        row: dict[str, Any] = {
            "dimension": by,
            "group": str(group),
            "n": int(len(sub)),
            "n_positives": int(sub["y"].sum()),
            "prevalence": float(sub["y"].mean()),
            "mean_predicted": float(sub["p"].mean()),
            "calibration_in_the_large": float(sub["p"].mean() - sub["y"].mean()),
        }
        if sub["y"].nunique() == 2 and len(sub) >= min_n:
            row["roc_auc"] = float(roc_auc_score(sub["y"], sub["p"]))
            row["pr_auc"] = float(average_precision_score(sub["y"], sub["p"]))
        else:
            row["roc_auc"] = None
            row["pr_auc"] = None
        cm = confusion_at(sub["y"], sub["p"], threshold)
        row.update({
            "flag_rate": cm["flag_rate"],
            "tpr": cm["recall_tpr"],
            "fpr": cm["fpr"],
            "precision": cm["precision"],
            "below_min_group_size": bool(len(sub) < min_n),
        })
        rows.append(row)
    return sorted(rows, key=lambda r: -r["n"])


def roc_points(y: Sequence[int], p: Sequence[float]) -> pd.DataFrame:
    fpr, tpr, thr = roc_curve(np.asarray(y, dtype=int), np.asarray(p, dtype=float))
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})


def metric_bundle(y, p) -> dict[str, Any]:
    """Compact bundle used in result files: metrics + CIs."""
    metrics = probability_metrics(y, p)
    metrics.pop("_bins", None)
    ci = bootstrap_ci(y, p, DEFAULT_BOOTSTRAP_METRICS)
    return {"metrics": metrics, "ci95": ci}
