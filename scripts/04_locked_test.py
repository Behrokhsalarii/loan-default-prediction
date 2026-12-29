#!/usr/bin/env python
"""Step 04 - The single, locked evaluation of the test split.

The test split is opened exactly once, with the frozen pipeline, the frozen calibrator and the
frozen threshold from ``artifacts/``. Nothing is selected, tuned or calibrated here: this script
only measures. Every metric is reported with its denominator and a bootstrap CI, and the result
is compared against the validation estimate to surface (not hide) any degradation.

A marker file records how many times the test split has been evaluated, so that re-running the
script for report regeneration is visible in the audit trail.

Outputs
-------
results/04_locked_test.json
reports/figures/fig08_locked_test.png
reports/figures/fig09_test_diagnostics.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.artifacts import ScoringArtifact, utc_now  # noqa: E402
from loan_default.data import apply_repairs, build_cohorts, load_raw  # noqa: E402
from loan_default.evaluate import (  # noqa: E402
    DEFAULT_BOOTSTRAP_METRICS,
    bootstrap_ci,
    confusion_at,
    exposure_cost_per_1000,
    probability_metrics,
    reliability_curve,
    segment_table,
    unit_cost_per_1000,
)
from loan_default.fairness import subgroup_gap_summary  # noqa: E402
from loan_default.protocol import make_splits  # noqa: E402
from loan_default.utils import (  # noqa: E402
    PALETTE,
    environment_fingerprint,
    get_logger,
    json_dump,
    save_figure,
    setup_matplotlib,
    timed,
    utc_note,
)

logger = get_logger("locked_test")

MARKER = config.ARTIFACTS / "LOCKED_TEST_EVALUATIONS.json"


def register_test_evaluation() -> dict:
    """Count evaluations of the locked test split (audit trail, not a gate)."""
    from loan_default.utils import json_load

    record = {"evaluations": 0, "history": []}
    if MARKER.exists():
        record = json_load(MARKER)
        logger.warning(
            "The locked test split has already been evaluated %d time(s). Re-running is "
            "allowed for report regeneration only: no selection, tuning or threshold change may "
            "follow this evaluation.", record.get("evaluations", 0),
        )
    record["evaluations"] = int(record.get("evaluations", 0)) + 1
    record.setdefault("history", []).append({"evaluated_at_utc": utc_now()})
    json_dump(record, MARKER)
    return record


def size_bands(loan_amount: np.ndarray, edges: np.ndarray) -> pd.Categorical:
    labels = [f"size_q{i + 1}" for i in range(len(edges) - 1)]
    return pd.cut(loan_amount, bins=edges, labels=labels, include_lowest=True)


def score_bands(credit_score: np.ndarray) -> pd.Categorical:
    return pd.cut(
        credit_score,
        bins=list(config.CREDIT_SCORE_BINS),
        labels=list(config.CREDIT_SCORE_LABELS),
        include_lowest=True,
    )


# --------------------------------------------------------------------------------------
def plot_test_performance(y_test, p_test, y_val, p_val, threshold: float, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    ax = axes[0]
    fpr_t, tpr_t, _ = roc_curve(y_test, p_test)
    fpr_v, tpr_v, _ = roc_curve(y_val, p_val)
    ax.plot(fpr_t, tpr_t, color=PALETTE["secondary"], lw=1.8,
            label=f"test ROC-AUC = {probability_metrics(y_test, p_test)['roc_auc']:.4f}")
    ax.plot(fpr_v, tpr_v, color=PALETTE["primary"], lw=1.2, ls="--",
            label=f"validation ROC-AUC = {probability_metrics(y_val, p_val)['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], color=PALETTE["muted"], ls=":", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC (locked test, opened once)")
    ax.legend(fontsize=8)

    ax = axes[1]
    prec, rec, _ = precision_recall_curve(y_test, p_test)
    prevalence = float(np.mean(y_test))
    ap = probability_metrics(y_test, p_test)["pr_auc"]
    ax.plot(rec, prec, color=PALETTE["secondary"], lw=1.8, label=f"test PR-AUC = {ap:.4f}")
    ax.axhline(prevalence, color=PALETTE["muted"], ls=":", lw=1.2,
               label=f"prevalence baseline = {prevalence:.4f}")
    cm = confusion_at(y_test, p_test, threshold)
    ax.scatter([cm["recall_tpr"]], [cm["precision"]], s=55, color=PALETTE["accent"], zorder=5,
               label=f"frozen threshold {threshold:.4f}\n(recall {cm['recall_tpr']:.3f}, "
                     f"precision {cm['precision']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall (business-relevant at 16% prevalence)")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Locked-test performance: ranking, operating point and baselines on one page",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig08_locked_test", out_dir)


def plot_test_diagnostics(y_test, p_test, threshold: float, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    curve = reliability_curve(y_test, p_test, n_bins=10)
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["muted"], lw=1)
    ax.plot(curve["mean_predicted"], curve["observed"], marker="o", ms=4,
            color=PALETTE["secondary"])
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed default rate")
    metrics = probability_metrics(y_test, p_test)
    ax.set_title(f"Test reliability (Brier {metrics['brier']:.4f}, ECE {metrics['ece']:.4f}, "
                 f"slope {metrics['calibration_slope']:.3f})")

    ax = axes[1]
    bins = np.linspace(0, min(np.quantile(p_test, 0.999), 1.0), 45)
    ax.hist(p_test[y_test == 0], bins=bins, alpha=0.65, color=PALETTE["primary"],
            label="Non-defaults", density=True)
    ax.hist(p_test[y_test == 1], bins=bins, alpha=0.65, color=PALETTE["secondary"],
            label="Defaults", density=True)
    ax.axvline(threshold, color=PALETTE["accent"], ls="--", lw=1.4,
               label=f"frozen threshold {threshold:.4f}")
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Density")
    ax.set_title("Score separation by outcome (test)")
    ax.legend(fontsize=8)

    fig.suptitle("Locked-test diagnostics: are the probabilities usable, and do they separate?",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig09_test_diagnostics", out_dir)


# --------------------------------------------------------------------------------------
def main() -> None:
    artifact = ScoringArtifact.load()
    threshold = artifact.threshold
    logger.info("Loaded artifact: %s, threshold=%.6f, ratio=%d:1",
                artifact.metadata.get("model_family"), threshold, artifact.cost_ratio)

    raw, contract = load_raw()
    repaired, _ = apply_repairs(raw)
    cohorts = build_cohorts(repaired)
    primary = cohorts[config.PRIMARY_COHORT_NAME].frame

    if artifact.metadata.get("data_sha256") != contract.sha256:
        raise ValueError("Artifact was trained on a different data file (SHA-256 mismatch).")
    if artifact.feature_schema != list(config.PRIMARY_FEATURES):
        raise ValueError("Artifact feature schema does not match the frozen feature policy.")

    evaluation_record = register_test_evaluation()

    splits = make_splits(primary)
    y = primary[config.TARGET].to_numpy()
    test_idx = splits.test

    X_test = primary[artifact.feature_schema].iloc[test_idx]
    y_test = y[test_idx]
    exposure_test = primary["loan_amount"].to_numpy(dtype=float)[test_idx]

    # ---------------------------------------------------------------- score the locked test
    with timed("score locked test", logger):
        p_test = artifact.predict_proba(X_test)          # the ONLY call on test data
        decisions = artifact.decide(X_test)

    metrics = probability_metrics(y_test, p_test)
    metrics.pop("_bins", None)
    ci = bootstrap_ci(y_test, p_test, DEFAULT_BOOTSTRAP_METRICS)

    cm_frozen = confusion_at(y_test, p_test, threshold)
    cm_05 = confusion_at(y_test, p_test, 0.5)

    cost_grid = [unit_cost_per_1000(y_test, p_test, threshold, ratio) for ratio in config.COST_RATIOS]
    exposure_cost = exposure_cost_per_1000(y_test, p_test, threshold, exposure_test)
    exposure_cost_05 = exposure_cost_per_1000(y_test, p_test, 0.5, exposure_test)
    exposure_cost_grid = [
        dict(ratio=ratio,
             **exposure_cost_per_1000(y_test, p_test, threshold, exposure_test,
                                      lgd=lgd))
        for ratio, lgd in ((config.PRIMARY_COST_RATIO, 0.25),)
    ]

    # ---------------------------------------------------------------- segments
    segment_frame = primary.iloc[test_idx].copy()
    amount_edges = np.quantile(primary["loan_amount"].iloc[splits.train],
                               [0, 0.25, 0.5, 0.75, 1.0])
    segment_frame["loan_size_band"] = size_bands(segment_frame["loan_amount"].to_numpy(), amount_edges)
    segment_frame["credit_score_band"] = score_bands(segment_frame["Credit_Score"].to_numpy())

    segments: dict[str, list[dict]] = {}
    for dimension in ("credit_type", "loan_type", "loan_purpose", "loan_size_band",
                      "credit_score_band", "Region", "Gender", "age"):
        segments[dimension] = segment_table(
            segment_frame, y_test, p_test, by=dimension, threshold=threshold,
            min_n=config.FAIRNESS["min_group_size"],
        )

    # Validation-vs-test comparison (surfaced, never tuned on).
    from loan_default.utils import json_load

    train_results = json_load(config.RESULTS / "03_train.json")
    val_metrics = train_results["validation"]["metrics"]
    comparison_rows = []
    for metric in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "calibration_slope"):
        val = val_metrics[metric]
        test = metrics[metric]
        ci_row = ci.get(metric, {})
        comparison_rows.append({
            "metric": metric,
            "validation": val,
            "test": test,
            "delta_test_minus_validation": test - val,
            "test_ci_low": ci_row.get("ci_low"),
            "test_ci_high": ci_row.get("ci_high"),
            "delta_within_test_ci": (
                None if ci_row.get("ci_low") is None
                else bool(ci_row["ci_low"] <= val <= ci_row["ci_high"])
            ),
        })

    # Validation scores are recomputed only to draw the overlay curve; they are not used for
    # any decision here.
    p_val = artifact.predict_proba(primary[artifact.feature_schema].iloc[splits.validation])
    y_val = y[splits.validation]
    fig8 = plot_test_performance(y_test, p_test, y_val, p_val, threshold, config.FIGURES)
    fig9 = plot_test_diagnostics(y_test, p_test, threshold, config.FIGURES)

    results = {
        "step": "04_locked_test",
        "generated_at_utc": utc_note(),
        "environment": environment_fingerprint(),
        "evaluation_record": evaluation_record,
        "artifact": {
            "file": str((config.ARTIFACTS / "loan_default_scorer_v1.joblib").relative_to(config.ROOT)),
            "sha256": artifact.metadata.get("artifact_sha256"),
            "model_family": artifact.metadata.get("model_family"),
            "model_params": artifact.metadata.get("model_params"),
            "calibration": artifact.calibrator.describe(),
            "frozen_threshold": threshold,
            "cost_ratio": artifact.cost_ratio,
        },
        "cohort": {
            "name": config.PRIMARY_COHORT_NAME,
            "n": int(len(y_test)),
            "n_defaults": int(y_test.sum()),
            "prevalence": float(y_test.mean()),
        },
        "split": splits.as_dict(y),
        "metrics": metrics,
        "ci95": ci,
        "confusion_at_frozen_threshold": cm_frozen,
        "confusion_at_0_5": cm_05,
        "cost_grid_at_frozen_threshold": cost_grid,
        "exposure_weighted_cost": {
            "at_frozen_threshold": exposure_cost,
            "at_0_5": exposure_cost_05,
            "lgd_sensitivity": exposure_cost_grid,
            "assumptions": config.EXPOSURE_COST_ASSUMPTIONS,
        },
        "decision_output_check": {
            "n_referred": int((decisions["decision"] == "refer_for_review").sum()),
            "refer_rate": float((decisions["decision"] == "refer_for_review").mean()),
            "n_approved": int((decisions["decision"] == "approve").sum()),
        },
        "segments": segments,
        "validation_vs_test": comparison_rows,
        "fairness_gap_summary_on_test": subgroup_gap_summary(
            {"Gender": segments["Gender"], "age": segments["age"]}, metric="fpr"
        ),
        "figures": [str(f.relative_to(config.ROOT)) for f in (fig8, fig9)],
        "notes": [
            "The test split was scored exactly once with the frozen artifact; no selection, "
            "tuning, calibration or threshold change happened after this evaluation.",
            "Segment tables are published with their denominators; groups below "
            f"{config.FAIRNESS['min_group_size']} rows are flagged, not removed.",
        ],
    }
    json_dump(results, config.RESULTS / "04_locked_test.json")
    logger.info("Locked test: n=%d, prevalence=%.4f | ROC-AUC=%.4f [%.4f, %.4f] | PR-AUC=%.4f "
                "[%.4f, %.4f] | Brier=%.4f | ECE=%.4f",
                len(y_test), float(y_test.mean()), metrics["roc_auc"],
                ci["roc_auc"]["ci_low"], ci["roc_auc"]["ci_high"], metrics["pr_auc"],
                ci["pr_auc"]["ci_low"], ci["pr_auc"]["ci_high"], metrics["brier"], metrics["ece"])
    logger.info("At frozen threshold %.4f: recall=%.3f, precision=%.3f, FPR=%.3f, flag rate=%.3f",
                threshold, cm_frozen["recall_tpr"], cm_frozen["precision"], cm_frozen["fpr"],
                cm_frozen["flag_rate"])
    logger.info("Wrote %s", config.RESULTS / "04_locked_test.json")


if __name__ == "__main__":
    main()
