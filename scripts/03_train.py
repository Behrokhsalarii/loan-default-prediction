#!/usr/bin/env python
"""Step 03 - Imbalance axis, nested tuning, model selection, calibration, threshold policy.

Experiments covered: E7 (imbalance-policy comparison under one protocol), E8 (model comparison
with nested tuning and the one-standard-error tie-break), E9 (calibration study), E10 (threshold
and cost study).

The test split is **not** touched. Everything here is train/validation only:

* inner CV lives inside the training split (tuning);
* the validation split chooses the calibration method and the operating threshold;
* the frozen pipeline, calibrator and threshold are written to a single artifact.

Outputs
-------
artifacts/loan_default_scorer_v1.joblib
artifacts/training_summary.json
results/03_train.json
reports/figures/fig05_model_comparison.png
reports/figures/fig06_calibration.png
reports/figures/fig07_threshold_cost.png
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.artifacts import ScoringArtifact, artifact_hash, frame_hash, utc_now  # noqa: E402
from loan_default.data import apply_repairs, build_cohorts, load_raw  # noqa: E402
from loan_default.evaluate import (  # noqa: E402
    DEFAULT_BOOTSTRAP_METRICS,
    bootstrap_ci,
    confusion_at,
    expected_calibration_error,
    exposure_cost_per_1000,
    fit_calibrator,
    probability_metrics,
    reliability_curve,
    scan_thresholds,
    select_threshold,
    unit_cost_per_1000,
)
from loan_default.features import split_numeric_categorical  # noqa: E402
from loan_default.models import (  # noqa: E402
    COMPARISON_MODELS,
    IMBALANCE_EXPERIMENT_MODELS,
    MODEL_SPECS,
    make_estimator,
    make_resampler,
    positive_weight_note,
)
from loan_default.preprocess import build_pipeline  # noqa: E402
from loan_default.protocol import REFERENCE_MODEL, make_splits  # noqa: E402
from loan_default.stats import delong_test, interpret_difference  # noqa: E402
from loan_default.tuning import (  # noqa: E402
    describe_trials,
    one_standard_error_choice,
    run_grid_search,
)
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

logger = get_logger("train")

#: Fixed reference configurations for the imbalance experiment, so that only the policy varies.
IMBALANCE_REFERENCE_PARAMS = {
    "logistic_regression": {"clf__C": 1.0},
    "lightgbm": REFERENCE_MODEL["params"],
}

#: Documented complexity ranking used by the one-standard-error rule at model-family level
#: (fewer/looser assumptions and easier explanation = simpler).
FAMILY_COMPLEXITY = {
    "prevalence_baseline": 0,
    "logistic_regression": 1,
    "lightgbm": 2,
    "xgboost": 2,
    "random_forest": 3,
}


# --------------------------------------------------------------------------------------
def cross_fitted_calibration(
    p: np.ndarray, y: np.ndarray, method: str, n_splits: int = 5, seed: int = config.SEED
) -> np.ndarray:
    """Out-of-fold calibrated probabilities on the validation split.

    Fitting a calibrator on the same rows used to judge it is optimistic. Cross-fitting inside
    the validation split gives an honest estimate for the *method choice*; the deployed
    calibrator is then refit on the whole validation split (never on test).
    """
    out = np.zeros_like(p, dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, apply_idx in skf.split(p.reshape(-1, 1), y):
        calibrator = fit_calibrator(method, p[fit_idx], y[fit_idx])
        out[apply_idx] = calibrator.transform(p[apply_idx])
    return out


def build_family_pipeline(family: str, params: dict | None, policy: str, frame: pd.DataFrame):
    numeric, categorical = split_numeric_categorical(config.PRIMARY_FEATURES, frame)
    estimator = make_estimator(family, policy=policy, params=params)
    return build_pipeline(
        estimator, numeric, categorical,
        scale=MODEL_SPECS[family].scale,
        resampler=make_resampler(policy),
    )


# --------------------------------------------------------------------------------------
# E7 - imbalance policy under one protocol
# --------------------------------------------------------------------------------------
def imbalance_experiment(X_train, y_train, X_val, y_val) -> dict:
    rows = []
    for family in IMBALANCE_EXPERIMENT_MODELS:
        params = IMBALANCE_REFERENCE_PARAMS[family]
        for policy in config.IMBALANCE_POLICIES:
            pipeline = build_family_pipeline(family, params, policy, X_train)
            with timed(f"imbalance {family}/{policy}", logger):
                pipeline.fit(X_train, y_train)
            p_val = pipeline.predict_proba(X_val)[:, 1]

            raw = probability_metrics(y_val, p_val)
            raw.pop("_bins", None)
            calibrated = cross_fitted_calibration(p_val, y_val, "platt")
            cal = probability_metrics(y_val, calibrated)
            cal.pop("_bins", None)

            row = {
                "family": family,
                "policy": policy,
                "policy_description": positive_weight_note(policy, family),
                "params": params,
                "validation_pr_auc_uncalibrated": raw["pr_auc"],
                "validation_roc_auc_uncalibrated": raw["roc_auc"],
                "validation_brier_uncalibrated": raw["brier"],
                "validation_ece_uncalibrated": raw["ece"],
                "validation_mean_predicted_uncalibrated": raw["mean_predicted_probability"],
                "validation_pr_auc_calibrated": cal["pr_auc"],
                "validation_brier_calibrated": cal["brier"],
                "validation_ece_calibrated": cal["ece"],
                "validation_calibration_slope_calibrated": cal["calibration_slope"],
                "prevalence_validation": float(np.mean(y_val)),
            }
            rows.append(row)
            logger.info(
                "imbalance %-20s %-12s val PR-AUC=%.4f Brier(raw)=%.4f Brier(cal)=%.4f",
                family, policy, raw["pr_auc"], raw["brier"], cal["brier"],
            )

    # Winner per family: highest uncalibrated validation PR-AUC (ranking is unaffected by
    # monotone calibration, so ranking quality is judged before calibration).
    winners = {}
    for family in IMBALANCE_EXPERIMENT_MODELS:
        candidates = [r for r in rows if r["family"] == family]
        best = max(candidates, key=lambda r: r["validation_pr_auc_uncalibrated"])
        winners[family] = best["policy"]

    overall = {}
    for policy in config.IMBALANCE_POLICIES:
        scores = [r["validation_pr_auc_uncalibrated"] for r in rows if r["policy"] == policy]
        overall[policy] = float(np.mean(scores))
    best_overall = max(overall, key=overall.get)

    return {
        "experiment": "E7_imbalance_policy",
        "rows": rows,
        "winner_per_family": winners,
        "mean_pr_auc_by_policy": overall,
        "policy_used_for_model_comparison": best_overall,
        "decision_rule": (
            "Ranking quality (validation PR-AUC) is judged before calibration, because a "
            "monotone calibration map cannot change the ranking. Ties in expected cost are "
            "broken toward the policy that leaves probabilities least distorted, i.e. "
            "'none' before 'class_weight' before 'smote'."
        ),
        "note": (
            "SMOTE is applied to the preprocessed training matrix inside the pipeline: "
            "nominal variables are one-hot encoded first, so synthetic rows never interpolate "
            "arbitrary integer category codes (a defect of the original notebook)."
        ),
    }


# --------------------------------------------------------------------------------------
# E8 - model comparison with nested tuning
# --------------------------------------------------------------------------------------
def model_comparison(X_train, y_train, X_val, y_val, policy: str) -> dict:
    results = []

    # Prevalence baseline (no tuning).
    baseline_pipe = build_family_pipeline("prevalence_baseline", {}, "none", X_train)
    baseline_pipe.fit(X_train, y_train)
    p_base = baseline_pipe.predict_proba(X_val)[:, 1]
    base_metrics = probability_metrics(y_val, p_base)
    base_metrics.pop("_bins", None)
    results.append({
        "family": "prevalence_baseline",
        "params": {},
        "tuning": {"trials": [], "n_trials": 0, "note": "no tuning grid (constant predictor)"},
        "tie_break": {"tied": False, "reason": "fixed configuration"},
        "validation": base_metrics,
        "validation_ci95": bootstrap_ci(y_val, p_base, DEFAULT_BOOTSTRAP_METRICS),
        "pipeline": baseline_pipe,
        "p_val": p_base,
    })

    for family in COMPARISON_MODELS:
        if family == "prevalence_baseline":
            continue
        spec = MODEL_SPECS[family]
        with timed(f"tuning {family}", logger):
            best_estimator, summary = run_grid_search(
                lambda: build_family_pipeline(family, {}, policy, X_train),
                X_train, y_train, spec.grid, scoring=config.CV["scoring"],
            )
        for line in describe_trials(summary["trials"]):
            logger.info(line)

        tie = one_standard_error_choice(
            summary["trials"], spec.complexity,
            best_score=summary["best_score"], best_std=summary["best_score_std"],
        )
        # Refit with the tie-broken parameters (not necessarily the argmax).
        final_pipe = build_family_pipeline(family, tie["params"], policy, X_train)
        with timed(f"final fit {family}", logger):
            final_pipe.fit(X_train, y_train)
        p_val = final_pipe.predict_proba(X_val)[:, 1]
        metrics = probability_metrics(y_val, p_val)
        metrics.pop("_bins", None)

        results.append({
            "family": family,
            "params": tie["params"],
            "imbalance_policy": policy,
            "scale": spec.scale,
            "complexity_rank": FAMILY_COMPLEXITY.get(family),
            "tuning": {
                "n_trials": summary["n_trials"],
                "trials": summary["trials"],
                "best_params_argmax": summary["best_params"],
                "best_score_argmax": summary["best_score"],
                "best_score_std": summary["best_score_std"],
                "scoring": summary["scoring"],
            },
            "tie_break": tie,
            "validation": metrics,
            "validation_ci95": bootstrap_ci(y_val, p_val, DEFAULT_BOOTSTRAP_METRICS),
            "pipeline": final_pipe,
            "p_val": p_val,
        })

    return {"experiment": "E8_model_comparison", "models": results}


def select_model(models: list[dict]) -> dict:
    """Select on validation PR-AUC with a documented one-standard-error tie-break.

    The selection metric is PR-AUC (threshold-free, sensitive to the minority class). When the
    bootstrap standard error of the best model's PR-AUC overlaps a simpler family's point
    estimate, the simpler family wins - a model-risk preference for explainability and
    monitoring simplicity over a statistically indistinguishable gain.
    """
    scored = [m for m in models if m["family"] != "prevalence_baseline"]
    best = max(scored, key=lambda m: m["validation"]["pr_auc"])
    se = best["validation_ci95"]["pr_auc"]
    se_width = (se["ci_high"] - se["ci_low"]) / 3.92 if se["ci_low"] is not None else 0.0

    tied = [m for m in scored
            if m["validation"]["pr_auc"] >= best["validation"]["pr_auc"] - se_width]
    chosen = min(tied, key=lambda m: (FAMILY_COMPLEXITY.get(m["family"], 9),
                                      -m["validation"]["pr_auc"]))
    return {
        "selected_family": chosen["family"],
        "selected_params": chosen["params"],
        "selection_metric": "validation PR-AUC (average precision)",
        "best_family_by_pr_auc": best["family"],
        "best_pr_auc": best["validation"]["pr_auc"],
        "pr_auc_standard_error": se_width,
        "one_se_threshold": best["validation"]["pr_auc"] - se_width,
        "families_tied_within_one_se": [m["family"] for m in tied],
        "tie_break_applied": chosen["family"] != best["family"],
        "rationale": (
            f"{len(tied)} family/families are within one bootstrap standard error "
            f"({se_width:.4f}) of the best validation PR-AUC ({best['validation']['pr_auc']:.4f}). "
            f"The simplest tied family was selected: {chosen['family']} "
            f"(complexity rank {FAMILY_COMPLEXITY.get(chosen['family'])}, "
            f"PR-AUC {chosen['validation']['pr_auc']:.4f})."
        ),
        "prevalence_baseline_pr_auc": next(
            m["validation"]["pr_auc"] for m in models if m["family"] == "prevalence_baseline"
        ),
        "lift_over_prevalence_baseline": chosen["validation"]["pr_auc"] - next(
            m["validation"]["pr_auc"] for m in models if m["family"] == "prevalence_baseline"
        ),
    }


# --------------------------------------------------------------------------------------
# E9 - calibration study
# --------------------------------------------------------------------------------------
def calibration_study(p_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Compare no-calibration, Platt and isotonic by honest cross-fitting inside validation."""
    rows = []
    for method in config.CALIBRATION_METHODS:
        p_cal = (p_val if method == "none"
                 else cross_fitted_calibration(p_val, y_val, method))
        metrics = probability_metrics(y_val, p_cal)
        metrics.pop("_bins", None)
        rows.append({"method": method, **metrics})

    best = min(rows, key=lambda r: (r["brier"], r["ece"]))
    return {
        "experiment": "E9_calibration",
        "rows": rows,
        "selected_method": best["method"],
        "selection_rule": (
            "Lowest cross-fitted Brier score on the validation split (tie-break by ECE). "
            "Calibration is judged out-of-fold inside validation so that the comparison is not "
            "flattered by fitting and evaluating the calibrator on the same rows."
        ),
    }


# --------------------------------------------------------------------------------------
# E10 - thresholds and costs
# --------------------------------------------------------------------------------------
def threshold_study(y_val, p_val, exposure_val) -> dict:
    sensitivity = []
    for ratio in config.COST_RATIOS:
        selection = select_threshold(y_val, p_val, ratio=ratio)
        selection.pop("cost_curve", None)
        sensitivity.append(selection)

    primary = select_threshold(y_val, p_val, ratio=config.PRIMARY_COST_RATIO)
    capacity = select_threshold(y_val, p_val, ratio=config.PRIMARY_COST_RATIO,
                                capacity=config.REVIEW_CAPACITY)
    exposure_selection = select_threshold(y_val, p_val, ratio=config.PRIMARY_COST_RATIO,
                                          exposure=exposure_val)

    reference_05 = unit_cost_per_1000(y_val, p_val, 0.5, config.PRIMARY_COST_RATIO)
    chosen_units = unit_cost_per_1000(y_val, p_val, primary["threshold"], config.PRIMARY_COST_RATIO)
    chosen_exposure = exposure_cost_per_1000(y_val, p_val, primary["threshold"], exposure_val)
    exposure_at_05 = exposure_cost_per_1000(y_val, p_val, 0.5, exposure_val)

    curves = scan_thresholds(y_val, p_val, ratios=config.COST_RATIOS, exposure=exposure_val)

    return {
        "experiment": "E10_threshold_cost",
        "cost_assumptions": config.EXPOSURE_COST_ASSUMPTIONS,
        "threshold_policy": config.THRESHOLD_POLICY,
        "sensitivity_grid": sensitivity,
        "frozen_threshold": primary["threshold"],
        "frozen_policy_selection": {k: v for k, v in primary.items() if k != "cost_curve"},
        "capacity_constrained": {k: v for k, v in capacity.items() if k != "cost_curve"},
        "exposure_weighted_selection": {k: v for k, v in exposure_selection.items()
                                        if k != "cost_curve"},
        "at_0_5_reference": reference_05,
        "at_frozen_threshold": chosen_units,
        "exposure_at_frozen_threshold": chosen_exposure,
        "exposure_at_0_5_reference": exposure_at_05,
        "cost_reduction_vs_0_5_per_1000": reference_05["cost_per_1000"] - chosen_units["cost_per_1000"],
        "recall_gain_vs_0_5": chosen_units["recall"] - reference_05["recall"],
        "_curves": curves.to_dict(orient="records"),
    }


# --------------------------------------------------------------------------------------
# Seed stability
# --------------------------------------------------------------------------------------
def seed_stability(family: str, params: dict, policy: str, X_train, y_train, X_val, y_val) -> dict:
    scores = []
    for seed in config.SEED_STABILITY_SEEDS:
        pipeline = build_family_pipeline(family, {**params, "clf__random_state": seed}
                                         if family != "logistic_regression" else params,
                                         policy, X_train)
        pipeline.fit(X_train, y_train)
        p = pipeline.predict_proba(X_val)[:, 1]
        m = probability_metrics(y_val, p)
        scores.append({"seed": seed, "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                       "brier": m["brier"]})
    arr = {k: np.array([s[k] for s in scores]) for k in ("pr_auc", "roc_auc", "brier")}
    return {
        "family": family,
        "per_seed": scores,
        "pr_auc_mean": float(arr["pr_auc"].mean()),
        "pr_auc_std": float(arr["pr_auc"].std(ddof=1)),
        "roc_auc_mean": float(arr["roc_auc"].mean()),
        "roc_auc_std": float(arr["roc_auc"].std(ddof=1)),
        "brier_mean": float(arr["brier"].mean()),
        "brier_std": float(arr["brier"].std(ddof=1)),
        "note": (
            "Same split, same features, same hyper-parameters; only the estimator seed changes. "
            "The spread is the reference against which small ablation deltas should be judged: a "
            "delta smaller than this standard deviation is not evidence of a real improvement."
        ),
    }


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def plot_model_comparison(models: list[dict], selection: dict, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    families = [m["family"] for m in models]
    x = np.arange(len(families))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    for ax, metric, title in ((axes[0], "pr_auc", "PR-AUC / average precision (validation)"),
                              (axes[1], "roc_auc", "ROC-AUC (validation)")):
        points = [m["validation"][metric] for m in models]
        lows = [m["validation"][metric] - (m["validation_ci95"][metric]["ci_low"] or 0)
                for m in models]
        highs = [(m["validation_ci95"][metric]["ci_high"] or 0) - m["validation"][metric]
                 for m in models]
        colors = [PALETTE["secondary"] if fam == selection["selected_family"]
                  else PALETTE["primary"] for fam in families]
        ax.bar(x, points, yerr=[lows, highs], capsize=3, color=colors, alpha=0.9)
        for xi, v in zip(x, points):
            ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x, families, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)

    axes[0].axhline(next(m["validation"]["prevalence"] for m in models
                         if m["family"] == "prevalence_baseline"),
                    color=PALETTE["muted"], ls=":", lw=1.2, label="prevalence baseline")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"Model comparison with bootstrap 95% CIs - selected: {selection['selected_family']} "
        f"(red bar). Test set not used.", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig05_model_comparison", out_dir)


def plot_calibration(p_val, y_val, calibration: dict, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["muted"], lw=1, label="perfect calibration")
    for method, colour in zip(config.CALIBRATION_METHODS,
                              (PALETTE["secondary"], PALETTE["primary"], PALETTE["accent"])):
        p_cal = p_val if method == "none" else cross_fitted_calibration(p_val, y_val, method)
        curve = reliability_curve(y_val, p_cal, n_bins=10)
        row = next(r for r in calibration["rows"] if r["method"] == method)
        ax.plot(curve["mean_predicted"], curve["observed"], marker="o", ms=3.5, color=colour,
                label=f"{method} (Brier {row['brier']:.4f}, ECE {row['ece']:.4f})")
    ax.set_xlabel("Mean predicted probability (bin)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability curves (cross-fitted inside validation)")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    methods = [r["method"] for r in calibration["rows"]]
    x = np.arange(len(methods))
    ax.bar(x - 0.2, [r["brier"] for r in calibration["rows"]], width=0.4,
           color=PALETTE["primary"], label="Brier score")
    ax.bar(x + 0.2, [r["ece"] for r in calibration["rows"]], width=0.4,
           color=PALETTE["warning"], label="ECE")
    for xi, r in enumerate(calibration["rows"]):
        ax.text(xi - 0.2, r["brier"] + 0.002, f"{r['brier']:.4f}", ha="center", fontsize=8)
        ax.text(xi + 0.2, r["ece"] + 0.002, f"{r['ece']:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x, methods)
    ax.set_title(f"Probability quality by calibrator (selected: {calibration['selected_method']})")
    ax.legend(fontsize=8)

    fig.suptitle("Calibration study (E9): ranking is not enough - probabilities must be usable",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig06_calibration", out_dir)


def plot_threshold_cost(threshold_study_result: dict, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    curves = pd.DataFrame(threshold_study_result["_curves"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    ax = axes[0]
    for i, ratio in enumerate(config.COST_RATIOS):
        ax.plot(curves["threshold"], curves[f"cost_per_1000_ratio_{ratio}"],
                label=f"FN:FP = {ratio}:1", color=plt.cm.viridis(i / len(config.COST_RATIOS)))
    frozen = threshold_study_result["frozen_threshold"]
    ax.axvline(frozen, color=PALETTE["secondary"], ls="--", lw=1.3)
    ax.annotate(f"frozen threshold {frozen:.4f}", xy=(frozen, ax.get_ylim()[1] * 0.85),
                xytext=(8, 0), textcoords="offset points", color=PALETTE["secondary"], fontsize=8)
    ax.axvline(0.5, color=PALETTE["muted"], ls=":", lw=1.2)
    ax.annotate("default 0.5 (not a policy)", xy=(0.5, ax.get_ylim()[1] * 0.6),
                xytext=(-70, 0), textcoords="offset points", color=PALETTE["muted"], fontsize=8)
    ax.set_xlabel("Decision threshold on the calibrated probability")
    ax.set_ylabel("Expected cost per 1,000 applicants (unit costs)")
    ax.set_title("Cost curves by cost ratio (validation)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(curves["threshold"], curves["recall"], label="Recall (TPR)", color=PALETTE["primary"])
    ax.plot(curves["threshold"], curves["precision"], label="Precision", color=PALETTE["accent"])
    ax.plot(curves["threshold"], curves["flag_rate"], label="Flag rate", color=PALETTE["warning"])
    ax.plot(curves["threshold"], curves["fpr"], label="FPR", color=PALETTE["secondary"])
    ax.axvline(frozen, color=PALETTE["secondary"], ls="--", lw=1.3)
    ax.axhline(config.REVIEW_CAPACITY, color=PALETTE["muted"], ls=":", lw=1.2,
               label=f"review capacity {config.REVIEW_CAPACITY:.0%}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Rate")
    ax.set_title("Operating characteristics vs threshold")
    ax.legend(fontsize=8)

    fig.suptitle("Threshold as a business policy (E10): the cut-off is chosen on validation "
                 "cost, then frozen", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig07_threshold_cost", out_dir)


# --------------------------------------------------------------------------------------
def main() -> None:
    raw, contract = load_raw()
    repaired, repair_log = apply_repairs(raw)
    cohorts = build_cohorts(repaired)
    primary = cohorts[config.PRIMARY_COHORT_NAME].frame

    features = list(config.PRIMARY_FEATURES)
    X = primary[features]
    y = primary[config.TARGET].to_numpy()
    exposure = primary["loan_amount"].to_numpy(dtype=float)

    splits = make_splits(primary)
    X_train, y_train = X.iloc[splits.train], y[splits.train]
    X_val, y_val = X.iloc[splits.validation], y[splits.validation]
    exposure_val = exposure[splits.validation]

    logger.info("Training cohort: n=%d, prevalence=%.4f, features=%d",
                len(primary), float(y.mean()), len(features))

    with timed("E7 imbalance experiment", logger):
        imbalance = imbalance_experiment(X_train, y_train, X_val, y_val)
    policy = imbalance["policy_used_for_model_comparison"]
    logger.info("Imbalance policy used for the model comparison: %s", policy)

    with timed("E8 model comparison", logger):
        comparison = model_comparison(X_train, y_train, X_val, y_val, policy)
    selection = select_model(comparison["models"])
    logger.info("Selected model: %s %s", selection["selected_family"], selection["selected_params"])
    logger.info(selection["rationale"])

    selected = next(m for m in comparison["models"]
                    if m["family"] == selection["selected_family"])

    # Significance of the gaps between families on the *same* validation rows (DeLong, 1988).
    delong_rows = []
    for model in comparison["models"]:
        if model["family"] in ("prevalence_baseline", selection["selected_family"]):
            continue
        test = delong_test(y_val, selected["p_val"], model["p_val"])
        delong_rows.append({
            "family_a": selection["selected_family"],
            "family_b": model["family"],
            **test,
            "interpretation": interpret_difference(test["difference"], test["p_value"]),
        })
        logger.info(
            "DeLong %s vs %s: dAUC=%+.4f (p=%s, SE=%s) -> %s",
            selection["selected_family"], model["family"], test["difference"],
            "n/a" if test["p_value"] is None else f"{test['p_value']:.3g}",
            "n/a" if test["std_error_difference"] is None else f"{test['std_error_difference']:.4f}",
            interpret_difference(test["difference"], test["p_value"]),
        )

    with timed("E9 calibration study", logger):
        calibration = calibration_study(selected["p_val"], y_val)
    calibrator = fit_calibrator(calibration["selected_method"], selected["p_val"], y_val)
    p_val_calibrated = calibrator.transform(selected["p_val"])
    logger.info("Calibration method: %s", calibration["selected_method"])

    with timed("E10 threshold/cost study", logger):
        thresholds = threshold_study(y_val, p_val_calibrated, exposure_val)
    logger.info("Frozen threshold: %.4f (ratio %d:1) -> recall %.3f, flag rate %.3f",
                thresholds["frozen_threshold"], config.PRIMARY_COST_RATIO,
                thresholds["at_frozen_threshold"]["recall"],
                thresholds["at_frozen_threshold"]["flag_rate"])

    with timed("seed stability", logger):
        stability = seed_stability(selection["selected_family"], selection["selected_params"],
                                   policy, X_train, y_train, X_val, y_val)
    logger.info("Seed stability: PR-AUC %.4f +/- %.4f", stability["pr_auc_mean"], stability["pr_auc_std"])

    # ---------------- persist the single artifact ----------------------------------
    artifact = ScoringArtifact(
        pipeline=selected["pipeline"],
        feature_schema=features,
        threshold=float(thresholds["frozen_threshold"]),
        cost_ratio=config.PRIMARY_COST_RATIO,
        calibrator=calibrator,
        metadata={
            "model_family": selection["selected_family"],
            "model_params": selection["selected_params"],
            "imbalance_policy": policy,
            "trained_on": "comprising complete-application cohort, training split only "
                          f"(n={len(X_train)})",
            "trained_at_utc": utc_now(),
            "tuning": selected["tuning"],
            "selection": selection,
            "calibration_method": calibration["selected_method"],
            "data_sha256": contract.sha256,
            "training_data_hash": frame_hash(primary.iloc[splits.train]),
            "cohort": config.PRIMARY_COHORT_NAME,
            "cohort_n": int(len(primary)),
            "cohort_prevalence": float(y.mean()),
            "split": splits.as_dict(y),
            "code_version": "1.0.0",
        },
    )
    artifact_path = artifact.save()
    artifact.metadata["artifact_sha256"] = artifact_hash(artifact_path)

    # Round-trip check on the artifact itself (validation probabilities must be reproduced).
    round_trip = np.abs(artifact.predict_proba(X_val) - p_val_calibrated).max()
    logger.info("Artifact round-trip max |delta| on validation: %.3e", round_trip)
    if round_trip > 1e-9:
        raise AssertionError("Artifact does not reproduce the validation probabilities.")

    validation_bundle = {
        "metrics": probability_metrics(y_val, p_val_calibrated),
        "ci95": bootstrap_ci(y_val, p_val_calibrated, DEFAULT_BOOTSTRAP_METRICS),
        "confusion_at_frozen_threshold": confusion_at(y_val, p_val_calibrated,
                                                     thresholds["frozen_threshold"]),
        "confusion_at_0_5": confusion_at(y_val, p_val_calibrated, 0.5),
        "n": int(len(y_val)),
        "prevalence": float(y_val.mean()),
    }
    validation_bundle["metrics"].pop("_bins", None)

    fig5 = plot_model_comparison(comparison["models"], selection, config.FIGURES)
    fig6 = plot_calibration(selected["p_val"], y_val, calibration, config.FIGURES)
    fig7 = plot_threshold_cost(thresholds, config.FIGURES)

    serialisable_models = []
    for m in comparison["models"]:
        serialisable_models.append({k: v for k, v in m.items() if k not in ("pipeline", "p_val")})

    results = {
        "step": "03_train",
        "generated_at_utc": utc_note(),
        "environment": environment_fingerprint(),
        "data_contract": {"sha256": contract.sha256, "n_rows": contract.n_rows},
        "cohort": {
            "name": config.PRIMARY_COHORT_NAME,
            "n": int(len(primary)),
            "prevalence": float(y.mean()),
            "features": features,
        },
        "split": splits.as_dict(y),
        "imbalance_experiment": imbalance,
        "model_comparison": {
            "experiment": comparison["experiment"],
            "imbalance_policy": policy,
            "models": serialisable_models,
            "prevalence_baseline_note": "see the prevalence_baseline row",
        },
        "selection": selection,
        "calibration_study": calibration,
        "threshold_study": {k: v for k, v in thresholds.items() if k != "_curves"},
        "threshold_curves": thresholds["_curves"],
        "seed_stability": stability,
        "validation": validation_bundle,
        "delong_vs_selected": delong_rows,
        "artifact": {
            "path": str(artifact_path.relative_to(config.ROOT)),
            "sha256": artifact.metadata["artifact_sha256"],
            "round_trip_max_abs_delta": float(round_trip),
            "feature_schema": features,
            "threshold": float(thresholds["frozen_threshold"]),
            "cost_ratio": config.PRIMARY_COST_RATIO,
        },
        "figures": [str(f.relative_to(config.ROOT)) for f in (fig5, fig6, fig7)],
    }
    json_dump(results, config.RESULTS / "03_train.json")
    np.savez_compressed(
        config.RESULTS / "val_predictions.npz",
        y_val=y_val,
        **{f"p__{m['family']}": m["p_val"] for m in comparison["models"]},
    )

    json_dump({
        "selected_family": selection["selected_family"],
        "params": selection["selected_params"],
        "policy": policy,
        "calibration": calibration["selected_method"],
        "threshold": thresholds["frozen_threshold"],
        "validation_metrics": validation_bundle["metrics"],
        "artifact_sha256": artifact.metadata["artifact_sha256"],
    }, config.ARTIFACTS / "training_summary.json")
    logger.info("Wrote %s and %s", config.RESULTS / "03_train.json", artifact_path)


if __name__ == "__main__":
    main()
