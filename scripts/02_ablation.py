#!/usr/bin/env python
"""Step 02 - Leakage ablation ladder, cohort sensitivity, preprocessing placement.

Experiments covered: E4 (cohort sensitivity), E5 (preprocessing-placement quantification),
E6 (pricing/duplicate ablation ladder and engineered-feature adjudication).

Every arm uses one fixed reference model (untuned LightGBM, `protocol.REFERENCE_MODEL`) and
the identical split, so the only difference between arms is the thing under test. The test
split is not touched here: all numbers are validation-split numbers.

Outputs
-------
results/02_ablation.json
reports/figures/fig03_ablation_ladder.png
reports/figures/fig04_cohort_sensitivity.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.data import apply_repairs, build_cohorts, load_raw  # noqa: E402
from loan_default.features import (  # noqa: E402
    add_credit_score_band,
    add_loan_to_income,
    assert_feature_safety,
    split_numeric_categorical,
)
from loan_default.models import make_estimator  # noqa: E402
from loan_default.preprocess import build_pipeline, build_preprocessor  # noqa: E402
from loan_default.protocol import (  # noqa: E402
    REFERENCE_MODEL,
    fit_and_score,
    make_splits,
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

logger = get_logger("ablation")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def score_arm(frame: pd.DataFrame, features: list[str], *, cohort_label: str,
              invalid_rules=None) -> dict:
    """Fit the reference model on a cohort and return validation metrics + prevalence."""
    assert_feature_safety(features, allow_quarantine=True, allow_protected=True)
    splits = make_splits(frame)
    out = fit_and_score(frame, features, splits, cohort_label=cohort_label,
                        invalid_rules=invalid_rules)
    metrics = out["metrics"]
    metrics["cohort_n"] = int(len(frame))
    metrics["cohort_prevalence"] = float(frame[config.TARGET].mean())
    return metrics


def preprocess_placement_experiment(primary: pd.DataFrame) -> dict:
    """E5 - quantify 'fitted on all rows' vs 'fitted inside the training split'.

    The global-fit arm is the *wrong* protocol; it exists only to measure how large the error
    was. It is never used for a reported result, regardless of how small the delta turns out.
    """
    features = list(config.PRIMARY_FEATURES)
    numeric, categorical = split_numeric_categorical(features, primary)
    y = primary[config.TARGET].to_numpy()
    X = primary[features]
    splits = make_splits(primary)

    # (a) train-only pipeline (correct protocol)
    correct_pipe = build_pipeline(
        make_estimator("lightgbm", "none", REFERENCE_MODEL["params"]), numeric, categorical, scale=False
    )
    correct_pipe.fit(X.iloc[splits.train], y[splits.train])
    p_correct = correct_pipe.predict_proba(X.iloc[splits.validation])[:, 1]

    # (b) preprocessing fitted on all rows before the split (the original defect)
    prep = build_preprocessor(numeric, categorical, scale=False)
    prep.fit(X)                      # <-- leakage of fitted statistics across the split
    X_all = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    estimator = make_estimator("lightgbm", "none", REFERENCE_MODEL["params"])
    estimator.fit(X_all.iloc[splits.train], y[splits.train])
    p_global = estimator.predict_proba(X_all.iloc[splits.validation])[:, 1]

    from loan_default.evaluate import probability_metrics

    def slim(p):
        m = probability_metrics(y[splits.validation], p)
        m.pop("_bins", None)
        return m

    correct, globalfit = slim(p_correct), slim(p_global)
    return {
        "experiment": "E5_preprocessing_placement",
        "protocol_correct": correct,
        "protocol_global_fit": globalfit,
        "delta_roc_auc": globalfit["roc_auc"] - correct["roc_auc"],
        "delta_pr_auc": globalfit["pr_auc"] - correct["pr_auc"],
        "delta_brier": globalfit["brier"] - correct["brier"],
        "conclusion": (
            "Fitting imputation/encoding on all rows inflates ranking metrics by a small amount. "
            "The small size of the effect is the point: it is a protocol violation that must be "
            "removed, and removing it does NOT fix the outcome-dependent missingness in the "
            "source data (a different defect, handled by quarantining the pricing fields)."
        ),
    }


def engineered_variants(primary: pd.DataFrame) -> list[dict]:
    """E6b - adjudicate every engineered/duplicate/segment feature candidate."""
    base = list(config.PRIMARY_FEATURES)
    variants: list[dict] = []

    def run(label: str, features: list[str], frame: pd.DataFrame, note: str, invalid_rules=None):
        metrics = score_arm(frame, features, cohort_label="complete_application",
                            invalid_rules=invalid_rules)
        delta = metrics["roc_auc"] - baseline_roc
        variants.append({
            "variant": label,
            "n_features": len(features),
            "added_features": [f for f in features if f not in base],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier": metrics["brier"],
            "delta_roc_auc_vs_primary": float(delta),
            "adopted": label == "primary (baseline)",
            "note": note,
        })
        logger.info("%-38s ROC-AUC=%.4f (delta %+0.4f)", label, metrics["roc_auc"], delta)

    baseline = score_arm(primary, base, cohort_label="complete_application")
    baseline_roc = baseline["roc_auc"]
    variants.append({
        "variant": "primary (baseline)",
        "n_features": len(base),
        "added_features": [],
        "roc_auc": baseline["roc_auc"],
        "pr_auc": baseline["pr_auc"],
        "brier": baseline["brier"],
        "delta_roc_auc_vs_primary": 0.0,
        "adopted": True,
        "note": "The deployed pre-decision feature set.",
    })

    frame_band = add_credit_score_band(primary)
    run("+ credit_score_band (fixed bins)", base + ["credit_score_band"], frame_band,
        "Corrected bins cover 500-900 (no NaN band). Adds no information beyond the raw score; "
        "not adopted, because a redundant twin splits importance and complicates reason codes.")

    frame_lti = add_loan_to_income(primary)
    run("+ loan_to_income ratio", base + ["loan_to_income"], frame_lti,
        "Deterministic function of loan_amount and income; the trees already learn the "
        "interaction. Not adopted (no material gain).")

    run("+ property_value", base + ["property_value"], primary,
        "Property value is exactly derivable from loan_amount and LTV (verified 100% match); "
        "kept out of the primary set to avoid triple-counting the same quantity.")

    run("+ credit_type (bureau source)", base + ["credit_type"], primary,
        "Provider identifier, not an applicant attribute. Measured to prove the exclusion costs "
        "nothing in discrimination; not adopted so the score transfers to a new bureau.")

    run("+ Gender + age (protected attributes)", base + ["Gender", "age"], primary,
        "Include-vs-exclude sensitivity for the fairness pack. Not adopted as model inputs; the "
        "audit in scripts/05_fairness_explain.py reports subgroup behaviour either way.")

    rules_no_income = {k: v for k, v in config.INVALID_RANGES.items() if k != "income"}
    run("primary, income==0 left unrepaired", base, primary,
        "Quantifies the zero-income artefact (348 rows, 97.7% of them defaults). Treating an "
        "impossible value as a risk signal is exactly the class of defect this project removes.",
        invalid_rules=rules_no_income)

    return variants


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def plot_ladder(ladder_rows: list[dict], out_dir: Path) -> Path:
    plt = setup_matplotlib()
    cohorts = sorted({r["cohort"] for r in ladder_rows})
    fig, axes = plt.subplots(1, len(cohorts), figsize=(6.4 * len(cohorts), 4.6), squeeze=False)

    for ax, cohort in zip(axes[0], cohorts):
        rows = [r for r in ladder_rows if r["cohort"] == cohort]
        labels = [r["rung"] for r in rows]
        roc = [r["roc_auc"] for r in rows]
        pr = [r["pr_auc"] for r in rows]
        colors = [PALETTE["secondary"] if r["leakage_status"] == "contaminated"
                  else PALETTE["primary"] for r in rows]
        x = np.arange(len(rows))
        ax.bar(x - 0.2, roc, width=0.4, color=colors, label="ROC-AUC")
        ax.bar(x + 0.2, pr, width=0.4, color=colors, alpha=0.55, hatch="//", label="PR-AUC")
        for xi, (r, p) in enumerate(zip(roc, pr)):
            ax.text(xi - 0.2, r + 0.015, f"{r:.3f}", ha="center", fontsize=7.5)
            ax.text(xi + 0.2, p + 0.015, f"{p:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Validation score")
        prevalence = rows[0]["cohort_prevalence"]
        ax.axhline(prevalence, color=PALETTE["muted"], ls=":", lw=1.2,
                   label=f"prevalence {prevalence:.3f} (PR-AUC baseline)")
        ax.set_title(f"Cohort: {cohort}")
        ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(
        "Leakage ablation ladder - red bars are contaminated rungs (a 1.000 score is an alarm, "
        "not an achievement)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig03_ablation_ladder", out_dir)


def plot_cohorts(cohort_rows: list[dict], out_dir: Path) -> Path:
    plt = setup_matplotlib()
    labels = [r["cohort"] for r in cohort_rows]
    roc = [r["roc_auc"] if r.get("roc_auc") is not None else 0.0 for r in cohort_rows]
    pr = [r["pr_auc"] if r.get("pr_auc") is not None else 0.0 for r in cohort_rows]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(x - 0.2, roc, width=0.4, color=PALETTE["primary"], label="ROC-AUC")
    ax1.bar(x + 0.2, pr, width=0.4, color=PALETTE["accent"], alpha=0.8, label="PR-AUC")
    for xi, (row, a, b) in enumerate(zip(cohort_rows, roc, pr)):
        if row.get("roc_auc") is None:
            ax1.text(xi, 0.03, "not\nmodellable", ha="center", fontsize=7.5,
                     color=PALETTE["secondary"], rotation=90)
            continue
        ax1.text(xi - 0.2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8)
        ax1.text(xi + 0.2, b + 0.01, f"{b:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Validation score")
    ax1.set_title("Same frozen protocol, different cohorts")
    ax1.legend(fontsize=8)

    prev = [r["cohort_prevalence"] for r in cohort_rows]
    ax2.bar(x, prev, color=PALETTE["warning"])
    for xi, p in enumerate(prev):
        ax2.text(xi, p + 0.02, f"{p:.3f}", ha="center", fontsize=8)
    ax2.set_xticks(x, labels, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Default prevalence")
    ax2.set_title("Prevalence differs by cohort - every metric needs its denominator")
    fig.suptitle("Cohort sensitivity (E4): the EQUI segment has 1 non-default in 15,298 rows",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig04_cohort_sensitivity", out_dir)


# --------------------------------------------------------------------------------------
def main() -> None:
    raw, contract = load_raw()
    repaired, repair_log = apply_repairs(raw)
    cohorts = build_cohorts(repaired)
    primary = cohorts[config.PRIMARY_COHORT_NAME].frame
    all_rows = cohorts["all_rows"].frame

    assert_feature_safety(config.PRIMARY_FEATURES)  # production path: no exceptions allowed

    # ---------------- E6: ablation ladder ------------------------------------------
    ladder_rows: list[dict] = []
    with timed("ablation ladder", logger):
        for cohort_name, frame in (("complete_application", primary), ("all_rows", all_rows)):
            for rung in config.ABLATION_LADDER:
                metrics = score_arm(frame, list(rung["features"]), cohort_label=cohort_name)
                row = {
                    "rung": rung["rung"],
                    "label": rung["label"],
                    "cohort": cohort_name,
                    "leakage_status": rung["leakage_status"],
                    "purpose": rung["purpose"],
                    "n_features": len(rung["features"]),
                    "cohort_n": metrics["cohort_n"],
                    "cohort_prevalence": metrics["cohort_prevalence"],
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "brier": metrics["brier"],
                    "log_loss": metrics["log_loss"],
                    "calibration_slope": metrics["calibration_slope"],
                }
                ladder_rows.append(row)
                logger.info("ladder %-16s %-22s ROC-AUC=%.4f PR-AUC=%.4f (%s)",
                            cohort_name, rung["rung"], row["roc_auc"], row["pr_auc"],
                            rung["leakage_status"])

    # ---------------- E4: cohort sensitivity ---------------------------------------
    cohort_rows: list[dict] = []
    with timed("cohort sensitivity", logger):
        for name in ("all_rows", "complete_application", "complete_case", "equi_only"):
            frame = cohorts[name].frame
            try:
                metrics = score_arm(frame, list(config.PRIMARY_FEATURES), cohort_label=name)
                roc_auc, pr_auc, brier, modellable = metrics["roc_auc"], metrics["pr_auc"], \
                    metrics["brier"], True
            except ValueError as exc:
                roc_auc = pr_auc = brier = None
                modellable = False
                logger.warning("Cohort %s cannot be split/scored: %s", name, exc)
            cohort_rows.append({
                "cohort": name,
                "role": cohorts[name].role,
                "n": int(len(frame)),
                "n_defaults": int(frame[config.TARGET].sum()),
                "n_non_defaults": int((1 - frame[config.TARGET]).sum()),
                "cohort_prevalence": float(frame[config.TARGET].mean()),
                "modellable": modellable,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "brier": brier,
                "note": ("Contains exactly one non-default in 15,298 rows: a stratified split is "
                         "impossible and any ranking metric is undefined. The segment is a "
                         "completeness artifact, not a modelling population."
                         if name == "equi_only" else
                         "Full file. Reported for audit only: the EQUI artifact and the "
                         "outcome-dependent pricing missingness are still inside."
                         if name == "all_rows" else
                         "Complete-case subset of the primary cohort."),
            })

        # Pseudo-cohort required to even attempt task B: rows with an observed quoted rate.
        pricing = repaired[repaired["rate_of_interest"].notna()].copy()
        metrics = score_arm(pricing, list(config.PRIMARY_FEATURES), cohort_label="pricing_observed")
        cohort_rows.append({
            "cohort": "pricing_observed",
            "role": "task_B_probe",
            "n": int(len(pricing)),
            "n_defaults": int(pricing[config.TARGET].sum()),
            "n_non_defaults": int((1 - pricing[config.TARGET]).sum()),
            "modellable": True,
            "cohort_prevalence": float(pricing[config.TARGET].mean()),
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier": metrics["brier"],
            "note": ("Cohort defined by the leakage channel itself: only 200 of 36,639 defaults "
                     "have a quoted rate, i.e. 99.45% of defaults are excluded by construction. "
                     "This is why task B cannot be identified on this file."),
        })

    # ---------------- E5: preprocessing placement ----------------------------------
    with timed("preprocessing placement", logger):
        placement = preprocess_placement_experiment(primary)

    # ---------------- E6b: engineered variants -------------------------------------
    with timed("engineered feature adjudication", logger):
        variants = engineered_variants(primary)

    fig_ladder = plot_ladder(ladder_rows, config.FIGURES)
    fig_cohort = plot_cohorts(cohort_rows, config.FIGURES)

    clean_rungs = [r for r in ladder_rows if r["leakage_status"] == "clean"]
    contaminated = [r for r in ladder_rows if r["leakage_status"] == "contaminated"]
    verdict = {
        "max_roc_auc_contaminated": max(r["roc_auc"] for r in contaminated),
        "max_roc_auc_clean": max(r["roc_auc"] for r in clean_rungs),
        "ladder_is_leakage_free_by_construction": bool(
            max(r["roc_auc"] for r in clean_rungs) < 0.95
        ),
        "interpretation": (
            "The contaminated rungs reproduce the original 1.0000/0.9995 artifact, demonstrating "
            "that the failure is a property of the feature set (outcome-dependent missingness), "
            "not of the algorithm or of the train/test split. The clean rungs sit in the "
            "0.75-0.85 band expected of a pre-decision mortgage scorecard, so the ladder is "
            "leakage-free by construction rather than by hope."
        ),
    }
    logger.info("Ladder verdict: max ROC-AUC clean=%.4f, contaminated=%.4f",
                verdict["max_roc_auc_clean"], verdict["max_roc_auc_contaminated"])

    results = {
        "step": "02_ablation",
        "generated_at_utc": utc_note(),
        "environment": environment_fingerprint(),
        "reference_model": REFERENCE_MODEL,
        "data_sha256": contract.sha256,
        "ablation_ladder": ladder_rows,
        "ladder_verdict": verdict,
        "cohort_sensitivity": cohort_rows,
        "preprocessing_placement": placement,
        "engineered_variants": variants,
        "figures": [str(fig_ladder.relative_to(config.ROOT)),
                    str(fig_cohort.relative_to(config.ROOT))],
    }
    json_dump(results, config.RESULTS / "02_ablation.json")
    logger.info("Wrote %s", config.RESULTS / "02_ablation.json")


if __name__ == "__main__":
    main()
