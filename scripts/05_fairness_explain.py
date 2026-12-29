#!/usr/bin/env python
"""Step 05 - Fairness audit, proxy review, include-vs-exclude test, and explainability.

Experiments covered: E11 (fairness audit) and the explainability requirement of gate G8.

Fairness numbers are produced twice: once on the locked test split (the same single frozen
predictions as step 04 - reusing the evaluation, not repeating it) and once on the validation
split for the include-vs-exclude sensitivity, because a second *policy* comparison must not
consume the test split.

Explainability is computed on validation only: grouped permutation importance (two seeds, so
that the ranking's stability is visible) and SHAP on a validation sample. Both are reported in
original feature units, with associational language only.

Outputs
-------
results/05_fairness_explain.json
reports/figures/fig10_permutation_importance.png
reports/figures/fig11_shap.png
reports/figures/fig12_fairness.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.artifacts import ScoringArtifact  # noqa: E402
from loan_default.data import apply_repairs, build_cohorts, load_raw  # noqa: E402
from loan_default.evaluate import confusion_at, segment_table  # noqa: E402
from loan_default.explain import (  # noqa: E402
    NON_CAUSAL_DISCLAIMER,
    direction_summary,
    grouped_permutation_importance,
    shap_values,
)
from loan_default.fairness import (  # noqa: E402
    proxy_review,
    remediation_log,
    subgroup_audit,
    subgroup_gap_summary,
)
from loan_default.features import split_numeric_categorical  # noqa: E402
from loan_default.models import MODEL_SPECS, make_estimator  # noqa: E402
from loan_default.preprocess import (  # noqa: E402
    build_pipeline,
    map_transformed_to_source,
    transformed_feature_names,
)
from loan_default.protocol import make_splits  # noqa: E402
from loan_default.utils import (  # noqa: E402
    PALETTE,
    environment_fingerprint,
    get_logger,
    json_dump,
    json_load,
    save_figure,
    setup_matplotlib,
    timed,
    utc_note,
)

logger = get_logger("fairness_explain")


# --------------------------------------------------------------------------------------
def include_vs_exclude_validation(primary: pd.DataFrame, splits, params: dict) -> list[dict]:
    """Same model family/params, with and without the protected attributes, on validation.

    This is the evidence for the governance decision: if including Gender and age did not
    materially improve ranking, the exclusion costs nothing and removes a legal exposure.
    """
    y = primary[config.TARGET].to_numpy()
    rows = []
    for label, features in (
        ("excluded (deployed policy)", list(config.PRIMARY_FEATURES)),
        ("included (sensitivity only)", list(config.PRIMARY_FEATURES) + ["Gender", "age"]),
    ):
        numeric, categorical = split_numeric_categorical(features, primary)
        pipeline = build_pipeline(
            make_estimator("xgboost", "none", params), numeric, categorical, scale=False
        )
        X = primary[features]
        pipeline.fit(X.iloc[splits.train], y[splits.train])
        p_val = pipeline.predict_proba(X.iloc[splits.validation])[:, 1]
        y_val = y[splits.validation]

        from loan_default.evaluate import probability_metrics

        m = probability_metrics(y_val, p_val)
        m.pop("_bins", None)
        audit = subgroup_audit(primary.iloc[splits.validation], y_val, p_val,
                               threshold=0.1640287155318529, min_n=config.FAIRNESS["min_group_size"])
        gaps = subgroup_gap_summary(audit, metric="fpr")
        rows.append({
            "policy": label,
            "features": features,
            "validation_roc_auc": m["roc_auc"],
            "validation_pr_auc": m["pr_auc"],
            "validation_brier": m["brier"],
            "gender_fpr_gap": gaps.get("Gender", {}).get("gap"),
            "age_fpr_gap": gaps.get("age", {}).get("gap"),
        })
        logger.info("%-28s ROC-AUC=%.4f PR-AUC=%.4f", label, m["roc_auc"], m["pr_auc"])

    delta = rows[1]["validation_roc_auc"] - rows[0]["validation_roc_auc"]
    return {
        "rows": rows,
        "delta_roc_auc_from_inclusion": delta,
        "decision": (
            "Gender and age stay excluded: inclusion changes ranking by "
            f"{delta:+.4f} ROC-AUC, i.e. no material performance need, while it adds a "
            "protected-attribute exposure that would require legal justification."
        ),
    }


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def plot_permutation(table: pd.DataFrame, baseline: float, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh(top["feature"], top["importance_mean_auc_drop"], xerr=top["importance_std_auc_drop"],
            color=PALETTE["primary"], alpha=0.9, capsize=3)
    ax.set_xlabel("Drop in validation ROC-AUC when the feature is permuted")
    ax.set_title(f"Grouped permutation importance (validation, baseline ROC-AUC {baseline:.4f})")
    ax.axvline(0, color=PALETTE["muted"], lw=1)
    fig.tight_layout()
    return save_figure(fig, "fig10_permutation_importance", out_dir)


def plot_shap(grouped_values: pd.DataFrame, representative: pd.DataFrame, out_dir: Path) -> Path:
    import shap

    plt = setup_matplotlib()
    top = grouped_values.abs().mean().sort_values(ascending=False).head(12).index.tolist()
    values = grouped_values[top].to_numpy()
    features = representative[top].reset_index(drop=True)

    fig = plt.figure(figsize=(9.2, 5.6))
    shap.summary_plot(values, features=features, show=False, max_display=12, plot_size=None)
    plt.title("SHAP on validation (grouped to source features; colour = raw value, "
              "categorical = active level)", fontsize=10.5, fontweight="bold")
    plt.xlabel("SHAP value (impact on log-odds of predicted default)")
    out = save_figure(fig, "fig11_shap", out_dir)
    return out


def plot_fairness(audit: dict, threshold: float, out_dir: Path) -> Path:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, dim in zip(axes, ("Gender", "age")):
        rows = [r for r in audit[dim] if not r["below_min_group_size"]]
        labels = [r["group"] for r in rows]
        x = np.arange(len(rows))
        width = 0.38
        ax.bar(x - width / 2, [r["flag_rate"] for r in rows], width=width,
               color=PALETTE["primary"], label="Flag rate")
        ax.bar(x + width / 2, [r["tpr"] for r in rows], width=width,
               color=PALETTE["accent"], label="TPR (recall)")
        ax.plot(x, [r["fpr"] for r in rows], marker="o", color=PALETTE["secondary"],
                label="FPR", lw=1.4)
        ax.plot(x, [r["prevalence"] for r in rows], marker="s", ms=4, ls=":",
                color=PALETTE["muted"], label="Prevalence")
        for xi, r in enumerate(rows):
            ax.text(xi, max(r["flag_rate"], r["tpr"]) + 0.02, f"n={r['n']:,}",
                    ha="center", fontsize=7)
        ax.set_xticks(x, labels, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Subgroup audit by {dim} (test, threshold {threshold:.3f})")
        ax.legend(fontsize=7.5, ncol=2)
    fig.suptitle("Fairness audit: differences are findings to investigate and govern - "
                 "not proof of discrimination, and silence is not acceptable",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "fig12_fairness", out_dir)


# --------------------------------------------------------------------------------------
def main() -> None:
    artifact = ScoringArtifact.load()
    raw, contract = load_raw()
    repaired, _ = apply_repairs(raw)
    cohorts = build_cohorts(repaired)
    primary = cohorts[config.PRIMARY_COHORT_NAME].frame
    splits = make_splits(primary)
    y = primary[config.TARGET].to_numpy()

    X_val = primary[artifact.feature_schema].iloc[splits.validation]
    y_val = y[splits.validation]
    X_test = primary[artifact.feature_schema].iloc[splits.test]
    y_test = y[splits.test]

    p_val = artifact.predict_proba(X_val)
    p_test = artifact.predict_proba(X_test)

    # ---------------- fairness on the locked test (same frozen predictions as step 04) -----
    with timed("fairness audit on test", logger):
        test_audit = subgroup_audit(
            primary.iloc[splits.test], y_test, p_test, artifact.threshold,
            dimensions=config.PROTECTED_ATTRIBUTES,
        )
        gaps = subgroup_gap_summary(test_audit, metric="fpr")
        tpr_gaps = subgroup_gap_summary(test_audit, metric="tpr")

    locked = json_load(config.RESULTS / "04_locked_test.json")
    consistency = []
    for dim in config.PROTECTED_ATTRIBUTES:
        for row in test_audit[dim]:
            other = next((r for r in locked["segments"][dim] if r["group"] == row["group"]), None)
            if other is not None:
                consistency.append(abs(other["flag_rate"] - row["flag_rate"]))
    max_inconsistency = float(max(consistency)) if consistency else 0.0
    logger.info("Fairness recomputation vs step 04 max |flag-rate delta| = %.2e", max_inconsistency)

    # ---------------- proxy review ------------------------------------------------------
    train_frame = primary.iloc[splits.train]
    val_frame = primary.iloc[splits.validation]
    with timed("proxy review", logger):
        proxy = proxy_review(train_frame, val_frame, config.PRIMARY_FEATURES)

    # ---------------- include vs exclude (validation only) ------------------------------
    with timed("include-vs-exclude", logger):
        params = artifact.metadata.get("model_params") or {}
        include_exclude = include_vs_exclude_validation(primary, splits, params)

    # ---------------- explainability (validation only) ----------------------------------
    pipeline = artifact.pipeline
    estimator = pipeline.named_steps["clf"]
    if hasattr(estimator, "estimator_"):
        estimator = estimator.estimator_

    prep = pipeline.named_steps["prep"]
    X_val_transformed = pd.DataFrame(
        prep.transform(X_val), columns=transformed_feature_names(pipeline, None, None)
    )
    source_map = map_transformed_to_source(list(X_val_transformed.columns),
                                           list(config.PRIMARY_FEATURES))
    groups: dict[str, list[str]] = {}
    for column, source in zip(X_val_transformed.columns, source_map):
        groups.setdefault(source, []).append(column)

    predict_proba = lambda X: estimator.predict_proba(X)[:, 1]  # noqa: E731

    with timed("permutation importance (two seeds)", logger):
        perm_a = grouped_permutation_importance(predict_proba, X_val_transformed, y_val, groups,
                                                n_repeats=5, seed=config.SEED)
        perm_b = grouped_permutation_importance(predict_proba, X_val_transformed, y_val, groups,
                                                n_repeats=5, seed=config.SEED + 1)
    baseline_auc = float(perm_a.attrs.get("baseline_roc_auc", np.nan))
    merged = perm_a.merge(perm_b, on="feature", suffixes=("", "_seed2"))
    rho, _ = spearmanr(merged["importance_mean_auc_drop"], merged["importance_mean_auc_drop_seed2"])

    with timed("SHAP", logger):
        shap_pack = shap_values(estimator, X_val_transformed, source_map, max_rows=3000)
    grouped_values: pd.DataFrame = shap_pack["grouped_values"]
    directions = direction_summary(grouped_values, shap_pack["sample"], config.PRIMARY_FEATURES)

    # Representative raw values for the beeswarm colouring.
    sample = shap_pack["sample"]
    representative = pd.DataFrame(index=sample.index, columns=list(grouped_values.columns),
                                  dtype=float)
    for feature in grouped_values.columns:
        columns = groups.get(feature, [])
        if len(columns) == 1 and columns[0] in sample.columns:
            representative[feature] = sample[columns[0]].to_numpy()
        elif columns:
            representative[feature] = sample[columns].to_numpy(dtype=float).sum(axis=1)
    representative = representative.fillna(0.0)

    fig10 = plot_permutation(perm_a, baseline_auc, config.FIGURES)
    fig11 = plot_shap(grouped_values, representative, config.FIGURES)
    fig12 = plot_fairness(test_audit, artifact.threshold, config.FIGURES)

    top_perm = perm_a.head(8)["feature"].tolist()
    results = {
        "step": "05_fairness_explain",
        "generated_at_utc": utc_note(),
        "environment": environment_fingerprint(),
        "governance": {
            "excluded_from_model": list(config.PROTECTED_ATTRIBUTES),
            "justification": config.FAIRNESS["justification"],
            "include_vs_exclude_validation": include_exclude,
            "legal_review": config.FAIRNESS["legal_review"],
        },
        "fairness_audit_test": test_audit,
        "fairness_gaps_test": {"fpr": gaps, "tpr": tpr_gaps},
        "consistency_with_locked_test_max_abs_flag_rate_delta": max_inconsistency,
        "proxy_review": proxy,
        "remediation_log": remediation_log(test_audit),
        "explainability": {
            "method": {
                "permutation": (
                    "Grouped permutation on the transformed validation matrix: every dummy of a "
                    "source feature is permuted jointly, 5 repeats, two estimator-independent "
                    "seeds to expose ranking instability."
                ),
                "shap": (
                    "TreeSHAP on a 3,000-row validation sample, aggregated to source features by "
                    "summing the absolute contributions of their encoded columns."
                ),
                "why_validation_not_test": (
                    "Explanations must not be computed on the test split, and the leakage-"
                    "contaminated model of the original notebook must not be explained at all."
                ),
            },
            "baseline_validation_roc_auc": baseline_auc,
            "permutation_importance": merged.to_dict(orient="records"),
            "permutation_rank_stability_spearman_two_seeds": float(rho),
            "shap_top_features": shap_pack["grouped_mean_abs_shap"][:15],
            "shap_directions": directions,
            "shap_sample_rows": shap_pack["n_rows"],
            "top_features_by_permutation": top_perm,
            "claim_reconciliation": (
                "The top ranked features below are the only ones this project may name as "
                "'most influential'. Any claim that names a different feature set is "
                "unsupported by the regenerated evidence."
            ),
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        },
        "figures": [str(f.relative_to(config.ROOT)) for f in (fig10, fig11, fig12)],
        "data_sha256": contract.sha256,
    }
    json_dump(results, config.RESULTS / "05_fairness_explain.json")

    logger.info("Top features (permutation, validation ROC-AUC drop): %s", ", ".join(top_perm))
    logger.info("Gender FPR gap: %s", gaps.get("Gender"))
    logger.info("Wrote %s", config.RESULTS / "05_fairness_explain.json")


if __name__ == "__main__":
    main()
