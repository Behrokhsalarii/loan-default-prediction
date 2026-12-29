#!/usr/bin/env python
"""Step 01 - Data contract, provenance, repair log, cohort flow, leakage and missingness audit.

Experiments covered: E1 (data contract), E2 (missingness / leakage audit), E3 (feature
admissibility matrix), plus the cohort counts that gate G1 depends on.

Nothing is trained here. The audit runs *before* any model, by design: no performance number
may be produced until the leakage channels are documented and quarantined.

Outputs
-------
results/01_audit.json          machine-readable audit
reports/figures/fig02_missingness.png
reports/tables/admissibility_matrix.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.data import (  # noqa: E402
    apply_repairs,
    build_cohorts,
    cohort_flow,
    is_duplicate_of_ltv,
    joint_missingness_patterns,
    load_raw,
    missingness_table,
    single_field_missingness_rules,
)
from loan_default.features import admissibility_matrix  # noqa: E402
from loan_default.utils import (  # noqa: E402
    PALETTE,
    environment_fingerprint,
    get_logger,
    json_dump,
    markdown_table,
    save_figure,
    setup_matplotlib,
    timed,
    utc_note,
)

logger = get_logger("audit")


# --------------------------------------------------------------------------------------
def invalid_value_audit(raw: pd.DataFrame) -> list[dict]:
    """Count business-impossible values *before* repair (E1)."""
    rows = []
    for column, (low, high) in config.INVALID_RANGES.items():
        values = pd.to_numeric(raw[column], errors="coerce")
        invalid = values.notna() & ((values < low) | (values > high))
        if invalid.sum() == 0:
            continue
        subset = raw.loc[invalid]
        rows.append({
            "column": column,
            "rule": f"outside [{low}, {high}]",
            "n_rows": int(invalid.sum()),
            "share_of_file": float(invalid.mean()),
            "share_of_defaults_among_invalid": float(subset[config.TARGET].mean()),
            "observed_min": float(values.min()),
            "observed_max": float(values.max()),
            "disposition": "mapped to missing, then train-fitted median imputation",
        })
    # Documented single-instance defect flagged by the review.
    zero_rate = int((raw["rate_of_interest"] == 0).sum())
    if zero_rate:
        rows.append({
            "column": "rate_of_interest",
            "rule": "== 0",
            "n_rows": zero_rate,
            "share_of_file": float(zero_rate / len(raw)),
            "share_of_defaults_among_invalid": float(raw.loc[raw["rate_of_interest"] == 0,
                                                             config.TARGET].mean()),
            "observed_min": 0.0,
            "observed_max": float(raw["rate_of_interest"].max()),
            "disposition": "field is quarantined for task A; defect recorded for task B intake",
        })
    return rows


def category_spelling_audit(raw: pd.DataFrame) -> list[dict]:
    """Level counts for low-cardinality categoricals, flagging rare levels and typos (E1)."""
    out = []
    for column in raw.select_dtypes(include="object").columns:
        counts = raw[column].value_counts(dropna=False)
        rare = counts[counts < config.MIN_CATEGORY_COUNT]
        out.append({
            "column": column,
            "n_levels": int(len(counts)),
            "n_missing": int(raw[column].isna().sum()),
            "levels": {str(k): int(v) for k, v in counts.items()},
            "rare_levels_below_min_count": {str(k): int(v) for k, v in rare.items()},
            "default_rate_by_level": {
                str(k): float(v) for k, v in raw.groupby(column, dropna=False)[config.TARGET].mean().items()
            },
        })
    return out


def plot_missingness(raw: pd.DataFrame, primary: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 2 - missingness by outcome, all rows vs the primary cohort."""
    plt = setup_matplotlib()
    columns = [c for c in raw.columns if raw[c].isna().any()]
    columns = sorted(columns, key=lambda c: -raw[c].isna().mean())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (frame, title) in zip(
        axes,
        [(raw, "All rows (n = 148,670)"),
         (primary, "Primary cohort: complete applications (n = 133,372)")],
    ):
        pos = [frame.loc[frame[config.TARGET] == 1, c].isna().mean() * 100 for c in columns]
        neg = [frame.loc[frame[config.TARGET] == 0, c].isna().mean() * 100 for c in columns]
        y = np.arange(len(columns))
        ax.barh(y - 0.2, neg, height=0.4, color=PALETTE["primary"], label="Non-defaults (Status=0)")
        ax.barh(y + 0.2, pos, height=0.4, color=PALETTE["secondary"], label="Defaults (Status=1)")
        ax.set_yticks(y, columns, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Missing (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
        for tick in columns:
            idx = columns.index(tick)
            if max(pos[idx], neg[idx]) > 50:
                ax.axhline(idx, color=PALETTE["warning"], lw=6, alpha=0.15, zorder=0)

    fig.suptitle(
        "Missingness by outcome: pricing fields are missing almost exactly for defaults\n"
        "(that is label leakage through missingness, not a data-quality nuisance)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout()
    return save_figure(fig, "fig02_missingness", out_dir)


def main() -> None:
    out_dir = config.FIGURES
    raw, contract = load_raw()
    logger.info("Data contract: %s rows x %s columns", contract.n_rows, contract.n_columns)

    with timed("raw missingness audit", logger):
        missing_all = missingness_table(raw).to_dict(orient="records")
        rules_all = single_field_missingness_rules(raw)

    with timed("repairs", logger):
        repaired, repair_log = apply_repairs(raw)

    with timed("cohorts", logger):
        cohorts = build_cohorts(repaired)
        primary = cohorts[config.PRIMARY_COHORT_NAME]
        flow = cohort_flow(contract.n_rows, cohorts)

    with timed("primary-cohort missingness audit", logger):
        missing_primary = missingness_table(primary.frame).to_dict(orient="records")
        rules_primary = single_field_missingness_rules(primary.frame)
        joint_all = joint_missingness_patterns(
            raw, ["Interest_rate_spread", "rate_of_interest", "Upfront_charges", "dtir1"]
        )
        joint_primary = joint_missingness_patterns(
            primary.frame, ["loan_limit", "approv_in_adv", "income", "dtir1"]
        )

    ltv_duplicate = is_duplicate_of_ltv(raw)
    invalid = invalid_value_audit(raw)
    spellings = category_spelling_audit(repaired)

    # ---- leakage verdict -------------------------------------------------------------
    worst = max(rules_all, key=lambda r: r["rule_accuracy"])
    leakage_fields = [r for r in rules_all if r["leakage_flag"]]
    verdict = {
        "worst_rule_column": worst["column"],
        "worst_rule_accuracy": worst["rule_accuracy"],
        "majority_baseline_accuracy_all_rows": worst["majority_baseline_accuracy"],
        "n_fields_flagged_as_leakage_channels": len(leakage_fields),
        "leakage_fields": [r["column"] for r in leakage_fields],
        "primary_cohort_fields_flagged": [r["column"] for r in rules_primary if r["leakage_flag"]],
        "conclusion": (
            "Missingness in the pricing fields is outcome-dependent: 'missing => default' is "
            "100.00% accurate for Interest_rate_spread on the full file. The pricing trio is "
            "quarantined for task A; within the primary cohort, no admissible field carries a "
            "single-field missingness rule materially better than the majority baseline, so the "
            "remaining missingness can be handled with train-fitted imputation."
        ),
    }

    # ---- admissibility matrix (E3) ---------------------------------------------------
    matrix = admissibility_matrix()
    matrix_path = config.REPORTS / "tables" / "admissibility_matrix.md"
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_md = markdown_table(
        ["Column", "Source", "Available at", "Business meaning", "Task A admissible", "Decision"],
        [
            [r.column, r.source, r.available_at, r.business_meaning,
             "yes" if r.admissible_task_A else "no", r.decision]
            for r in matrix.itertuples()
        ],
    )
    reasons = "\n\n".join(
        f"**{r.column}** — decision `{r.decision}`. {r.rationale}" for r in matrix.itertuples()
    )
    matrix_path.write_text(
        "# Feature-timestamp admissibility matrix\n\n"
        "A field is admissible only if its availability timestamp relative to T0 is documented. "
        "Decision keys: `use` (primary feature set), `exclude` (deliberate, with reason), "
        "`quarantine` (post-decision or outcome-dependent missingness — withheld from task A), "
        "`audit_only` (protected attribute, never a model input), `target`.\n\n"
        + matrix_md
        + "\n\n## Rationale per column\n\n"
        + reasons
        + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s", matrix_path)

    fig_path = plot_missingness(raw, primary.frame, out_dir)

    results = {
        "step": "01_audit",
        "generated_at_utc": utc_note(),
        "environment": environment_fingerprint(),
        "data_contract": contract.as_dict(),
        "repair_log": repair_log.as_list(),
        "cohort_flow": flow,
        "cohorts": {name: cohort.summary() for name, cohort in cohorts.items()},
        "missingness_all_rows": missing_all,
        "missingness_primary_cohort": missing_primary,
        "single_field_rules_all_rows": rules_all,
        "single_field_rules_primary_cohort": rules_primary,
        "joint_patterns_all_rows": joint_all,
        "joint_patterns_primary_cohort": joint_primary,
        "ltv_duplicate_check": ltv_duplicate,
        "invalid_values": invalid,
        "category_levels": spellings,
        "leakage_verdict": verdict,
        "admissibility_summary": {
            "n_columns": len(matrix),
            "counts_by_decision": matrix["decision"].value_counts().to_dict(),
            "primary_features": list(config.PRIMARY_FEATURES),
            "quarantined": list(config.QUARANTINED_FEATURES),
            "excluded": list(config.EXCLUDED_FEATURES),
            "audit_only": list(config.AUDIT_ONLY_FEATURES),
        },
        "figures": [str(fig_path.relative_to(config.ROOT))],
    }
    json_dump(results, config.RESULTS / "01_audit.json")
    logger.info("Wrote %s", config.RESULTS / "01_audit.json")
    logger.info("Leakage verdict: %s", verdict["conclusion"])


if __name__ == "__main__":
    main()
