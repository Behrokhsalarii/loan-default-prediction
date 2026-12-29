"""Single source of truth for the frozen prediction question and the experiment protocol.

Every downstream script imports its decisions from here, and the whole module is serialised
into ``artifacts/model_card.json`` so that a reviewer can read the exact task definition,
feature policy, cost assumptions and threshold rule that produced the published numbers.

Design rule: nothing in this file is fitted from data. Anything that must be *learned*
(medians, quantile caps, category vocabularies, scalers, calibrators, thresholds) is learned
inside a train/validation-only pipeline and is therefore absent by construction from this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_FILENAME = "Loan_Default.csv"
RAW_PATH = DATA_RAW / RAW_FILENAME

for _p in (DATA_RAW, DATA_PROCESSED, ARTIFACTS, RESULTS, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
SEED = 1729
N_BOOTSTRAP = 1000
SEED_STABILITY_SEEDS = (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4)
N_JOBS = -1

#: Expected SHA-256 of the raw file.  Verified by ``scripts/01_audit.py`` and by the test
#: suite; a mismatch is a release-blocking error, not a warning.
EXPECTED_RAW_SHA256 = "830ca26397cdacb3b6da260c26099cb3bbc51415ec6113ca6b4792f8eb985660"
EXPECTED_RAW_SHAPE = (148_670, 34)

# --------------------------------------------------------------------------------------
# THE FROZEN PREDICTION QUESTION  (gate G1)
# --------------------------------------------------------------------------------------
#: ``A`` = application scoring before the credit decision.
#: ``B`` = performance of already-funded loans after origination.
#: A is the only task the supplied data can support: in this file every defaulted
#: application has ``Interest_rate_spread`` missing (36,639/36,639 = 100.00%), i.e. the
#: pricing fields are recorded only for outcomes that did not default.  Mixing them into a
#: pre-decision scorecard leaks the label.  Task B therefore remains *not identified* on this
#: dataset (see ``docs/task_b_requirements.md``).
TASK = "A"

TASK_DEFINITION: dict[str, Any] = {
    "task_id": "A",
    "task_name": "Application scoring at the point of credit decision (pre-decision)",
    "decision_supported": (
        "Rank mortgage applications by predicted probability of default so that a manual "
        "underwriting queue can be prioritised / an application can be referred for review "
        "or declined. The score is one input to a human decision, never an automated "
        "approval or rejection."
    ),
    "prediction_timestamp_T0": (
        "The moment the credit decision is taken, before any price, spread or upfront charge "
        "is quoted to the applicant."
    ),
    "target_event": "Status == 1 (the loan associated with the application defaulted / was charged off)",
    "outcome_horizon": (
        "Not identifiable in this file. The supplied snapshot is a single vintage "
        "(year == 2019 for all 148,670 rows) with no observation-window or last-payment-date "
        "column, so the horizon between T0 and the recorded outcome is undocumented. It is "
        "recorded as a limitation and prevents any survival/hazard modelling or drift claim."
    ),
    "eligible_population": (
        "One row per mortgage application in the 2019 snapshot that carries a defined Status "
        "and belongs to a complete-application segment (credit_type != 'EQUI')."
    ),
    "exclusions": {
        "EQUI_incomplete_applications": (
            "credit_type == 'EQUI' (15,298 rows, 10.29% of the file, default rate 99.99%) is "
            "excluded from the primary cohort and reported separately as a completeness "
            "segment. Within EQUI, property_value and LTV are ~98.7% missing, dtir1 ~100.0% "
            "missing and every default lacks Interest_rate_spread; the near-100% default rate "
            "is an application-completeness artifact, not credit risk. Pooling it would make "
            "'credit_type' a label proxy."
        ),
        "duplicate_rows": "0 exact duplicate rows and 0 duplicate IDs in the source file.",
    },
    "incomplete_application_policy": (
        "Excluded from the primary cohort (never silently imputed) and modelled/reported as "
        "its own segment in the cohort sensitivity table. A future production system should "
        "route such applications to a separate completeness/verification workflow."
    ),
    "unit_of_analysis": "one application (ID is unique: 148,670 distinct IDs for 148,670 rows)",
    "intended_use": (
        "Internal credit-risk analytics: ranking, capacity planning of a manual review queue, "
        "policy simulation and model-risk review on this 2019 vintage."
    ),
    "prohibited_uses": (
        "Automated adverse action without human review and without an adverse-action "
        "reason-code procedure; any production or pricing use before external/temporal "
        "validation on multi-vintage funded-loan data; any causal or policy-effect claim."
    ),
}

# --------------------------------------------------------------------------------------
# COHORTS
# --------------------------------------------------------------------------------------
PRIMARY_COHORT_NAME = "complete_application"
PRIMARY_COHORT_DESCRIPTION = (
    "Applications with credit_type != 'EQUI' (complete-application segment). Primary cohort "
    "for every headline number in the report."
)

#: Cohort registry used by ``data.build_cohorts``. ``predicate`` is evaluated against the
#: raw, repaired frame. Order is the order in which cohorts appear in the cohort-flow table.
COHORTS: dict[str, dict[str, Any]] = {
    "all_rows": {
        "predicate": "all",
        "description": "Every row of the source file (contains the EQUI completeness artifact "
        "and outcome-dependent pricing missingness: reported for audit only, never as a result).",
        "role": "audit_reference",
    },
    "complete_application": {
        "predicate": "credit_type != 'EQUI'",
        "description": PRIMARY_COHORT_DESCRIPTION,
        "role": "primary",
    },
    "complete_case": {
        "predicate": "credit_type != 'EQUI' and no missing admissible feature",
        "description": "Complete-case subset of the primary cohort (drops ~13% of rows that "
        "have at least one missing admissible field). Sensitivity analysis only.",
        "role": "sensitivity",
    },
    "equi_only": {
        "predicate": "credit_type == 'EQUI'",
        "description": "The excluded incomplete-application segment, reported separately with "
        "its own prevalence so the exclusion cannot hide anything.",
        "role": "segment",
    },
}

# --------------------------------------------------------------------------------------
# FEATURE-TIMESTAMP ADMISSIBILITY MATRIX  (gates G1/G2)
# --------------------------------------------------------------------------------------
#: decision values
#:   "use"        -> part of the primary feature set
#:   "exclude"    -> deliberately not used (with a written reason)
#:   "quarantine" -> withheld from task A because its availability timestamp is after T0 or
#:                   its missingness is outcome-dependent; retained only for the leakage
#:                   ablation ladder and for the (unidentified) task B
#:   "audit_only" -> protected attribute: never a model input, always a fairness dimension
ADMISSIBILITY: dict[str, dict[str, Any]] = {
    "ID": dict(
        source="application identifier", available_at="T0",
        business_meaning="row key", admissible_A=False, decision="exclude",
        rationale="Identifier; carries no credit information and would encourage memorisation.",
    ),
    "year": dict(
        source="snapshot year", available_at="T0",
        business_meaning="vintage label", admissible_A=False, decision="exclude",
        rationale="Constant (2019) in every row. Excluded, and the single-vintage limitation is "
        "reported explicitly rather than hidden by 'feature selection'.",
    ),
    "loan_limit": dict(
        source="application", available_at="T0",
        business_meaning="conforming (cf) vs non-conforming (ncf) loan limit", admissible_A=True,
        decision="use", rationale="Known at application.",
    ),
    "Gender": dict(
        source="application", available_at="T0",
        business_meaning="borrower gender / joint application flag", admissible_A=False,
        decision="audit_only",
        rationale="Protected attribute. Excluded from model inputs by default; used for the "
        "fairness audit and the include-vs-exclude sensitivity only. See fairness.py.",
    ),
    "age": dict(
        source="application", available_at="T0",
        business_meaning="borrower age band", admissible_A=False, decision="audit_only",
        rationale="Protected attribute. Same governance as Gender; used as a fairness dimension "
        "only.",
    ),
    "approv_in_adv": dict(
        source="application", available_at="T0", business_meaning="pre-approval in advance",
        admissible_A=True, decision="use", rationale="Known at application.",
    ),
    "loan_type": dict(
        source="application", available_at="T0", business_meaning="loan product type (type1-3)",
        admissible_A=True, decision="use", rationale="Product attribute known at application.",
    ),
    "loan_purpose": dict(
        source="application", available_at="T0", business_meaning="stated purpose (p1-p4)",
        admissible_A=True, decision="use", rationale="Stated by the applicant at T0.",
    ),
    "Credit_Worthiness": dict(
        source="credit bureau", available_at="T0", business_meaning="creditworthiness class (l1/l2)",
        admissible_A=True, decision="use", rationale="Bureau attribute returned with the credit pull.",
    ),
    "open_credit": dict(
        source="credit bureau", available_at="T0", business_meaning="has open credit lines",
        admissible_A=True, decision="use", rationale="Bureau attribute available at T0.",
    ),
    "business_or_commercial": dict(
        source="application", available_at="T0", business_meaning="business/commercial purpose flag",
        admissible_A=True, decision="use", rationale="Known at application.",
    ),
    "loan_amount": dict(
        source="application", available_at="T0", business_meaning="requested exposure (EAD proxy)",
        admissible_A=True, decision="use",
        rationale="Requested at application; also the exposure weight for the cost analysis.",
    ),
    "rate_of_interest": dict(
        source="pricing engine", available_at="AFTER T0 (quoted post-decision)",
        business_meaning="quoted interest rate", admissible_A=False, decision="quarantine",
        rationale="Pricing field set after the credit decision. In this file it is missing for "
        "99.45% of defaults vs 0.00% of non-defaults (missing=>default rule accuracy 99.87%): "
        "an outcome-dependent missingness channel that leaks the label.",
    ),
    "Interest_rate_spread": dict(
        source="pricing engine", available_at="AFTER T0 (quoted post-decision)",
        business_meaning="spread over benchmark rate", admissible_A=False, decision="quarantine",
        rationale="Missing for 36,639/36,639 defaults (100.00%) and 0/112,031 non-defaults "
        "(0.00%): the rule 'missing => default' is 100% accurate on all 148,670 rows. Textbook "
        "label leakage; quarantined.",
    ),
    "Upfront_charges": dict(
        source="pricing engine", available_at="AFTER T0 (quoted post-decision)",
        business_meaning="upfront fees", admissible_A=False, decision="quarantine",
        rationale="Missing for 99.58% of defaults vs 2.82% of non-defaults (rule accuracy "
        "97.77%). Outcome-dependent missingness; quarantined.",
    ),
    "term": dict(
        source="application", available_at="T0", business_meaning="requested term in months",
        admissible_A=True, decision="use", rationale="Requested at application.",
    ),
    "Neg_ammortization": dict(
        source="application", available_at="T0", business_meaning="negative amortisation flag",
        admissible_A=True, decision="use", rationale="Product feature known at T0.",
    ),
    "interest_only": dict(
        source="application", available_at="T0", business_meaning="interest-only product flag",
        admissible_A=True, decision="use", rationale="Product feature known at T0.",
    ),
    "lump_sum_payment": dict(
        source="application", available_at="T0", business_meaning="lump-sum payment product flag",
        admissible_A=True, decision="use", rationale="Product feature known at T0.",
    ),
    "property_value": dict(
        source="valuation", available_at="T0", business_meaning="appraised property value",
        admissible_A=True, decision="exclude",
        rationale="Exactly derivable from loan_amount and LTV: LTV == 100 * loan_amount / "
        "property_value holds for all 133,572 rows where both are present (max absolute "
        "difference 0.0). Keeping all three triple-counts one piece of information and splits "
        "importance across twins; loan_amount (exposure) and LTV (risk ratio) are retained and "
        "property_value is measured in an ablation rung.",
    ),
    "construction_type": dict(
        source="property", available_at="T0", business_meaning="construction type (sb/mh)",
        admissible_A=True, decision="use",
        rationale="Property attribute known at T0; the 'mh' level has only 33 rows (a "
        "memorisable rare level) and is folded by a train-fitted minimum-count rule.",
    ),
    "occupancy_type": dict(
        source="property", available_at="T0", business_meaning="occupancy type (pr/ir/sr)",
        admissible_A=True, decision="use", rationale="Property attribute known at T0.",
    ),
    "Secured_by": dict(
        source="property", available_at="T0", business_meaning="collateral (home/land)",
        admissible_A=True, decision="use", rationale="Collateral type known at T0.",
    ),
    "total_units": dict(
        source="property", available_at="T0", business_meaning="number of units (1U-4U)",
        admissible_A=True, decision="use", rationale="Property attribute known at T0.",
    ),
    "income": dict(
        source="application / income verification", available_at="T0",
        business_meaning="borrower income", admissible_A=True, decision="use",
        rationale="Known at T0. Contains a small block of impossible zeros (income == 0 for 348 "
        "rows of the primary cohort, of which 340 defaulted): treated as invalid -> missing and "
        "imputed from the training median, because a zero-income mortgage applicant is a data "
        "error, not a risk signal.",
    ),
    "credit_type": dict(
        source="credit bureau", available_at="T0",
        business_meaning="credit-bureau data source (CIB / CRIF / EXP / EQUI)", admissible_A=True,
        decision="exclude",
        rationale="A provider identifier, not an applicant attribute. Excluded so the model cannot "
        "learn provider-specific offsets that would not transfer to a new bureau; retained as an "
        "evaluation segment and measured in an ablation rung (contribution is negligible).",
    ),
    "Credit_Score": dict(
        source="credit bureau", available_at="T0", business_meaning="bureau score (500-900)",
        admissible_A=True, decision="use",
        rationale="Available at T0. Kept as the raw score; the previously engineered "
        "credit_score_band truncated at 850 and silently NaN-ed 12.47% of rows, so banding is "
        "tested as an ablation rung with corrected bins instead of being forced into the model.",
    ),
    "co-applicant_credit_type": dict(
        source="credit bureau", available_at="T0", business_meaning="co-applicant bureau source",
        admissible_A=True, decision="use",
        rationale="Known at T0; describes whether a co-applicant was scored at all.",
    ),
    "submission_of_application": dict(
        source="application channel", available_at="T0",
        business_meaning="submitted to institution vs not", admissible_A=True, decision="use",
        rationale="Channel attribute observed at T0.",
    ),
    "LTV": dict(
        source="valuation", available_at="T0", business_meaning="loan-to-value ratio (%)",
        admissible_A=True, decision="use",
        rationale="Standard underwriting ratio available at T0. Contains impossible values (max "
        "7,831%); values outside the documented [1, 200] band are floored/flagged as invalid and "
        "train-fitted capping is applied inside the pipeline.",
    ),
    "Region": dict(
        source="application", available_at="T0", business_meaning="region (North / south / ...)",
        admissible_A=True, decision="use",
        rationale="Known at T0. Source file mixes cases ('North' vs 'south'): canonicalised to "
        "lower case and logged in the repair log.",
    ),
    "Security_Type": dict(
        source="property", available_at="T0", business_meaning="direct/indirect security",
        admissible_A=True, decision="use",
        rationale="Known at T0. Source file contains the misspelling 'Indriect' on 33 rows: "
        "canonicalised to 'indirect' and logged; the level is then folded as rare.",
    ),
    "dtir1": dict(
        source="underwriting", available_at="T0", business_meaning="debt-to-income ratio (%)",
        admissible_A=True, decision="use",
        rationale="Underwriting ratio computed from the application at T0. Missing for 4.75% of "
        "defaults vs 6.97% of non-defaults in the primary cohort - mild and in the *safe* "
        "direction (a missing=>default rule scores 78.90%, well below the 84.00% majority "
        "baseline), so train-fitted median imputation is used.",
    ),
    "Status": dict(
        source="loan performance", available_at="AFTER the outcome window",
        business_meaning="default flag (target)", admissible_A=False, decision="target",
        rationale="The label. Never an input; asserted absent from every feature list in tests.",
    ),
}

TARGET = "Status"
ID_COLUMN = "ID"
PROTECTED_ATTRIBUTES = ("Gender", "age")

#: Feature sets derived from the matrix above (single source of truth for the code).
PRIMARY_FEATURES: tuple[str, ...] = tuple(
    c for c, m in ADMISSIBILITY.items() if m["decision"] == "use"
)
QUARANTINED_FEATURES: tuple[str, ...] = tuple(
    c for c, m in ADMISSIBILITY.items() if m["decision"] == "quarantine"
)
EXCLUDED_FEATURES: tuple[str, ...] = tuple(
    c for c, m in ADMISSIBILITY.items() if m["decision"] == "exclude"
)
AUDIT_ONLY_FEATURES: tuple[str, ...] = tuple(
    c for c, m in ADMISSIBILITY.items() if m["decision"] == "audit_only"
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "loan_amount",
    "income",
    "Credit_Score",
    "LTV",
    "dtir1",
    "term",
)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    f for f in PRIMARY_FEATURES if f not in NUMERIC_FEATURES
)
assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(PRIMARY_FEATURES)
assert not (set(PRIMARY_FEATURES) & set(QUARANTINED_FEATURES))
assert TARGET not in PRIMARY_FEATURES

# --------------------------------------------------------------------------------------
# DATA REPAIR / VALIDITY RULES  (row-wise and stateless; logged in the repair log)
# --------------------------------------------------------------------------------------
#: ``column -> (low, high)``: values outside the closed interval are impossible for the
#: documented business meaning and are mapped to missing instead of being trusted.
INVALID_RANGES: dict[str, tuple[float, float]] = {
    "income": (1e-9, 1e8),          # income == 0 is a data error (348 rows in the primary cohort)
    "LTV": (1.0, 200.0),            # raw max is 7,831%; >200% is not a mortgage LTV
    "dtir1": (0.0, 100.0),
    "Credit_Score": (300.0, 900.0),
    "term": (12.0, 600.0),
    "loan_amount": (1.0, 5e7),
    "property_value": (1.0, 5e8),
}

#: Canonicalisation of source-data spellings/typos. Documented, reversible, and applied
#: before any split so that the same string means the same thing everywhere.
CATEGORY_CANONICALISATION: dict[str, dict[str, str]] = {
    "Region": {"North": "north", "south": "south", "central": "central", "North-East": "north_east"},
    "Security_Type": {"Indriect": "indirect", "direct": "direct"},
}

#: Train-fitted winsorisation quantiles for heavy-tailed monetary fields only. Deliberately
#: *not* applied to Credit_Score / dtir1 / LTV: blanket 1/99% capping of bounded, meaningful
#: ratios destroys exactly the high-risk tail a credit model needs.
WINSORISE: dict[str, tuple[float, float]] = {
    "loan_amount": (0.005, 0.995),
    "income": (0.005, 0.995),
}

#: Minimum number of training rows a categorical level needs to keep its own dummy; rarer
#: levels are folded into ``__RARE__``. Fitted on training data only.
MIN_CATEGORY_COUNT = 50

#: Documented, fixed bins for the credit-score band ablation (cover the full observed
#: 500-900 range so that no row falls outside; the earlier bins stopped at 850 and silently
#: produced 12.47% NaN bands that were then label-encoded as a category).
CREDIT_SCORE_BINS: tuple[float, ...] = (499.5, 580, 620, 660, 700, 740, 780, 820, 850, 900.5)
CREDIT_SCORE_LABELS: tuple[str, ...] = (
    "band_1_500_579", "band_2_580_619", "band_3_620_659", "band_4_660_699",
    "band_5_700_739", "band_6_740_779", "band_7_780_819", "band_8_820_849",
    "band_9_850_900",
)

# --------------------------------------------------------------------------------------
# SPLIT  (gate G3)
# --------------------------------------------------------------------------------------
SPLIT = {
    "train": 0.60,
    "validation": 0.20,
    "test": 0.20,
    "stratified_on": TARGET,
    "seed": SEED,
    "design": "stratified random split",
    "provisional_status": (
        "PROVISIONAL. The file is a single 2019 vintage with unique application IDs and no "
        "borrower key, so no temporal and no grouped split is possible. Random-split numbers "
        "are internal-validation estimates only: they cannot support drift, stability-over-time "
        "or external-validity claims. Temporal validation on multi-vintage data is required "
        "before any production use."
    ),
}

# --------------------------------------------------------------------------------------
# MODEL PROTOCOL  (gates G4)
# --------------------------------------------------------------------------------------
CV = {
    "outer_folds": 3,        # inner CV inside the training split for tuning
    "scoring": "average_precision",   # primary tuning metric (PR-AUC / AP)
    "secondary_scoring": "roc_auc",
    "tie_break_rule": (
        "one-standard-error rule: among candidates whose mean inner-CV AP is within one "
        "standard error of the best, pick the simplest model (fewest effective parameters: "
        "logistic regression < single tree ensemble with fewer trees / shallower depth), and "
        "document the tie."
    ),
}

IMBALANCE_POLICIES = ("none", "class_weight", "smote")
POLICY_ORDER_NOTE = (
    "Imbalance handling is a separate experimental axis, compared for every model family "
    "under an otherwise identical protocol (same cohort, features, split, tuning budget, "
    "scoring). Synthetic rows are only generated inside the training folds."
)

CALIBRATION_METHODS = ("none", "platt", "isotonic")

# --------------------------------------------------------------------------------------
# DECISION POLICY: costs and capacity  (gate G6)
# --------------------------------------------------------------------------------------
#: Unit-cost view: a missed default costs ``1.0``; a false alarm costs ``1/ratio``.
#: The grid is mandated by the review protocol (FN:FP in {1,2,5,10,20}).
COST_RATIOS: tuple[int, ...] = (1, 2, 5, 10, 20)
#: Ratio used to freeze the deployed threshold. 5:1 is the documented base-case policy
#: for a mortgage review queue (a missed default is materially worse than one extra review).
PRIMARY_COST_RATIO = 5

#: Exposure-weighted view, stated as explicit assumptions so a reviewer can replace them.
EXPOSURE_COST_ASSUMPTIONS = {
    "EAD": "loan_amount (requested principal), used as the exposure proxy",
    "LGD": 0.45,
    "LGD_note": "Conservative unsecured-style LGD; mortgage work-out LGDs are typically lower. "
                "Sensitivity at LGD = 0.25 is reported alongside.",
    "review_cost": 250.0,
    "review_cost_note": "Fully-loaded cost of one manual underwriting review, in the same "
                        "currency unit as loan_amount (approximately 250).",
    "margin_forgone_on_false_alarm": 0.006,
    "margin_note": "0.6% of principal of net interest margin forgone when a good application "
                   "is declined or delayed.",
    "currency": "unnormalised source units (the dataset's loan_amount scale)",
}

#: Operational capacity constraint: the review queue can absorb at most this share of
#: applications. Used as the alternative threshold rule (capacity-constrained variant).
REVIEW_CAPACITY = 0.25

THRESHOLD_POLICY = {
    "selected_on": "validation probabilities of the selected calibrated model",
    "rule": (
        "Minimise expected cost per applicant at FN:FP = {ratio}:1 on the validation split, "
        "then freeze the numeric threshold. Reported sensitivities: the full FN:FP grid and a "
        "capacity-constrained variant (flag rate <= {cap:.0%})."
    ).format(ratio=PRIMARY_COST_RATIO, cap=REVIEW_CAPACITY),
    "default_0_5_is_not_a_policy": (
        "The 0.5 cut-off is reported only as a reference point, never as the decision rule."
    ),
}

# --------------------------------------------------------------------------------------
# FAIRNESS  (gate G7)
# --------------------------------------------------------------------------------------
FAIRNESS = {
    "excluded_from_model": list(PROTECTED_ATTRIBUTES),
    "justification": (
        "Gender and age are excluded from model inputs by default: they are protected "
        "attributes, and including them would require a written legal justification plus a "
        "demonstrated performance need that a proxy audit does not support. They are retained "
        "as audit dimensions, and an include-vs-exclude sensitivity is reported."
    ),
    "audit_dimensions": {"Gender": ["Female", "Joint", "Male", "Sex Not Available"],
                         "age": ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", ">74"]},
    "min_group_size": 200,
    "proxy_review_targets": ["Gender == 'Female'", "age in ('<25','25-34')",
                              "Gender == 'Sex Not Available'", "age in ('65-74','>74')"],
    "legal_review": (
        "This report is not legal advice. The fairness pack must be routed to legal/compliance "
        "before any use in a live decision, and worked-example testing (identical applications "
        "differing only in a protected attribute) is required before deployment."
    ),
}

# --------------------------------------------------------------------------------------
# ABLATION LADDER  (gate G2, experiment E6)
# --------------------------------------------------------------------------------------
#: Each rung is (id, label, feature columns). Rungs are evaluated under one fixed protocol
#: (LightGBM, same split, same preprocessing factory) so that only the feature set changes.
#: Any rung above the "clean" line is a leakage demonstration, not a performance claim.
ABLATION_LADDER: tuple[dict[str, Any], ...] = (
    dict(
        rung="L0_all_fields",
        label="All candidate fields incl. pricing trio, Gender, age (ID/year dropped as in the original notebook)",
        features=tuple(c for c in ADMISSIBILITY if c not in (TARGET, ID_COLUMN, "year")),
        leakage_status="contaminated",
        purpose="Reproduces the original 1.0000 ROC-AUC artefact and shows why it is not a result.",
    ),
    dict(
        rung="L1_minus_spread",
        label="All fields minus Interest_rate_spread",
        features=tuple(c for c in ADMISSIBILITY
                       if c not in (TARGET, ID_COLUMN, "year", "Interest_rate_spread")),
        leakage_status="contaminated",
        purpose="Shows the second missingness channel (rate_of_interest / Upfront_charges) "
                "is sufficient on its own to reconstruct the label.",
    ),
    dict(
        rung="L2_minus_pricing_trio",
        label="All fields minus the three pricing fields",
        features=tuple(
            c for c in ADMISSIBILITY
            if c not in (TARGET, ID_COLUMN, "year",
                         "Interest_rate_spread", "rate_of_interest", "Upfront_charges")
        ),
        leakage_status="contaminated",
        purpose="Isolates the EQUI / property_value / LTV / dtir1 missingness spikes that remain.",
    ),
    dict(
        rung="L3_minus_segment_and_spikes",
        label="Pricing-free, plus credit_type / property_value / LTV / dtir1 removed",
        features=tuple(
            c for c in ADMISSIBILITY
            if c not in (
                TARGET, ID_COLUMN, "year",
                "Interest_rate_spread", "rate_of_interest", "Upfront_charges",
                "credit_type", "property_value", "LTV", "dtir1",
            )
        ),
        leakage_status="clean",
        purpose="First rung with no known single-field or spike channel (lean set).",
    ),
    dict(
        rung="L4_primary",
        label="Primary pre-decision feature set (this project's feature policy)",
        features=PRIMARY_FEATURES,
        leakage_status="clean",
        purpose="The deployed set: adds back the adjudicated LTV / dtir1 (complete in the "
                "primary cohort) and keeps the audit-only and quarantined fields out.",
    ),
)

# --------------------------------------------------------------------------------------
# Extra (non-primary) feature engineering candidates, tested as ablations only
# --------------------------------------------------------------------------------------
ENGINEERED_CANDIDATES: dict[str, str] = {
    "credit_score_band": "Fixed documented bins over 500-900 (no NaN band); tested as an "
                         "ablation rung, not forced into the primary set.",
    "loan_to_income": "loan_amount / income with income floored at 1; tested as an ablation rung.",
    "property_value": "Retained column used to prove the LTV duplicate in the ablation.",
    "credit_type": "Bureau-source identifier; measured, then excluded from the primary set.",
}

#: Titles used across figures/report so that naming stays consistent.
TITLE = "Mortgage Loan Default — Application Scoring at the Credit Decision (Task A)"
SHORT_TITLE = "loan-default-prediction"


def as_dict() -> dict[str, Any]:
    """Serialise the frozen configuration for the model card."""
    return {
        "task": TASK,
        "task_definition": TASK_DEFINITION,
        "primary_cohort": {
            "name": PRIMARY_COHORT_NAME,
            "description": PRIMARY_COHORT_DESCRIPTION,
        },
        "cohorts": COHORTS,
        "admissibility": ADMISSIBILITY,
        "features": {
            "primary": list(PRIMARY_FEATURES),
            "numeric": list(NUMERIC_FEATURES),
            "categorical": list(CATEGORICAL_FEATURES),
            "quarantined": list(QUARANTINED_FEATURES),
            "excluded": list(EXCLUDED_FEATURES),
            "audit_only": list(AUDIT_ONLY_FEATURES),
        },
        "invalid_ranges": INVALID_RANGES,
        "category_canonicalisation": CATEGORY_CANONICALISATION,
        "winsorise": WINSORISE,
        "min_category_count": MIN_CATEGORY_COUNT,
        "credit_score_bins": {"bins": list(CREDIT_SCORE_BINS), "labels": list(CREDIT_SCORE_LABELS)},
        "split": SPLIT,
        "cv": CV,
        "imbalance_policies": list(IMBALANCE_POLICIES),
        "calibration_methods": list(CALIBRATION_METHODS),
        "cost_policy": {
            "ratios": list(COST_RATIOS),
            "primary_ratio": PRIMARY_COST_RATIO,
            "exposure_assumptions": EXPOSURE_COST_ASSUMPTIONS,
            "review_capacity": REVIEW_CAPACITY,
            "threshold_policy": THRESHOLD_POLICY,
        },
        "fairness": FAIRNESS,
        "seed": SEED,
        "bootstrap_resamples": N_BOOTSTRAP,
        "expected_raw_sha256": EXPECTED_RAW_SHA256,
    }
