# Rebuild audit — what was wrong in v0, and what changed

This document is the bridge between the original notebook (`loan_default_prediction.ipynb`, 44
cells, 30 code cells, zero committed outputs) and the current pipeline. For each defect: the
evidence that established it, and the specific change in this repository. Severity is stated
explicitly, because three different classes of problem are routinely conflated:

* **V** = validity of the data/task (the label is reconstructible from the inputs);
* **H** = protocol hygiene (something was fitted or selected on the wrong rows);
* **I** = inference validity (a claim the experiment cannot support).

| # | Defect in v0 | Evidence | Class | Change in this repository |
|---|---|---|---|---|
| 1 | Pricing fields leak the label through missingness | `Interest_rate_spread` missing for 36,639/36,639 defaults and 0/112,031 non-defaults; the rule "missing ⇒ default" is 100% accurate on 148,670 rows | V | The pricing trio is **quarantined** (`config.QUARANTINED_FEATURES`), enforced by `features.assert_feature_safety()`, measured by the ablation ladder in `scripts/02_ablation.py`, and impossible to add without an explicit flag that only the ladder uses |
| 2 | `EQUI` segment silently pooled with the rest | 15,298 rows, default rate 99.99%, `property_value`/`LTV` ≈98.7% missing, `dtir1` ≈100% missing; excluding it the prevalence drops to 16.00% | V | Cohorted out of the primary population, reported as its own segment with its own denominator, and shown to inflate ROC-AUC from 0.8246 to 0.8994 if pooled |
| 3 | Global median/mode imputation before the split | notebook cell 16 imputes on all 148,670 rows; every default then receives the same `Interest_rate_spread` spike (0.3904) | V + H | All fitted statistics moved inside a `Pipeline`; `tests/test_no_fitted_leakage.py` asserts that adding extra rows cannot change any learned statistic |
| 4 | Blanket 1st/99th percentile capping of every numeric column | applied to `Credit_Score`, `term`, `dtir1`, `LTV` — bounded, meaningful risk ratios | H | Winsorisation restricted to the two heavy-tailed monetary fields (`config.WINSORISE`), fitted on train only, and deliberately **not** applied to bounded ratios |
| 5 | `LabelEncoder` on 22 nominal variables | alphabetical integers fed to logistic regression as quantities and to trees as ordinal axes | H | One-hot with train-fitted rare-level folding and `handle_unknown="ignore"`; unseen levels cannot crash scoring. The only ordered variable (`age`) is used as an audit dimension, not a model input |
| 6 | SMOTE applied only to logistic regression, class weights only to trees | train 118,936 → 179,250 synthetic rows for LR; trees got `class_weight`/`scale_pos_weight` on unscaled data | H | Imbalance policy is its **own experimental axis**, compared for every family under an otherwise identical protocol (`scripts/03_train.py`, §6.4 of the report). Result: `none` wins on both PR-AUC and Brier |
| 7 | `loan_to_value` presented as feature engineering | correlation with the supplied `LTV` is 0.9999999999999998 and the maximum absolute difference is 4.95e-08 (floating-point only) on all 133,572 comparable rows | I | Verified in `data.is_duplicate_of_ltv()`, asserted in tests, and adjudicated in the engineered-feature table: `property_value` is dropped, `loan_amount` + `LTV` retained |
| 8 | `credit_score_band` silently discarded the best borrowers | bins end at 850 while `Credit_Score` reaches 900: 18,532 rows (12.47%) became NaN and the string `"nan"` was label-encoded as a band | H | Fixed documented bins covering 500-900 with an assertion that no unintended NaN can appear; the band is then *measured* (`Δ ROC-AUC = -0.0005`) and not adopted because the raw score already carries the information |
| 9 | Model comparison sorted by **test** ROC-AUC | the "best model" was declared after looking at the test split; `GridSearchCV` reported a saturated CV score of 1.0000 on leaked features, so tie-breaking was arbitrary | I | Nested tuning on the training split (average precision), a documented one-standard-error tie-break, and a test split opened exactly once (`artifacts/LOCKED_TEST_EVALUATIONS.json`) |
| 10 | Every model judged at the 0.5 threshold | no calibration, no cost analysis; SMOTE logistic regression reached accuracy 0.72 against a 0.754 majority baseline | V of the decision | Cost-based threshold selected on validation at FN:FP 5:1, with sensitivity over {1,2,5,10,20}:1 and a capacity-constrained variant; calibration compared via cross-fitting inside validation |
| 11 | Interpretation contradicted the fitted model | the saved model's gain importance was 0.992 for `Interest_rate_spread`, while the README named credit score, LTV, LTI and interest rate as the drivers | I | Explanations re-derived on a leakage-free model: grouped permutation importance (two seeds, rank stability reported) and SHAP on validation. Narrative claims are generated from those outputs and a test fails if the README block and results disagree |
| 12 | Three disconnected pickles could not form a scorer | applying `feature_scaler.pkl` (fitted for the LR path) to the tree model collapsed predictions to all-zero (accuracy 0.7535, recall 0.0000, ROC-AUC 0.6104) | H | One `ScoringArtifact` (pipeline + calibrator + threshold + schema + metadata) with a raw-record API; there is no separate scaler file, so the misuse is not expressible; round-trip and misuse tests in `tests/test_artifact.py` |
| 13 | Fairness was ignored | Gender and age were direct model inputs with no subgroup analysis | V of the claim | Protected attributes excluded from inputs, justified with a measured include-vs-exclude sensitivity (Δ ROC-AUC = +0.0014, within seed noise), and a full subgroup audit, proxy review and remediation log published |
| 14 | The repository did not reproduce as documented | no `data/`, no `notebooks/`, no `models/`; a placeholder clone URL; a usage path that did not exist; zero notebook outputs; warnings globally suppressed | H | Real paths, a Makefile target per step, committed run logs, a hash-verified data contract, executed notebooks, warnings left visible, and a CI workflow that runs the tests |
| 15 | No baselines, no uncertainty, no segments | no prevalence baseline, no confidence intervals, no per-segment view | I | Prevalence baseline in every comparison, stratified bootstrap CIs on every headline metric, five-seed stability, and segment tables with denominators |

## What was preserved from v0

The rebuild deliberately keeps what was sound rather than rewriting for the sake of it:

* **Pinned requirements** → upgraded to a full `requirements.lock` and recorded in the model card.
* **Stratified splitting intent** → kept, but labelled *provisional* because the data support no
  temporal or grouped design.
* **Multiple model families** → kept (logistic regression, random forest, XGBoost, LightGBM) and
  given one shared protocol; logistic regression is still the interpretable benchmark.
* **Grid-search structure** → kept, moved onto the training split with a PR-AUC objective and a
  documented tie-break.
* **SHAP intent** → kept, moved onto validation data and onto a leakage-free model.
* **Artifact-saving intent** → kept, but as a single composable object with a model card.

## How to verify any line of this table

```bash
python scripts/01_audit.py       # defects 1, 2, 7, 8 and the data contract
python scripts/02_ablation.py    # defect 3 (placement), the ladder, the engineered-feature table
python scripts/03_train.py       # defects 6, 9, 10
python scripts/05_fairness_explain.py   # defects 11, 13
pytest -q                        # defect 12 and 14 as executable assertions
```

Every claim above is printed by one of those commands and stored in `results/`.
