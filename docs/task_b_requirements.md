# What it would take to model funded-loan performance (Task B)

## The problem

Task B asks a different question from Task A:

| | Task A (this repository) | Task B (not built) |
|---|---|---|
| Question | Will this application default? | Given that a loan was funded, how will it perform? |
| Prediction point | T0 = the credit decision | T0 = origination (or later, for early-warning) |
| Population | all complete applications | funded loans with an observed outcome window |
| Pricing fields | **quarantined** (they do not exist yet at T0) | usable in principle — they *are* known at origination |
| Needs | application-time attributes | origination attributes + exposure at default + observation window |

## Why the supplied file cannot support it

1. **Outcome-dependent missingness in the pricing fields.** `Interest_rate_spread` is missing for
   100.00% of defaults and 0.00% of non-defaults. `rate_of_interest` is missing for 99.45% of
   defaults. A field that exists only for borrowers who did not default is not an origination
   attribute in this file; it is a label written in a second place.

2. **The only "pricing-observed" cohort is defined by the leakage channel.** Restricting to rows
   with an observed quoted rate keeps 112,031 non-defaults and 200 defaults — it discards 99.45%
   of the defaults *by construction*. Running the clean pre-decision model on that cohort gives
   ROC-AUC = 1.0000, not because the model is good but because the cohort selection already told
   it the answer (`results/02_ablation.json`, `cohort_sensitivity.pricing_observed`).

3. **No funding flag.** There is no column distinguishing funded from unfunded applications, so the
   funded cohort cannot even be identified, let alone evaluated.

4. **No outcome timing.** No origination date, no maturity date, no last-payment date. Without an
   observation window the target is "defaulted at some point in an unknown horizon", which
   forecloses survival analysis, hazard modelling and any cure/recovery view.

5. **No exposure or recovery information.** Default is binary. Expected loss needs EAD and
   realised recoveries; `loan_amount` is only a requested-exposure proxy.

## The minimum repaired dataset

A file with one row per **funded** loan and these additional fields would unlock Task B:

| Field group | Specific columns | Why |
|---|---|---|
| Key & timing | `loan_id`, `application_date`, `origination_date`, `maturity_date`, `observation_end_date` | defines T0, the outcome horizon and the vintage structure needed for temporal validation |
| Funding outcome | `funded` (bool), `decline_reason` | separates the funded cohort and enables reject-inference work |
| Origination terms | `rate_of_interest`, `interest_rate_spread`, `upfront_charges`, `original_balance`, `product`, `term` | legitimate Task-B features, recorded **before** any outcome is known |
| Performance | `default_flag`, `default_date`, `last_payment_date` | target with a timestamp so the horizon is explicit |
| Exposure & recovery | `ead_at_default`, `lgd`, `recovery_amount`, `recovery_date` | a real expected-loss objective instead of unit costs |
| Borrower key | anonymised `borrower_id` | grouped splits so repeat applications cannot straddle train/test |
| Vintage | `origination_year`, `origination_quarter` | out-of-time validation is the only honest stability test |

## What would change in this repository (and what would not)

* `config.TASK` becomes `"B"` and `config.TASK_DEFINITION` is rewritten with the new T0 and
  horizon; the admissibility matrix would move `rate_of_interest`, `Interest_rate_spread` and
  `Upfront_charges` from `quarantine` to `use`, **with a documented availability timestamp for the
  funded cohort** rather than on faith.
* The split becomes temporal (`train < validation < test` by origination date) and grouped by
  `borrower_id`. `protocol.make_splits` already isolates that decision in one function, and the
  provisional-status caveat in `config.SPLIT` exists precisely so that it can be replaced.
* The cost model stays; only the exposure term gets better (real EAD/LGD instead of assumptions).
* Everything else — the pipeline discipline, the immutability of the test split, the calibration
  study, the fairness pack, the single artifact and the model card — transfers unchanged, because
  none of it was built for this particular file.

Until that data exists, the honest statement is the one this repository makes: **Task B is not
identified on the supplied file**, and no number is reported for it.
