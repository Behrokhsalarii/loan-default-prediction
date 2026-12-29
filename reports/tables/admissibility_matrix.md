# Feature-timestamp admissibility matrix

A field is admissible only if its availability timestamp relative to T0 is documented. Decision keys: `use` (primary feature set), `exclude` (deliberate, with reason), `quarantine` (post-decision or outcome-dependent missingness — withheld from task A), `audit_only` (protected attribute, never a model input), `target`.

| Column                    | Source                            | Available at                    | Business meaning                                    | Task A admissible | Decision   |
|---------------------------|-----------------------------------|---------------------------------|-----------------------------------------------------|-------------------|------------|
| ID                        | application identifier            | T0                              | row key                                             | no                | exclude    |
| year                      | snapshot year                     | T0                              | vintage label                                       | no                | exclude    |
| loan_limit                | application                       | T0                              | conforming (cf) vs non-conforming (ncf) loan limit  | yes               | use        |
| Gender                    | application                       | T0                              | borrower gender / joint application flag            | no                | audit_only |
| age                       | application                       | T0                              | borrower age band                                   | no                | audit_only |
| approv_in_adv             | application                       | T0                              | pre-approval in advance                             | yes               | use        |
| loan_type                 | application                       | T0                              | loan product type (type1-3)                         | yes               | use        |
| loan_purpose              | application                       | T0                              | stated purpose (p1-p4)                              | yes               | use        |
| Credit_Worthiness         | credit bureau                     | T0                              | creditworthiness class (l1/l2)                      | yes               | use        |
| open_credit               | credit bureau                     | T0                              | has open credit lines                               | yes               | use        |
| business_or_commercial    | application                       | T0                              | business/commercial purpose flag                    | yes               | use        |
| loan_amount               | application                       | T0                              | requested exposure (EAD proxy)                      | yes               | use        |
| rate_of_interest          | pricing engine                    | AFTER T0 (quoted post-decision) | quoted interest rate                                | no                | quarantine |
| Interest_rate_spread      | pricing engine                    | AFTER T0 (quoted post-decision) | spread over benchmark rate                          | no                | quarantine |
| Upfront_charges           | pricing engine                    | AFTER T0 (quoted post-decision) | upfront fees                                        | no                | quarantine |
| term                      | application                       | T0                              | requested term in months                            | yes               | use        |
| Neg_ammortization         | application                       | T0                              | negative amortisation flag                          | yes               | use        |
| interest_only             | application                       | T0                              | interest-only product flag                          | yes               | use        |
| lump_sum_payment          | application                       | T0                              | lump-sum payment product flag                       | yes               | use        |
| property_value            | valuation                         | T0                              | appraised property value                            | yes               | exclude    |
| construction_type         | property                          | T0                              | construction type (sb/mh)                           | yes               | use        |
| occupancy_type            | property                          | T0                              | occupancy type (pr/ir/sr)                           | yes               | use        |
| Secured_by                | property                          | T0                              | collateral (home/land)                              | yes               | use        |
| total_units               | property                          | T0                              | number of units (1U-4U)                             | yes               | use        |
| income                    | application / income verification | T0                              | borrower income                                     | yes               | use        |
| credit_type               | credit bureau                     | T0                              | credit-bureau data source (CIB / CRIF / EXP / EQUI) | yes               | exclude    |
| Credit_Score              | credit bureau                     | T0                              | bureau score (500-900)                              | yes               | use        |
| co-applicant_credit_type  | credit bureau                     | T0                              | co-applicant bureau source                          | yes               | use        |
| submission_of_application | application channel               | T0                              | submitted to institution vs not                     | yes               | use        |
| LTV                       | valuation                         | T0                              | loan-to-value ratio (%)                             | yes               | use        |
| Region                    | application                       | T0                              | region (North / south / ...)                        | yes               | use        |
| Security_Type             | property                          | T0                              | direct/indirect security                            | yes               | use        |
| dtir1                     | underwriting                      | T0                              | debt-to-income ratio (%)                            | yes               | use        |
| Status                    | loan performance                  | AFTER the outcome window        | default flag (target)                               | no                | target     |

## Rationale per column

**ID** — decision `exclude`. Identifier; carries no credit information and would encourage memorisation.

**year** — decision `exclude`. Constant (2019) in every row. Excluded, and the single-vintage limitation is reported explicitly rather than hidden by 'feature selection'.

**loan_limit** — decision `use`. Known at application.

**Gender** — decision `audit_only`. Protected attribute. Excluded from model inputs by default; used for the fairness audit and the include-vs-exclude sensitivity only. See fairness.py.

**age** — decision `audit_only`. Protected attribute. Same governance as Gender; used as a fairness dimension only.

**approv_in_adv** — decision `use`. Known at application.

**loan_type** — decision `use`. Product attribute known at application.

**loan_purpose** — decision `use`. Stated by the applicant at T0.

**Credit_Worthiness** — decision `use`. Bureau attribute returned with the credit pull.

**open_credit** — decision `use`. Bureau attribute available at T0.

**business_or_commercial** — decision `use`. Known at application.

**loan_amount** — decision `use`. Requested at application; also the exposure weight for the cost analysis.

**rate_of_interest** — decision `quarantine`. Pricing field set after the credit decision. In this file it is missing for 99.45% of defaults vs 0.00% of non-defaults (missing=>default rule accuracy 99.87%): an outcome-dependent missingness channel that leaks the label.

**Interest_rate_spread** — decision `quarantine`. Missing for 36,639/36,639 defaults (100.00%) and 0/112,031 non-defaults (0.00%): the rule 'missing => default' is 100% accurate on all 148,670 rows. Textbook label leakage; quarantined.

**Upfront_charges** — decision `quarantine`. Missing for 99.58% of defaults vs 2.82% of non-defaults (rule accuracy 97.77%). Outcome-dependent missingness; quarantined.

**term** — decision `use`. Requested at application.

**Neg_ammortization** — decision `use`. Product feature known at T0.

**interest_only** — decision `use`. Product feature known at T0.

**lump_sum_payment** — decision `use`. Product feature known at T0.

**property_value** — decision `exclude`. Exactly derivable from loan_amount and LTV: LTV == 100 * loan_amount / property_value holds for all 133,572 rows where both are present (max absolute difference 0.0). Keeping all three triple-counts one piece of information and splits importance across twins; loan_amount (exposure) and LTV (risk ratio) are retained and property_value is measured in an ablation rung.

**construction_type** — decision `use`. Property attribute known at T0; the 'mh' level has only 33 rows (a memorisable rare level) and is folded by a train-fitted minimum-count rule.

**occupancy_type** — decision `use`. Property attribute known at T0.

**Secured_by** — decision `use`. Collateral type known at T0.

**total_units** — decision `use`. Property attribute known at T0.

**income** — decision `use`. Known at T0. Contains a small block of impossible zeros (income == 0 for 348 rows of the primary cohort, of which 340 defaulted): treated as invalid -> missing and imputed from the training median, because a zero-income mortgage applicant is a data error, not a risk signal.

**credit_type** — decision `exclude`. A provider identifier, not an applicant attribute. Excluded so the model cannot learn provider-specific offsets that would not transfer to a new bureau; retained as an evaluation segment and measured in an ablation rung (contribution is negligible).

**Credit_Score** — decision `use`. Available at T0. Kept as the raw score; the previously engineered credit_score_band truncated at 850 and silently NaN-ed 12.47% of rows, so banding is tested as an ablation rung with corrected bins instead of being forced into the model.

**co-applicant_credit_type** — decision `use`. Known at T0; describes whether a co-applicant was scored at all.

**submission_of_application** — decision `use`. Channel attribute observed at T0.

**LTV** — decision `use`. Standard underwriting ratio available at T0. Contains impossible values (max 7,831%); values outside the documented [1, 200] band are floored/flagged as invalid and train-fitted capping is applied inside the pipeline.

**Region** — decision `use`. Known at T0. Source file mixes cases ('North' vs 'south'): canonicalised to lower case and logged in the repair log.

**Security_Type** — decision `use`. Known at T0. Source file contains the misspelling 'Indriect' on 33 rows: canonicalised to 'indirect' and logged; the level is then folded as rare.

**dtir1** — decision `use`. Underwriting ratio computed from the application at T0. Missing for 4.75% of defaults vs 6.97% of non-defaults in the primary cohort - mild and in the *safe* direction (a missing=>default rule scores 78.90%, well below the 84.00% majority baseline), so train-fitted median imputation is used.

**Status** — decision `target`. The label. Never an input; asserted absent from every feature list in tests.
