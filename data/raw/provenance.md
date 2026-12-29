# Data provenance — `data/raw/Loan_Default.csv`

| Field | Value |
|---|---|
| Primary source | https://www.kaggle.com/datasets/yasserh/loan-default-dataset |
| Dataset name | Loan Default (`Loan_Default.csv`) |
| Distribution mirror used for this run | https://raw.githubusercontent.com/MD123KHAN/Bank-Loan-Default-Prediction/main/Loan_Default.csv |
| Retrieval date (UTC) | 2026-12-29T15:40:00Z |
| Rows x columns | 148,670 x 34 |
| SHA-256 | `830ca26397cdacb3b6da260c26099cb3bbc51415ec6113ca6b4792f8eb985660` |
| Grain | one row per mortgage application (`ID` unique, 0 duplicate rows) |
| Vintage | `year == 2019` for every row (single snapshot) |
| Target | `Status` — 1 = defaulted / charged off, 0 = did not default |
| Prevalence | 36,639 / 148,670 = 24.64% (16.00% in the non-EQUI primary cohort) |
| Licence / access | The Kaggle dataset page publishes the dataset under a CC0 1.0 public-domain dedication. This claim was verified on the dataset page, not against a signed licence deed: confirm before commercial redistribution. |
| Redistribution here | Included so that a clean clone reproduces every reported number without credentials. |

## How to regenerate

```bash
python scripts/00_fetch_data.py        # downloads the mirror and verifies the hash
# or, with Kaggle credentials:
#   kaggle datasets download -d yasserh/loan-default-dataset && unzip Loan_Default.csv
```

The pipeline refuses to run if the file's SHA-256 differs from
`config.EXPECTED_RAW_SHA256`; a different file means different numbers and therefore a new
release of this report.

## Known source-data defects (documented, not hidden)

* `Interest_rate_spread` is missing for 100.00% of defaults and 0.00% of non-defaults
  (label leakage through missingness; the field is quarantined — see the admissibility matrix).
* `rate_of_interest` (99.45% vs 0.00%) and `Upfront_charges` (99.58% vs 2.82%) show the same
  outcome-dependent mechanism.
* `credit_type == 'EQUI'` (15,298 rows, 10.29%) is an incomplete-application artifact with a
  99.99% default rate; it is excluded from the primary cohort and reported separately.
* Impossible values: `income == 0` (1,260 rows), `LTV` up to 7,831%, one `rate_of_interest == 0`,
  `Credit_Score` above 850 (18,532 rows), category typos (`Security_Type == 'Indriect'`) and
  inconsistent casing in `Region`.
