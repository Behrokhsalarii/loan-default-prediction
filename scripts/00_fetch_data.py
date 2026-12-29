#!/usr/bin/env python
"""Step 00 - fetch and verify the raw dataset (documented provenance).

The dataset is the Kaggle "Loan Default" file (``yasserh/loan-default-dataset``,
``Loan_Default.csv``, 148,670 x 34).  A byte-identical mirror is used here so that a clean
clone can be reproduced without Kaggle credentials; the SHA-256 in ``config`` is the contract.

Usage
-----
    python scripts/00_fetch_data.py            # download if missing, then verify
    python scripts/00_fetch_data.py --check    # verify only, never download
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.utils import get_logger, sha256_file, utc_note  # noqa: E402

logger = get_logger("fetch")

MIRRORS = (
    "https://raw.githubusercontent.com/MD123KHAN/Bank-Loan-Default-Prediction/main/Loan_Default.csv",
)
PRIMARY_SOURCE = "https://www.kaggle.com/datasets/yasserh/loan-default-dataset"

PROVENANCE_TEMPLATE = """# Data provenance — `data/raw/Loan_Default.csv`

| Field | Value |
|---|---|
| Primary source | {primary} |
| Dataset name | Loan Default (`Loan_Default.csv`) |
| Distribution mirror used for this run | {mirror} |
| Retrieval date (UTC) | {retrieved} |
| Rows x columns | 148,670 x 34 |
| SHA-256 | `{sha}` |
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
"""


def download(url: str, destination: Path) -> None:
    logger.info("Downloading %s", url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as fh:
        shutil.copyfileobj(response, fh)
    logger.info("Downloaded %.1f MB", destination.stat().st_size / 1e6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify only, do not download")
    args = parser.parse_args()

    target = config.RAW_PATH
    if not target.exists():
        if args.check:
            logger.error("Raw file missing at %s (--check does not download).", target)
            return 1
        last_error: Exception | None = None
        for mirror in MIRRORS:
            try:
                download(mirror, target)
                break
            except Exception as exc:  # pragma: no cover - network dependent
                last_error = exc
                logger.warning("Mirror failed (%s): %s", mirror, exc)
        else:
            logger.error("All mirrors failed. Last error: %s", last_error)
            logger.error("Download manually from %s and place it at %s", PRIMARY_SOURCE, target)
            return 1

    digest = sha256_file(target)
    if digest != config.EXPECTED_RAW_SHA256:
        logger.error("SHA-256 mismatch.\n  expected %s\n  actual   %s",
                     config.EXPECTED_RAW_SHA256, digest)
        logger.error("Refusing to continue: every number in the report is conditioned on this hash.")
        return 2

    provenance = Path(config.DATA_RAW) / "provenance.md"
    provenance.write_text(
        PROVENANCE_TEMPLATE.format(
            primary=PRIMARY_SOURCE,
            mirror=MIRRORS[0],
            retrieved=utc_note(),
            sha=digest,
        ),
        encoding="utf-8",
    )
    logger.info("Verified SHA-256 %s", digest)
    logger.info("Wrote %s", provenance)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
