#!/usr/bin/env python
"""Score a single raw application with the shipped artifact.

This is the demonstration that the deployed object is usable by someone who did not build it:
you hand it a raw record (the documented input schema, missing values allowed) and get back a
calibrated probability of default and the frozen approve/refer decision.

Usage
-----
    python scripts/score_one_record.py                    # built-in example record
    python scripts/score_one_record.py --json my.json     # one record, or a list of records
    python scripts/score_one_record.py --csv batch.csv    # a batch of raw rows
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_default import config  # noqa: E402
from loan_default.artifacts import ScoringArtifact, score_records  # noqa: E402

EXAMPLE_RECORD = {
    "loan_limit": "cf",
    "approv_in_adv": "nopre",
    "loan_type": "type1",
    "loan_purpose": "p3",
    "Credit_Worthiness": "l1",
    "open_credit": "nopc",
    "business_or_commercial": "nob/c",
    "loan_amount": 300000.0,
    "term": 360.0,
    "Neg_ammortization": "not_neg",
    "interest_only": "not_int",
    "lump_sum_payment": "not_lpsm",
    "property_value": None,
    "construction_type": "sb",
    "occupancy_type": "pr",
    "Secured_by": "home",
    "total_units": "1U",
    "income": 5400.0,
    "credit_type": "CIB",
    "Credit_Score": 712.0,
    "co-applicant_credit_type": "CIB",
    "submission_of_application": "to_inst",
    "LTV": 78.5,
    "Region": "north",
    "Security_Type": "direct",
    "dtir1": None,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="path to a JSON record or list of records")
    parser.add_argument("--csv", type=Path, help="path to a CSV file of raw rows")
    args = parser.parse_args()

    artifact = ScoringArtifact.load()
    if args.json:
        payload = json.loads(args.json.read_text(encoding="utf-8"))
    elif args.csv:
        payload = pd.read_csv(args.csv)
    else:
        payload = EXAMPLE_RECORD
        print("No input given: scoring the built-in example record.\n")

    results = score_records(payload, artifact=artifact)
    frame = pd.DataFrame(results)

    print(f"Model family      : {artifact.metadata.get('model_family')} "
          f"{artifact.metadata.get('model_params')}")
    print(f"Calibration       : {artifact.calibrator.describe()}")
    print(f"Frozen threshold  : {artifact.threshold:.6f} "
          f"(FN:FP {artifact.cost_ratio}:1, chosen on validation cost)\n")
    with pd.option_context("display.width", 120, "display.max_columns", 20):
        print(frame.to_string(index=False))
    print(
        "\nReminder: this score prioritises a human review queue. It is not an automated "
        "credit decision and carries no adverse-action reason codes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
