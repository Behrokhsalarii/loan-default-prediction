"""G8/G10 - the prose cannot drift away from the evidence.

These tests parse the committed README results block and the committed result files and fail
if they disagree. They are the mechanical version of "every number in the report is regenerated
by code".
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from loan_default import config
from loan_default.utils import json_load

README = config.ROOT / "README.md"
RESULTS = config.RESULTS


def _readme_text() -> str:
    if not README.exists():
        pytest.skip("README.md not present")
    return README.read_text(encoding="utf-8")


def test_readme_has_the_auto_block():
    text = _readme_text()
    assert "AUTO-RESULTS:START" in text and "AUTO-RESULTS:END" in text, (
        "README.md must carry the generated results block markers so that the numbers cannot be "
        "edited by hand."
    )


def test_readme_headline_numbers_match_the_result_files():
    if not (RESULTS / "04_locked_test.json").exists():
        pytest.skip("Result files not generated yet (run make reproduce).")
    test = json_load(RESULTS / "04_locked_test.json")
    text = _readme_text()

    roc = f"ROC-AUC {test['metrics']['roc_auc']:.4f}"
    pr = f"PR-AUC {test['metrics']['pr_auc']:.4f}"
    assert roc in text, f"README does not contain the locked-test ROC-AUC as reported: {roc}"
    assert pr in text, f"README does not contain the locked-test PR-AUC as reported: {pr}"


def test_readme_artifact_path_exists():
    text = _readme_text()
    match = re.search(r"`(artifacts/[A-Za-z0-9_\-./]+\.joblib)`", text)
    assert match, "README must point at the shipped artifact"
    assert (config.ROOT / match.group(1)).exists(), f"{match.group(1)} does not exist"


def test_readme_clone_url_is_not_a_placeholder():
    text = _readme_text()
    forbidden = ["<your-username>", "<your_username>", "yourusername", "TODO", "TBD"]
    found = [token for token in forbidden if token.lower() in text.lower()]
    assert found == [], f"release-blocking placeholder(s) in README: {found}"


@pytest.mark.parametrize("script", [
    "scripts/00_fetch_data.py", "scripts/01_audit.py", "scripts/02_ablation.py",
    "scripts/03_train.py", "scripts/04_locked_test.py", "scripts/05_fairness_explain.py",
    "scripts/06_report.py", "scripts/score_one_record.py",
])
def test_documented_scripts_exist(script):
    assert (config.ROOT / script).exists(), f"README references a missing script: {script}"


def test_referenced_figures_exist():
    if not (RESULTS / "01_audit.json").exists():
        pytest.skip("Result files not generated yet.")
    referenced = set()
    for result_file in RESULTS.glob("*.json"):
        payload = json_load(result_file)
        for figure in payload.get("figures", []) if isinstance(payload, dict) else []:
            referenced.add(figure)
    missing = [f for f in referenced if not (config.ROOT / f).exists()]
    assert missing == [], f"result files reference missing figures: {missing}"


def test_report_exists_and_has_all_sections():
    report = config.REPORTS / "model_report.md"
    if not report.exists():
        pytest.skip("Report not generated yet (run make report).")
    text = report.read_text(encoding="utf-8")
    for section in ("Executive summary", "Data contract", "Cohort flow",
                    "Missingness and leakage audit", "Feature admissibility", "Protocol",
                    "Model comparison", "Calibration", "Decision policy", "Locked-test results",
                    "Fairness and compliance", "Explainability", "Artifact and operations",
                    "Reproducibility appendix"):
        assert section in text, f"report is missing section '{section}'"


def test_model_card_matches_the_artifact():
    card_path = config.ARTIFACTS / "model_card.json"
    artifact_path = config.ARTIFACTS / "loan_default_scorer_v1.joblib"
    if not card_path.exists() or not artifact_path.exists():
        pytest.skip("Model card / artifact not built yet.")
    card = json_load(card_path)
    from loan_default.artifacts import ScoringArtifact
    from loan_default.utils import sha256_file

    artifact = ScoringArtifact.load(artifact_path)
    assert card["model"]["threshold"] == pytest.approx(artifact.threshold)
    assert card["model"]["family"] == artifact.metadata["model_family"]
    assert card["features"]["schema"] == artifact.feature_schema
    assert card["data"]["sha256"] == config.EXPECTED_RAW_SHA256
    assert card["artifact"]["sha256"] == sha256_file(artifact_path)
    assert card["known_limitations"], "the model card must state its limitations"
    assert card["monitoring_plan"], "the model card must state the monitoring plan"


def test_test_split_was_evaluated_a_recorded_number_of_times():
    marker = config.ARTIFACTS / "LOCKED_TEST_EVALUATIONS.json"
    if not marker.exists():
        pytest.skip("Locked test not evaluated yet.")
    record = json_load(marker)
    assert record["evaluations"] >= 1
    assert len(record["history"]) == record["evaluations"]
