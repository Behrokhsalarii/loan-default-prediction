"""The serving layer must obey the same schema as the artifact (skip if FastAPI is absent)."""

from __future__ import annotations

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi", reason="install the [service] extra to test the API")
from fastapi.testclient import TestClient  # noqa: E402

from loan_default import config  # noqa: E402

if not (config.ARTIFACTS / "loan_default_scorer_v1.joblib").exists():
    pytest.skip("Artifact not built yet (run make train).", allow_module_level=True)

from service.app import app  # noqa: E402


def _json_safe(record: dict) -> dict:
    """JSON has no NaN: represent missing values as null, exactly as a client would."""
    clean = {}
    for key, value in record.items():
        if isinstance(value, float) and np.isnan(value):
            clean[key] = None
        else:
            clean[key] = value
    return clean


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health_reports_the_artifact(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["artifact_present"] is True


def test_model_card_is_exposed(client):
    response = client.get("/model-card")
    assert response.status_code == 200
    card = response.json()
    assert card["model"]["threshold"] > 0
    assert card["features"]["schema"]


def test_score_endpoint_returns_probability_and_decision(client, sample_record):
    response = client.post("/score", json={"records": [_json_safe(sample_record)]})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["threshold"] > 0
    prediction = payload["predictions"][0]
    assert 0.0 <= prediction["probability_of_default"] <= 1.0
    assert prediction["decision"] in {"approve", "review"}


def test_score_endpoint_rejects_a_broken_schema(client, sample_record):
    record = _json_safe(sample_record)
    record.pop("Credit_Score")
    response = client.post("/score", json={"records": [record]})
    assert response.status_code == 422
    assert "missing required feature columns" in response.json()["detail"]


def test_score_endpoint_tolerates_missing_values(client, sample_record):
    record = _json_safe(sample_record)
    record["income"] = None
    record["LTV"] = None
    record["dtir1"] = None
    response = client.post("/score", json={"records": [record]})
    assert response.status_code == 200
    assert 0.0 <= response.json()["predictions"][0]["probability_of_default"] <= 1.0
