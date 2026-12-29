"""Minimal scoring service around the shipped artifact.

This is deliberately small: the point is to show that the model can be served *without
reimplementing preprocessing*, because every transformation lives inside the artifact. The
service validates the request, calls ``ScoringArtifact.decide`` and returns the calibrated
probability plus the frozen decision and the model version.

Run locally:
    uvicorn service.app:app --host 0.0.0.0 --port 8000 --reload
    curl -s localhost:8000/health
    curl -s -X POST localhost:8000/score -H 'content-type: application/json' \
         -d '{"records": [{"loan_amount": 300000, "income": 5400, "Credit_Score": 712, ...}]}'

Container:
    docker build -f service/Dockerfile -t loan-default-scorer .
    docker run -p 8000:8000 loan-default-scorer

The service is intentionally **not** wired to an automated decline: `decision` returns
`review`/`approve` suggestions for a human queue, in line with the prohibited uses stated in the
model card.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make `src/` importable when the service is run from a checkout without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from loan_default import __version__, config  # noqa: E402
from loan_default.artifacts import ScoringArtifact, score_records  # noqa: E402
from loan_default.utils import json_load  # noqa: E402

app = FastAPI(
    title="Loan default scorer",
    version=__version__,
    description=(
        "Serves the frozen credit-scoring artifact. The uploaded record must follow the model "
        "schema; missing values are allowed, unseen categories are handled by the pipeline, and a "
        "missing column is rejected with 422."
    ),
)

_ARTIFACT: ScoringArtifact | None = None


def get_artifact() -> ScoringArtifact:
    """Lazily load the artifact so the process can start without one present."""
    global _ARTIFACT
    if _ARTIFACT is None:
        path = config.ARTIFACTS / "loan_default_scorer_v1.joblib"
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Artifact not found at {path}. Run `make train` first.",
            )
        _ARTIFACT = ScoringArtifact.load(path)
    return _ARTIFACT


class ScoreRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ..., min_length=1, max_length=1000,
        description="Raw application records using the documented input schema.",
    )


class ScoreResponse(BaseModel):
    model_family: str | None
    threshold: float
    cost_ratio: int
    predictions: list[dict[str, Any]]
    disclaimer: str = (
        "Scores prioritise a human review queue. Not an automated credit decision and not an "
        "adverse-action notice."
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus the version of the artifact that is actually loaded."""
    path = config.ARTIFACTS / "loan_default_scorer_v1.joblib"
    card = config.ARTIFACTS / "model_card.json"
    return {
        "status": "ok",
        "package_version": __version__,
        "artifact_present": path.exists(),
        "model_card_present": card.exists(),
        "model_card_sha256": json_load(card)["artifact"]["sha256"] if card.exists() else None,
    }


@app.get("/model-card")
def model_card() -> dict[str, Any]:
    """Expose the machine-readable model card for reviewers and monitoring jobs."""
    card = config.ARTIFACTS / "model_card.json"
    if not card.exists():
        raise HTTPException(status_code=503, detail="Model card not found. Run `make train`.")
    return json_load(card)


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    """Score one or more raw records with the frozen artifact."""
    artifact = get_artifact()
    try:
        predictions = score_records(request.records, artifact=artifact)
    except ValueError as exc:                     # schema violations -> client error
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    for row in predictions:
        row["decision"] = (
            "review" if row["decision"] == "refer_for_review" else row["decision"]
        )
    return ScoreResponse(
        model_family=artifact.metadata.get("model_family"),
        threshold=float(artifact.threshold),
        cost_ratio=int(artifact.cost_ratio),
        predictions=predictions,
    )
