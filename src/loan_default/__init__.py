"""Audit-ready credit-risk modelling package for the Loan Default dataset.

The package is organised as an importable library (no logic lives in notebooks):

``config``      Frozen task definition, admissibility matrix, cost policy, paths.
``data``        Data contract, provenance, repair log, cohort construction.
``features``    Feature admissibility enforcement and final feature policy.
``preprocess``  Train-fitted sklearn transformers and Pipeline factories.
``models``      Candidate model factories sharing one experimental protocol.
``tuning``      Nested cross-validation with documented tie-breaking.
``evaluate``    Ranking, probability quality, calibration, threshold/cost, bootstrap CI.
``fairness``    Protected-attribute audit and proxy review.
``explain``     Grouped permutation importance and SHAP on validation data.
``artifacts``   Single deployable scoring artifact + machine-readable model card.
``report``      Deterministic report generation from stored result files.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
