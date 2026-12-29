"""Tuning with nested cross-validation and documented tie-breaking.

The test set is never involved.  The inner folds live entirely inside the training split;
the validation split is used once, by the training script, to choose the calibration method
and the decision threshold.  The test split is opened once, by ``scripts/04_locked_test.py``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config
from .utils import get_logger

logger = get_logger(__name__)


def inner_cv(seed: int = config.SEED, n_splits: int | None = None) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=n_splits or config.CV["outer_folds"], shuffle=True, random_state=seed
    )


def run_grid_search(
    pipeline_factory: Callable[[], Any],
    X,
    y,
    param_grid: dict[str, list[Any]],
    *,
    scoring: str = config.CV["scoring"],
    n_splits: int | None = None,
    seed: int = config.SEED,
) -> tuple[Any, dict[str, Any]]:
    """Fit one grid with inner CV; return the refitted best estimator and a trial table.

    ``pipeline_factory`` is called per candidate so that every trial starts from an unfitted
    pipeline (no state bleeds between folds).
    """
    if not param_grid:
        pipeline = pipeline_factory()
        pipeline.fit(X, y)
        return pipeline, {"trials": [], "best_params": {}, "best_score": None,
                          "best_score_std": None, "n_trials": 1}

    search = GridSearchCV(
        estimator=pipeline_factory(),
        param_grid=param_grid,
        scoring=scoring,
        cv=inner_cv(seed=seed, n_splits=n_splits),
        refit=True,
        n_jobs=1,          # pipelines already use all cores inside the estimators
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X, y)

    trials = []
    for i, params in enumerate(search.cv_results_["params"]):
        trials.append({
            "params": {k: (None if v is None else v) for k, v in params.items()},
            "mean_score": float(search.cv_results_["mean_test_score"][i]),
            "std_score": float(search.cv_results_["std_test_score"][i]),
        })
    trials.sort(key=lambda t: -t["mean_score"])

    summary = {
        "trials": trials,
        "scoring": scoring,
        "best_params": trials[0]["params"],
        "best_score": trials[0]["mean_score"],
        "best_score_std": trials[0]["std_score"],
        "n_trials": len(trials),
        "best_selected_by": "grid-search argmax (before tie-breaking)",
    }
    return search.best_estimator_, summary


def one_standard_error_choice(
    trials: list[dict[str, Any]],
    complexity: Callable[[dict[str, Any]], float],
    *,
    best_score: float,
    best_std: float,
) -> dict[str, Any]:
    """Pick the simplest candidate within one standard error of the best score.

    Standard practice for model-risk review: when several configurations are statistically
    indistinguishable, prefer the one with the fewest effective parameters (simpler to
    explain, cheaper to monitor, less prone to memorising noise).  The tie is recorded, not
    hidden.
    """
    if not trials:
        return {"params": {}, "mean_score": None, "std_score": None, "tied": False,
                "reason": "no tuning grid (fixed configuration)"}

    threshold = best_score - best_std
    candidates = [t for t in trials if t["mean_score"] >= threshold]
    candidates_sorted = sorted(candidates, key=lambda t: (complexity(t["params"]), -t["mean_score"]))
    chosen = candidates_sorted[0]

    return {
        "params": chosen["params"],
        "mean_score": chosen["mean_score"],
        "std_score": chosen["std_score"],
        "best_score": best_score,
        "one_se_threshold": threshold,
        "n_within_one_se": len(candidates),
        "tied": len(candidates) > 1,
        "reason": (
            f"{len(candidates)} configuration(s) scored within one standard error "
            f"({threshold:.5f}) of the best ({best_score:.5f}); the simplest by the "
            f"documented complexity key was selected."
        ),
    }


def describe_trials(trials: list[dict[str, Any]], limit: int = 8) -> list[str]:
    """Format the trial table for the run log (gate G4: report every trial, not the winner)."""
    lines = []
    for t in trials[:limit]:
        params = ", ".join(f"{k}={v}" for k, v in t["params"].items()) or "default"
        lines.append(f"    {params:<46s} mean={t['mean_score']:.5f} +/- {t['std_score']:.5f}")
    if len(trials) > limit:
        lines.append(f"    ... {len(trials) - limit} more trial(s) recorded in the results JSON")
    return lines
