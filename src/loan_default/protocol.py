"""The shared experimental protocol: splits, one fixed reference model, and scoring helpers.

Every experiment in this project (ablation ladder, cohort sensitivity, preprocessing-placement
quantification, imbalance axis, model comparison) calls the functions below, so the only thing
that changes between arms is the thing under test.

Splitting rules (gate G3):

* the split is stratified on the target with a recorded seed;
* the same seeds and fractions are reused everywhere, so the train/validation/test membership
  of a row is identical across every script;
* the split is explicitly labelled *provisional*: a single 2019 vintage with unique IDs and no
  borrower key admits neither a temporal nor a grouped design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .evaluate import confusion_at, probability_metrics
from .features import split_numeric_categorical
from .preprocess import build_pipeline
from .utils import get_logger

logger = get_logger(__name__)


@dataclass
class Splits:
    """Index arrays for train / validation / test plus the design caveat."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    seed: int
    design: str
    provisional_status: str

    def as_dict(self, y: pd.Series | np.ndarray) -> dict[str, Any]:
        y = np.asarray(y, dtype=int)
        out: dict[str, Any] = {
            "seed": self.seed,
            "design": self.design,
            "provisional_status": self.provisional_status,
            "fractions": {"train": config.SPLIT["train"],
                          "validation": config.SPLIT["validation"],
                          "test": config.SPLIT["test"]},
        }
        for name in ("train", "validation", "test"):
            idx = getattr(self, name)
            out[name] = {
                "n": int(len(idx)),
                "n_defaults": int(y[idx].sum()),
                "prevalence": float(y[idx].mean()),
            }
        return out


def make_splits(frame: pd.DataFrame, seed: int = config.SEED) -> Splits:
    """Stratified 60/20/20 split shared by every experiment."""
    y = frame[config.TARGET].to_numpy()
    idx = np.arange(len(frame))

    train_idx, rest_idx = train_test_split(
        idx,
        test_size=config.SPLIT["validation"] + config.SPLIT["test"],
        stratify=y,
        random_state=seed,
        shuffle=True,
    )
    relative_test = config.SPLIT["test"] / (config.SPLIT["validation"] + config.SPLIT["test"])
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=relative_test,
        stratify=y[rest_idx],
        random_state=seed,
        shuffle=True,
    )
    splits = Splits(
        train=np.sort(train_idx),
        validation=np.sort(val_idx),
        test=np.sort(test_idx),
        seed=seed,
        design=config.SPLIT["design"],
        provisional_status=config.SPLIT["provisional_status"],
    )
    logger.info(
        "Split: train=%d (%.4f) | validation=%d (%.4f) | test=%d (%.4f) | seed=%d",
        len(splits.train), y[splits.train].mean(),
        len(splits.validation), y[splits.validation].mean(),
        len(splits.test), y[splits.test].mean(),
        seed,
    )
    return splits


# --------------------------------------------------------------------------------------
# One fixed reference model, used by the audit-style experiments
# --------------------------------------------------------------------------------------
REFERENCE_MODEL = {
    "family": "lightgbm",
    "params": {
        "clf__n_estimators": 300,
        "clf__learning_rate": 0.05,
        "clf__num_leaves": 31,
        "clf__min_child_samples": 50,
        "clf__subsample": 0.8,
        "clf__subsample_freq": 1,
        "clf__colsample_bytree": 0.8,
        "clf__reg_lambda": 1.0,
    },
    "note": (
        "One fixed, untuned LightGBM configuration is used for every audit-style experiment so "
        "that only the feature set / cohort / preprocessing placement changes. It is NOT the "
        "final model: the deployable model is selected and tuned in scripts/03_train.py."
    ),
}


def build_reference_pipeline(
    features: Sequence[str],
    frame: pd.DataFrame,
    *,
    params: dict[str, Any] | None = None,
    scale: bool = False,
    resampler=None,
    invalid_rules: dict[str, tuple[float, float]] | None = None,
):
    """Reference LightGBM inside the standard train-fitted pipeline."""
    from .models import make_estimator

    numeric, categorical = split_numeric_categorical(features, frame)
    estimator = make_estimator("lightgbm", policy="none", params=params or REFERENCE_MODEL["params"])
    return build_pipeline(
        estimator, numeric, categorical, scale=scale, resampler=resampler,
        invalid_rules=invalid_rules,
    )


def fit_and_score(
    frame: pd.DataFrame,
    features: Sequence[str],
    splits: Splits,
    *,
    params: dict[str, Any] | None = None,
    threshold: float = 0.5,
    cohort_label: str = "",
    invalid_rules: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Fit the reference pipeline on the training split and score the validation split."""
    features = list(features)
    X = frame[features]
    y = frame[config.TARGET].to_numpy()

    pipeline = build_reference_pipeline(features, frame, params=params,
                                       invalid_rules=invalid_rules)
    pipeline.fit(X.iloc[splits.train], y[splits.train])

    val_idx = splits.validation
    p_val = pipeline.predict_proba(X.iloc[val_idx])[:, 1]
    metrics = probability_metrics(y[val_idx], p_val)
    metrics.pop("_bins", None)
    metrics.update(confusion_at(y[val_idx], p_val, threshold))
    metrics.update({
        "cohort": cohort_label,
        "n_features": len(features),
        "features": features,
        "split": "validation",
        "reference_model": REFERENCE_MODEL["family"],
        "reference_params": params or REFERENCE_MODEL["params"],
    })
    return {"metrics": metrics, "pipeline": pipeline, "p_val": p_val}
