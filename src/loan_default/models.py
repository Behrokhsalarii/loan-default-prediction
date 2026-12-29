"""Candidate model factories sharing one protocol.

Every candidate receives the same cohort, the same feature list, the same split, the same
preprocessing factory and the same tuning budget.  Two things are deliberately varied as
*separate experimental axes* rather than being mixed together:

1. the algorithm (prevalence baseline, logistic regression, random forest, XGBoost, LightGBM);
2. the imbalance policy (none / class weights / SMOTE inside the pipeline).

The original notebook gave logistic regression SMOTE-on-scaled-data while trees received class
weights on unscaled data and then compared the results as if only the algorithm differed. That
confound is what this module exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import config


# --------------------------------------------------------------------------------------
# Class-weight wrapper for gradient boosting
# --------------------------------------------------------------------------------------
class ScalePosWeightEstimator(BaseEstimator, ClassifierMixin):
    """Set ``scale_pos_weight`` from the training labels at fit time.

    Boosting libraries take the positive-class weight as a hyperparameter, but the correct
    value depends on the training fold's class ratio. Wrapping the estimator keeps that
    statistic inside the fitted pipeline, so it can never be computed from validation/test data
    and it stays correct inside nested cross-validation.
    """

    def __init__(self, base_estimator=None, param_name: str = "scale_pos_weight", class_weight: bool = True):
        self.base_estimator = base_estimator
        self.param_name = param_name
        self.class_weight = class_weight

    def fit(self, X, y, **fit_params):  # noqa: D102
        self.estimator_ = clone(self.base_estimator)
        if self.class_weight:
            n_pos = float(np.sum(np.asarray(y) == 1))
            n_neg = float(np.sum(np.asarray(y) == 0))
            weight = n_neg / max(n_pos, 1.0)
            self.estimator_.set_params(**{self.param_name: weight})
            self.positive_weight_ = weight
        self.estimator_.fit(X, y, **fit_params)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):  # noqa: D102
        return self.estimator_.predict_proba(X)

    def predict(self, X):  # noqa: D102
        if hasattr(self.estimator_, "predict"):
            return self.estimator_.predict(X)
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def __sklearn_tags__(self):  # pragma: no cover - compatibility shim
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags


# --------------------------------------------------------------------------------------
# Model specifications
# --------------------------------------------------------------------------------------
def _logistic(**params) -> LogisticRegression:
    defaults = dict(max_iter=3000, solver="lbfgs", random_state=config.SEED)
    defaults.update(params)
    return LogisticRegression(**defaults)


def _random_forest(**params) -> RandomForestClassifier:
    defaults = dict(
        n_estimators=300,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=config.N_JOBS,
        random_state=config.SEED,
    )
    defaults.update(params)
    return RandomForestClassifier(**defaults)


def _xgboost(**params):
    from xgboost import XGBClassifier

    defaults = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=config.N_JOBS,
        random_state=config.SEED,
        verbosity=0,
    )
    defaults.update(params)
    return XGBClassifier(**defaults)


def _lightgbm(**params):
    from lightgbm import LGBMClassifier

    defaults = dict(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=config.N_JOBS,
        random_state=config.SEED,
        verbose=-1,
    )
    defaults.update(params)
    return LGBMClassifier(**defaults)


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to build and tune one model family."""

    name: str
    factory: Callable[..., Any]
    grid: dict[str, list[Any]]
    scale: bool
    supports_class_weight_param: str | None      # "class_weight" or "scale_pos_weight"
    complexity: Callable[[dict[str, Any]], float]
    note: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "prevalence_baseline": ModelSpec(
        name="prevalence_baseline",
        factory=lambda: DummyClassifier(strategy="prior"),
        grid={},
        scale=False,
        supports_class_weight_param=None,
        complexity=lambda p: 0.0,
        note="Predicts the training prevalence for every applicant. Any model that does not "
             "beat this baseline on PR-AUC and expected cost is not adding value.",
    ),
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        factory=_logistic,
        grid={"clf__C": [0.05, 0.2, 1.0]},
        scale=True,
        supports_class_weight_param="class_weight",
        complexity=lambda p: float(np.log10(1.0 / p.get("clf__C", 1.0))),
        note="Interpretable linear benchmark with one-hot nominal encoding and standardised "
             "numeric inputs; regularisation tuned on the inner folds.",
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        factory=_random_forest,
        grid={"clf__max_depth": [8, 16, None]},
        scale=False,
        supports_class_weight_param="class_weight",
        complexity=lambda p: float(p.get("clf__max_depth") or 32),
        note="Bagged trees; depth tuned. Included because it was the original notebook's "
             "second-best family and the review requires the same comparison protocol.",
    ),
    "xgboost": ModelSpec(
        name="xgboost",
        factory=_xgboost,
        grid={"clf__max_depth": [3, 5], "clf__learning_rate": [0.03, 0.08]},
        scale=False,
        supports_class_weight_param="scale_pos_weight",
        complexity=lambda p: float(p["clf__max_depth"] * 1.0 / max(p["clf__learning_rate"], 1e-6)),
        note="Boosted trees with histogram splits; small documented grid (depth x learning "
             "rate) to keep the tuning budget identical across families.",
    ),
    "lightgbm": ModelSpec(
        name="lightgbm",
        factory=_lightgbm,
        grid={"clf__num_leaves": [15, 31], "clf__learning_rate": [0.03, 0.08]},
        scale=False,
        supports_class_weight_param="scale_pos_weight",
        complexity=lambda p: float(p["clf__num_leaves"] / max(p["clf__learning_rate"], 1e-6)),
        note="Leaf-wise boosted trees; same budget as XGBoost.",
    ),
}

#: Families used in the full model comparison (baseline is evaluated, not tuned).
COMPARISON_MODELS: tuple[str, ...] = (
    "prevalence_baseline",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
)

#: Families used in the imbalance-policy experiment (E7), with a fixed reference
#: hyper-parameter set so that only the imbalance policy changes.
IMBALANCE_EXPERIMENT_MODELS: tuple[str, ...] = ("logistic_regression", "lightgbm")


def make_estimator(name: str, policy: str = "none", params: dict[str, Any] | None = None):
    """Build the *estimator* for a family under an imbalance policy (no pipeline yet)."""
    spec = MODEL_SPECS[name]
    params = params or {}
    estimator_params = {k.split("__", 1)[1] if k.startswith("clf__") else k: v
                        for k, v in params.items()}
    estimator = spec.factory(**estimator_params)

    if name == "prevalence_baseline" or policy == "none":
        return estimator

    if policy == "class_weight":
        if spec.supports_class_weight_param == "class_weight":
            return estimator.set_params(class_weight="balanced")
        if spec.supports_class_weight_param == "scale_pos_weight":
            return ScalePosWeightEstimator(estimator, "scale_pos_weight", class_weight=True)
        return estimator

    if policy == "smote":
        return estimator  # the sampler is added to the pipeline, not to the estimator

    raise ValueError(f"Unknown imbalance policy '{policy}'")


def make_resampler(policy: str, seed: int = config.SEED):
    """Return the in-pipeline resampler for a policy, or ``None``."""
    if policy != "smote":
        return None
    from imblearn.over_sampling import SMOTE

    return SMOTE(random_state=seed, k_neighbors=5, sampling_strategy="auto")


def positive_weight_note(policy: str, name: str) -> str:
    """Human-readable description of what a policy actually does for a family."""
    if policy == "none":
        return "No imbalance handling; the decision policy (threshold) does the work."
    if policy == "class_weight":
        if MODEL_SPECS[name].supports_class_weight_param == "class_weight":
            return "class_weight='balanced' on the estimator."
        return "scale_pos_weight = n_negative / n_positive, computed at fit time from the training fold."
    if policy == "smote":
        return ("SMOTE(sampling_strategy='auto') applied to the preprocessed training matrix "
                "inside the pipeline, i.e. after one-hot encoding, so nominal variables are "
                "never interpolated as integers.")
    return policy
