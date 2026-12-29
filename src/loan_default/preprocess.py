"""Train-fitted preprocessing, expressed as scikit-learn transformers inside a Pipeline.

Hard rules implemented here (gate G3):

* every statistic that is *learned* (median, quantile cap, category vocabulary, dummy
  encoding, scale) is fitted by ``Pipeline.fit`` on training rows only;
* nothing is fitted on the full frame, and no fitted object is pickled separately from the
  model - the pipeline travels as a single object;
* row-wise/stateless rules (invalid ranges, canonical spellings) may run outside the split
  because they use no data-derived statistic, and they are covered by tests.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

def _passthrough_names(input_features) -> "np.ndarray":
    """Feature names pass through unchanged for column-preserving transformers."""
    if input_features is None:
        raise ValueError("input_features must be provided to derive output feature names.")
    return np.asarray(list(input_features), dtype=object)


MISSING_TOKEN = "__MISSING__"
RARE_TOKEN = "__RARE__"


# --------------------------------------------------------------------------------------
# Stateless cleaning
# --------------------------------------------------------------------------------------
class InvalidValueCleaner(BaseEstimator, TransformerMixin):
    """Map business-impossible numeric values to missing (row-wise, stateless).

    Kept inside the Pipeline so that raw records scored in production pass through exactly
    the same rule as training data, and so the rule is covered by the round-trip test.
    """

    def __init__(self, rules: dict[str, tuple[float, float]] | None = None):
        self.rules = rules

    def fit(self, X, y=None):  # noqa: D102 - stateless
        self.rules_ = dict(self.rules if self.rules is not None else config.INVALID_RANGES)
        return self

    def transform(self, X):  # noqa: D102
        frame = X.copy()
        for column, (low, high) in self.rules_.items():
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            invalid = values.notna() & ((values < low) | (values > high))
            frame.loc[invalid, column] = np.nan
        return frame

    def get_feature_names_out(self, input_features=None):  # noqa: D102
        return _passthrough_names(input_features)


# --------------------------------------------------------------------------------------
# Fitted: winsorisation
# --------------------------------------------------------------------------------------
class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip heavy-tailed monetary columns at train-fitted quantiles.

    Applied only to columns listed in ``config.WINSORISE``. Deliberately not applied to
    Credit_Score, LTV or dtir1: blanket 1/99% capping of a bounded, meaningful risk ratio
    removes exactly the high-risk tail the model must learn from.
    """

    def __init__(self, quantiles: dict[str, tuple[float, float]] | None = None):
        self.quantiles = quantiles

    def fit(self, X, y=None):  # noqa: D102
        self.quantiles_ = dict(self.quantiles if self.quantiles is not None else config.WINSORISE)
        self.bounds_: dict[str, tuple[float, float]] = {}
        for column, (low_q, high_q) in self.quantiles_.items():
            if column not in X.columns:
                continue
            values = pd.to_numeric(X[column], errors="coerce")
            low, high = np.nanquantile(values, [low_q, high_q])
            self.bounds_[column] = (float(low), float(high))
        return self

    def transform(self, X):  # noqa: D102
        frame = X.copy()
        for column, (low, high) in self.bounds_.items():
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(low, high)
        return frame

    def get_feature_names_out(self, input_features=None):  # noqa: D102
        return _passthrough_names(input_features)


# --------------------------------------------------------------------------------------
# Fitted: rare category folding
# --------------------------------------------------------------------------------------
class RareLevelFolder(BaseEstimator, TransformerMixin):
    """Fold categorical levels seen fewer than ``min_count`` training times into ``__RARE__``.

    This is the documented treatment for memorisable rare levels such as the 33 rows with
    ``construction_type == 'mh'`` (all of which defaulted).  Fitted on training rows only, so
    a level that is rare in validation/test but frequent in train keeps its own dummy.
    """

    def __init__(self, min_count: int = 50, columns: Sequence[str] | None = None):
        self.min_count = min_count
        self.columns = columns

    def _as_frame(self, X) -> pd.DataFrame:
        """Accept either a DataFrame or the ndarray that upstream pipeline steps produce."""
        if isinstance(X, pd.DataFrame):
            return X.copy()
        columns = list(getattr(self, "columns_", None) or self.columns or [])
        if not columns or len(columns) != X.shape[1]:
            raise ValueError(
                "RareLevelFolder received an array without matching column names; pass an "
                "explicit `columns` list when constructing it."
            )
        return pd.DataFrame(X, columns=columns)

    def fit(self, X, y=None):  # noqa: D102
        frame = self._as_frame(X)
        columns = list(self.columns) if self.columns is not None else list(frame.columns)
        self.columns_ = columns
        frame = frame[columns] if not isinstance(X, pd.DataFrame) else frame[columns]
        self.keep_: dict[str, set[str]] = {}
        for column in columns:
            counts = frame[column].astype("object").fillna(MISSING_TOKEN).value_counts()
            self.keep_[column] = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):  # noqa: D102
        frame = self._as_frame(X)
        for column in self.columns_:
            values = frame[column].astype("object").fillna(MISSING_TOKEN)
            frame[column] = values.where(values.isin(self.keep_[column]), RARE_TOKEN)
        return frame

    def get_feature_names_out(self, input_features=None):  # noqa: D102
        return _passthrough_names(input_features)


# --------------------------------------------------------------------------------------
# Preprocessor factories
# --------------------------------------------------------------------------------------
def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    scale: bool,
) -> ColumnTransformer:
    """Column-wise, train-fitted preprocessing.

    ``scale`` is a *model requirement* (linear models need standardised inputs; trees do
    not) and is the only difference between the linear and tree paths. Imputation, rare-level
    folding, missing-category handling and encoding are identical for every model so that the
    comparison isolates the algorithm.
    """
    numeric_steps: list[tuple[str, object]] = [
        ("clip", QuantileClipper(config.WINSORISE)),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    numeric_pipe = Pipeline(numeric_steps)

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
        ("rare", RareLevelFolder(config.MIN_CATEGORY_COUNT, columns=list(categorical_features))),
        (
            "encode",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64,
            ),
        ),
    ])

    return ColumnTransformer(
        [
            ("num", numeric_pipe, list(numeric_features)),
            ("cat", categorical_pipe, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(
    estimator,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    scale: bool,
    resampler=None,
    invalid_rules: dict[str, tuple[float, float]] | None = None,
) -> Pipeline:
    """Assemble cleaner + preprocessor + (optional sampler) + estimator.

    When ``resampler`` is provided an ``imblearn`` Pipeline is returned so that synthetic
    rows are generated *after* preprocessing and *inside* the training folds only.
    """
    cleaner = InvalidValueCleaner(invalid_rules if invalid_rules is not None else config.INVALID_RANGES)
    preprocessor = build_preprocessor(numeric_features, categorical_features, scale=scale)

    if resampler is None:
        return Pipeline([
            ("clean", cleaner),
            ("prep", preprocessor),
            ("clf", estimator),
        ])

    from imblearn.pipeline import Pipeline as ImbPipeline

    return ImbPipeline([
        ("clean", cleaner),
        ("prep", preprocessor),
        ("sampler", resampler),
        ("clf", estimator),
    ])


def transformed_feature_names(pipeline, numeric_features, categorical_features) -> list[str]:
    """Feature names after preprocessing (used for SHAP / permutation alignment)."""
    prep = pipeline.named_steps["prep"]
    return list(prep.get_feature_names_out())


def map_transformed_to_source(names: Sequence[str], candidates: Sequence[str]) -> list[str]:
    """Map transformed column names back to their source feature.

    ``ColumnTransformer`` prefixes names with ``num__``/``cat__``; one-hot leaves the level
    appended.  This collapses ``cat__Region_north`` back to ``Region`` so that grouped
    importance never splits one feature across many dummies.
    """
    sources = sorted(candidates, key=len, reverse=True)
    mapped = []
    for name in names:
        stripped = name.split("__", 1)[1] if "__" in name else name
        target = stripped
        for source in sources:
            if stripped == source or stripped.startswith(source + "_"):
                target = source
                break
        mapped.append(target)
    return mapped
