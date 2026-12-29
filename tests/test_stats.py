"""Correctness of the DeLong test (the significance claim in §7.3 rests on it)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from loan_default.stats import delong_test


@pytest.fixture(scope="module")
def scores():
    rng = np.random.default_rng(7)
    n = 3000
    latent = rng.normal(size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(latent - 2.2))))
    strong = 1 / (1 + np.exp(-(latent + rng.normal(scale=0.5, size=n))))
    weak = 1 / (1 + np.exp(-(0.35 * latent + rng.normal(scale=1.5, size=n))))
    return y, strong, weak


def test_delong_matches_sklearn_auc(scores):
    y, strong, weak = scores
    result = delong_test(y, strong, weak)
    assert result["auc_a"] == pytest.approx(roc_auc_score(y, strong), abs=1e-9)
    assert result["auc_b"] == pytest.approx(roc_auc_score(y, weak), abs=1e-9)


def test_identical_scores_are_not_significant(scores):
    y, strong, _ = scores
    result = delong_test(y, strong, strong.copy())
    assert result["difference"] == pytest.approx(0.0, abs=1e-12)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["significant_at_5pct"] is False


def test_a_real_gap_is_significant(scores):
    y, strong, weak = scores
    result = delong_test(y, strong, weak)
    assert result["difference"] > 0.05
    assert result["p_value"] < 0.001
    assert result["significant_at_5pct"] is True


def test_ties_do_not_break_the_estimator():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    result = delong_test(y, p, p)
    assert result["auc_a"] == pytest.approx(0.5, abs=1e-12)


def test_single_class_raises():
    with pytest.raises(ValueError):
        delong_test(np.zeros(10, dtype=int), np.linspace(0, 1, 10), np.linspace(1, 0, 10))
