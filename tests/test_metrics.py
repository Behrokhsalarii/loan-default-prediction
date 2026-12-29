"""Numerical correctness of the evaluation layer (the part a reviewer checks by hand)."""

from __future__ import annotations

import numpy as np
import pytest

from loan_default.evaluate import (
    bootstrap_ci,
    calibration_slope_intercept,
    confusion_at,
    expected_calibration_error,
    exposure_cost_per_1000,
    fit_calibrator,
    probability_metrics,
    reliability_curve,
    select_threshold,
    unit_cost_per_1000,
)


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    n = 4000
    p_true = rng.beta(2, 8, size=n)
    y = rng.binomial(1, p_true)
    return y, p_true


def test_perfect_prediction_scores_one():
    y = np.array([0, 0, 1, 1])
    p = np.array([1e-6, 2e-6, 1 - 1e-6, 1 - 2e-6])
    m = probability_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["brier"] < 1e-9


def test_constant_prediction_equals_prevalence(synthetic):
    y, _ = synthetic
    p = np.full(len(y), y.mean())
    m = probability_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["pr_auc"] == pytest.approx(y.mean())
    assert abs(m["calibration_in_the_large"]) < 1e-9


def test_confusion_arithmetic():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    cm = confusion_at(y, p, 0.5)
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (1, 1, 1, 1)
    assert cm["precision"] == pytest.approx(0.5)
    assert cm["recall_tpr"] == pytest.approx(0.5)
    assert cm["fpr"] == pytest.approx(0.5)
    assert cm["flag_rate"] == pytest.approx(0.5)


def test_unit_cost_matches_definition():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    cost = unit_cost_per_1000(y, p, 0.5, ratio=5)
    # one TP, one FN, one FP, one TN -> FN*1 + FP*(1/5) = 1.2 over 4 rows -> 300 per 1,000
    assert cost["cost_per_1000"] == pytest.approx(300.0)


def test_exposure_cost_uses_expected_loss_and_review_cost():
    y = np.array([1, 0])
    p = np.array([0.1, 0.9])
    ead = np.array([1000.0, 1000.0])
    cost = exposure_cost_per_1000(y, p, 0.5, ead, lgd=0.45, review_cost=250.0, margin=0.0)
    assert cost["expected_loss_fn"] == pytest.approx(450.0)
    assert cost["cost_fp"] == pytest.approx(250.0)


def test_ece_is_zero_for_perfectly_calibrated_bins():
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.0] * 50 + [1.0] * 50)
    assert expected_calibration_error(y, p, n_bins=2)["ece"] == pytest.approx(0.0)


def test_calibration_slope_recovers_overconfidence(synthetic):
    y, p = synthetic
    # A deliberately over-confident score has a slope below 1.
    over = np.clip(0.5 + (p - p.mean()) * 4, 1e-4, 1 - 1e-4)
    slope = calibration_slope_intercept(y, over)["calibration_slope"]
    assert slope < 1.0


def test_reliability_curve_bins_sum_to_n(synthetic):
    y, p = synthetic
    curve = reliability_curve(y, p, n_bins=10)
    assert int(curve["n"].sum()) == len(y)


def test_bootstrap_interval_contains_point_estimate(synthetic):
    y, p = synthetic
    ci = bootstrap_ci(y, p, {"roc_auc": lambda a, b: probability_metrics(a, b)["roc_auc"]},
                      n_boot=80, seed=1)
    row = ci["roc_auc"]
    assert row["ci_low"] <= row["point"] <= row["ci_high"]
    assert row["ci_high"] - row["ci_low"] > 0


def test_platt_calibration_improves_miscalibrated_scores(synthetic):
    y, p = synthetic
    shifted = np.clip(p * 0.4, 1e-4, 1 - 1e-4)       # systematically under-predicts
    cal = fit_calibrator("platt", shifted, y)
    corrected = cal.transform(shifted)
    before = probability_metrics(y, shifted)["brier"]
    after = probability_metrics(y, corrected)["brier"]
    assert after < before


def test_isotonic_is_monotone(synthetic):
    y, p = synthetic
    cal = fit_calibrator("isotonic", p, y)
    grid = np.linspace(0.001, 0.999, 200)
    out = cal.transform(grid)
    assert np.all(np.diff(out) >= -1e-9)


def test_threshold_selection_minimises_cost(synthetic):
    y, p = synthetic
    chosen = select_threshold(y, p, ratio=5)
    assert 0 < chosen["threshold"] < 1
    assert chosen["cost_per_1000"] <= unit_cost_per_1000(y, p, 0.5, 5)["cost_per_1000"]


def test_capacity_constrained_threshold_respects_capacity(synthetic):
    y, p = synthetic
    chosen = select_threshold(y, p, ratio=5, capacity=0.1)
    assert chosen["flag_rate"] <= 0.10 + 1e-9
