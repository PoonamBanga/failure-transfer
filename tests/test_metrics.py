import numpy as np
import pytest

from ftransfer.metrics import aurc, augrc, e_aurc, failure_auroc, fpr_at_95_tpr, ood_auroc, optimal_aurc


def _data(n=1000, err_rate=0.3, seed=0):
    rng = np.random.RandomState(seed)
    correct = rng.rand(n) > err_rate
    return correct


def test_perfect_detector():
    correct = _data()
    u = np.where(correct, 0.0, 1.0) + np.random.RandomState(1).rand(len(correct)) * 0.1
    assert failure_auroc(u, correct) == 1.0
    assert fpr_at_95_tpr(u, correct) == 0.0
    assert e_aurc(u, correct) == pytest.approx(0.0, abs=1e-12)


def test_random_detector_near_half():
    correct = _data(n=20000)
    u = np.random.RandomState(2).rand(len(correct))
    assert failure_auroc(u, correct) == pytest.approx(0.5, abs=0.02)
    # random ordering: risk is the error rate at every coverage
    assert aurc(u, correct) == pytest.approx((~correct).mean(), abs=0.02)


def test_aurc_matches_per_sample_formula_without_ties():
    correct = _data(n=500)
    u = np.random.RandomState(3).rand(500)
    err = (~correct)[np.argsort(u)].astype(float)
    expected = np.mean(np.cumsum(err) / np.arange(1, 501))
    assert aurc(u, correct) == pytest.approx(expected)
    assert augrc(u, correct) == pytest.approx(np.mean(np.cumsum(err) / 500))


def test_ties_are_order_independent():
    correct = np.array([True, False, True, False])
    u = np.zeros(4)  # every score tied
    assert aurc(u, correct) == pytest.approx(0.5)
    assert aurc(u, correct[::-1]) == pytest.approx(0.5)


def test_optimal_aurc_below_any_ordering():
    correct = _data(n=300)
    u = np.random.RandomState(4).rand(300)
    assert optimal_aurc(correct) <= aurc(u, correct)


def test_ood_auroc_direction():
    assert ood_auroc(np.zeros(10), np.ones(10)) == 1.0
