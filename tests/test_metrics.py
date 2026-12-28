import numpy as np
import pytest

from ftransfer.metrics import (Ranked, augrc, aurc, bootstrap_p, e_aurc, error_at_coverage, failure_auroc, fpr_at_95_tpr, holm,
                               ood_auroc, optimal_aurc)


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


def test_weighted_auroc_matches_sklearn_with_unit_weights():
    from sklearn.metrics import roc_auc_score
    from ftransfer.metrics import _tie_groups, _weighted_auroc
    rng = np.random.RandomState(3)
    u = np.round(rng.randn(500), 1)  # rounding creates ties
    err = rng.rand(500) < 0.3
    gid, ng = _tie_groups(u)
    w = np.ones(500)
    assert abs(_weighted_auroc(gid, ng, w * err, w * ~err) - roc_auc_score(err, u)) < 1e-12


def test_bootstrap_is_paired_and_centred():
    from ftransfer.metrics import bootstrap_failure_auroc
    correct = _data(n=2000)
    u = np.random.RandomState(1).randn(2000) + 1.0 * ~correct
    boot = bootstrap_failure_auroc({"a": u, "same": u.copy()}, correct, n_boot=200)
    assert np.allclose(boot["a"], boot["same"])  # same resamples for every score
    assert abs(np.median(boot["a"]) - failure_auroc(u, correct)) < 0.01


def test_ranked_metrics_match_the_plain_ones_on_a_resample():
    rng = np.random.RandomState(0)
    u, ok = rng.randint(0, 40, 300) / 40, rng.rand(300) < 0.7  # with many ties
    idx = rng.randint(0, 300, 300)
    got = Ranked(u, ok).metrics(np.bincount(idx, minlength=300).astype(float))
    want = [f(u[idx], ok[idx]) for f in (failure_auroc, aurc, augrc, error_at_coverage)]
    assert np.allclose(got, want)


def test_error_at_coverage_and_holm():
    assert error_at_coverage([1, 2, 3, 4, 5], [True, False, True, True, False]) == 0.25
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert bootstrap_p(np.r_[-np.ones(50), np.ones(50)]) == 1.0
    assert np.isclose(bootstrap_p(np.ones(999)), 0.002)
