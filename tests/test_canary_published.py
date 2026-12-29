"""Task A script: the pass rule, the paper's rule for w, and the published numbers we copied."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "canary_published", Path(__file__).resolve().parents[1] / "scripts" / "14_canary_published.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def test_pass_rule_needs_the_same_sign_and_at_most_0005():
    assert cp.passes(0.0080, 0.0062)
    assert cp.passes(0.0044, 0.0018)
    assert cp.passes(0.0150, 0.0104) and cp.passes(0.0054, 0.0104)
    assert not cp.passes(-0.0010, 0.0018)  # close enough, but the wrong sign
    assert not cp.passes(0.0160, 0.0104)  # right sign, but 0.0056 away
    assert cp.passes(0.01, float("nan")) is None


def test_w_is_the_average_of_the_best_weight_on_five_halves():
    rng = np.random.RandomState(0)
    correct = rng.rand(600) < 0.7
    signal = np.where(correct, 0.0, -1.0) + rng.randn(600)  # a log percentile: higher when right, but noisy
    noise = 100 * rng.randn(600)
    w, best = cp.choose_w((signal, noise), correct)
    assert best == [1.0] * 5 and w == 1.0  # all weight on the useful part
    w, best = cp.choose_w((noise, signal), correct)
    assert best == [0.0] * 5 and w == 0.0
    assert len(cp.choose_w((signal, noise), correct, n_halves=3)[1]) == 3


def test_copied_numbers_agree_with_each_other():
    for (model, test_set), (a_msp, a_canary, gain, *_rest) in cp.PUBLISHED.items():
        if np.isfinite(a_msp) and np.isfinite(a_canary):
            assert abs(a_canary - a_msp - gain) <= 0.0001 + 1e-12, (model, test_set)  # the paper rounds to 4 places
    assert sum(np.isfinite(v[2]) for v in cp.PUBLISHED.values()) == 3  # the three gains in the pass rule
