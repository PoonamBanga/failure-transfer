"""Our adapted CANARY: percentiles, the distance to the predicted class, and the mix."""
import numpy as np

from ftransfer.canary import Canary, basis_size, percentile


def test_basis_size_follows_the_paper():
    assert [basis_size(d) for d in (2048, 768, 512, 384)] == [512, 512, 384, 256]


def test_percentile_is_a_share_and_never_zero():
    assert np.allclose(percentile([1, 2, 3, 4], [0, 2, 9]), [1 / 5, 3 / 5, 1])


def _toy():
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(4), 30)
    x = rng.normal(size=(120, 12)) + 3 * rng.normal(size=(4, 12))[y]
    pred = y.copy()
    pred[::10] = (y[::10] + 1) % 4  # some answers are wrong
    return x, y, pred


def test_distance_matches_a_direct_calculation():
    x, y, pred = _toy()
    c = Canary().fit(x, y, pred, k=3, n_directions=4)
    ok = pred == y
    mean = x[ok].mean(0)
    v = np.linalg.svd(x[ok] - mean, full_matrices=False)[2][:4]
    residual = lambda z: (z - mean) - (z - mean) @ v.T @ v  # Eq. 1, in the full space  # noqa: E731
    q, q_pred = x[:7] + 0.3, np.array([0, 1, 2, 3, 0, 1, 2])
    want = [np.sort(np.linalg.norm(residual(x[ok & (y == p)]) - residual(z[None]), axis=1))[2] for z, p in zip(q, q_pred)]
    assert np.allclose(c.distance(q, q_pred), want, atol=1e-4)
    assert len(c.bank_[0]) == (ok & (y == 0)).sum()  # wrong answers are left out


def test_mix_follows_equation_3_and_w1_is_msp():
    c = Canary()
    ref_u, ref_d = -np.array([0.5, 0.7, 0.9]), np.array([1.0, 2.0, 3.0])
    u, d = -np.array([0.6, 0.8]), np.array([2.5, 9.0])
    c.w = 0.75
    s_m, s_r = np.array([2 / 4, 3 / 4]), np.array([2 / 4, 1 / 4])
    assert np.allclose(c.score(u, d, ref_u, ref_d), -(0.75 * np.log(s_m) + 0.25 * np.log(s_r)))
    c.w = 1.0
    assert np.array_equal(np.argsort(c.score(u, d, ref_u, ref_d)), np.argsort(u))
    c.w = 0.0
    assert np.argmax(c.score(u, d, ref_u, ref_d)) == 1  # the far image looks most suspicious


def test_class_without_correct_images_is_most_suspicious():
    x, y, pred = _toy()
    pred[y == 2] = 0  # the model never gets class 2 right
    c = Canary().fit(x, y, pred, n_directions=4)
    # tuning must cope with it too: this used to crash on real data
    c.tune(x, pred, -np.linspace(0.3, 0.9, len(x)), pred == y)
    d = c.distance(x, np.where(np.arange(len(x)) == 0, 2, pred))
    assert np.argmax(d) == 0 and np.isfinite(d).all()
