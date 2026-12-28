import numpy as np

from ftransfer.detectors import (LOGIT_DETECTORS, GDADetector, KNNDetector, MahalanobisDetector, doctor, energy,
                                 msp)


def test_logit_detectors_rank_confident_lower():
    confident = np.array([[10.0, 0.0, 0.0]])
    unsure = np.array([[1.0, 0.9, 0.8]])
    for name, fn in LOGIT_DETECTORS.items():
        if name in ("max_logit", "energy"):
            continue  # these depend on logit scale, not only on the softmax shape
        assert fn(confident)[0] < fn(unsure)[0], name


def test_energy_and_msp_values():
    logits = np.array([[0.0, 0.0]])
    np.testing.assert_allclose(msp(logits), [-0.5])
    np.testing.assert_allclose(energy(logits), [-np.log(2.0)])
    np.testing.assert_allclose(doctor(logits), [1.0])  # g = 0.5 -> (1 - g) / g = 1


def _clusters(seed=0):
    rng = np.random.RandomState(seed)
    x = np.vstack([rng.randn(200, 8), rng.randn(200, 8) + 5.0])
    y = np.array([0] * 200 + [1] * 200)
    return x, y


def test_feature_detectors_flag_far_points():
    x, y = _clusters()
    near, far = np.zeros((1, 8)), np.full((1, 8), -30.0)
    for det in [MahalanobisDetector(), GDADetector("tied"), GDADetector("full")]:
        det.fit(x, y)
        assert det.score(near)[0] < det.score(far)[0]
    knn = KNNDetector(k=5).fit(x)
    # kNN uses normalised features, so test with a direction unlike any training feature
    assert knn.score(np.full((1, 8), 1.0))[0] < knn.score(np.r_[[-1.0] * 4, [1.0] * 4][None])[0]


def test_class_subset_restricts_classes():
    x, y = _clusters()
    det = MahalanobisDetector().fit(x, y)
    point = np.full((1, 8), 5.0)  # sits on class 1
    assert det.score(point, class_subset=np.array([0]))[0] > det.score(point)[0]


def test_sirc_reduces_to_msp_order_in_distribution_and_flags_far_features():
    from ftransfer.detectors import sirc, sirc_params
    rng = np.random.RandomState(0)
    feat_id = rng.randn(1000)            # feature uncertainty (e.g. Mahalanobis) on ID data
    a, b = sirc_params(feat_id)
    msp_u = -np.array([0.9, 0.6, 0.9])   # -MSP
    feat = np.array([0.0, 0.0, 8.0])     # third input sits far in the tail of the ID features
    s = sirc(msp_u, feat, a, b)
    assert s[1] > s[0]                    # same features: ordered by MSP
    assert s[2] > s[0] * 10               # same MSP: far features raise the uncertainty a lot
    assert np.isfinite(sirc(msp_u, np.array([0.0, 0.0, 1e6]), a, b)).all()


def test_restrict_to_classes_keeps_matching_images_and_outputs():
    from ftransfer.cache import Cache
    from ftransfer.scoring import restrict_to_classes
    labels = np.array([0, 1, 2, 3, 1])
    c = Cache(np.zeros((5, 4)), np.zeros((5, 2)), labels, np.array(list("abcde")))
    r = restrict_to_classes(c, [1, 3])
    assert r.labels.tolist() == [1, 3, 1] and r.class_subset.tolist() == [1, 3]
    assert c.class_subset is None  # the original is untouched


def test_sirc_with_entropy_uses_zero_offset():
    from ftransfer.detectors import sirc, sirc_params
    a, b = sirc_params(np.random.RandomState(1).randn(500))
    ent = np.array([0.0, 0.5, 2.0])        # entropy is already S1_max - S1 (S1 = -H, S1_max = 0)
    s = sirc(ent, np.zeros(3), a, b, s1_offset=0.0)
    assert s[0] == 0.0 and s[0] < s[1] < s[2]


def test_feature_norm_and_residual():
    from ftransfer.detectors import FeatureNormDetector, ResidualDetector
    assert ResidualDetector.default_dim(2048) == 1000 and ResidualDetector.default_dim(768) == 512
    assert ResidualDetector.default_dim(512) == 256
    f = FeatureNormDetector().fit(None)
    assert (f.score(np.array([[1.0, -1.0], [3.0, 0.0]])) == [-2.0, -3.0]).all()  # bigger norm = more familiar
    rng = np.random.RandomState(0)
    basis = np.linalg.qr(rng.randn(16, 4))[0]            # ID features live in a 4-dim subspace
    x = rng.randn(2000, 4) @ basis.T * 3 + 0.01 * rng.randn(2000, 16)
    det = ResidualDetector(dim=4).fit(x)
    inside = rng.randn(50, 4) @ basis.T * 3
    off = inside + rng.randn(50, 16)            # pushed out of the subspace
    assert det.score(inside).max() < 0.2 < det.score(off).mean()


def test_simple_repairs():
    from ftransfer.detectors import maxlogit_pnorm, msp, temperature_msp
    z = np.random.RandomState(0).normal(size=(50, 8))
    assert np.allclose(temperature_msp(z, 1.0), msp(z))
    c = z[0] - z[0].mean()
    assert np.isclose(maxlogit_pnorm(z, 3)[0], -c.max() / (np.abs(c) ** 3).sum() ** (1 / 3))
    assert np.allclose(maxlogit_pnorm(5 * z + 2, 4), maxlogit_pnorm(z, 4))  # ignores scale and offset
