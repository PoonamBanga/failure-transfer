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
