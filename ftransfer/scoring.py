"""Turn cached logits/features into detector scores and correctness labels."""
from __future__ import annotations

import numpy as np

from .cache import Cache, Scores
from .detectors import LOGIT_DETECTORS, SIRC_PAIRS, SIRC_S1_OFFSET, sirc, sirc_params


def score_cache(c: Cache, feature_detectors: dict, meta: dict) -> Scores:
    logits = c.logits
    subset = c.class_subset
    if subset is not None:  # e.g. ImageNet-R: the model may only choose among the 200 classes
        logits = logits[:, subset]
        pred = np.asarray(subset)[logits.argmax(1)]
    else:
        pred = logits.argmax(1)
    correct = pred == c.labels

    scores = {name: fn(logits) for name, fn in LOGIT_DETECTORS.items()}
    feats = c.features.astype(np.float32)
    for name, det in feature_detectors.items():
        scores[name] = det.score(feats, class_subset=subset)
    return Scores(scores, correct, pred, c.labels, c.paths, meta)


def add_sirc(s: Scores, calib: Scores) -> dict:
    """Add the SIRC scores to `s`, with a and b set on the matching in-distribution calib scores.
    Returns the parameters used."""
    params = {}
    for name, (s1, s2) in SIRC_PAIRS.items():
        if s1 in s.scores and s2 in s.scores:
            a, b = sirc_params(calib.scores[s2])
            s.scores[name] = sirc(s.scores[s1], s.scores[s2], a, b, SIRC_S1_OFFSET[s1])
            params[name] = {"a": a, "b": b}
    s.meta["sirc_params"] = params
    return params


def restrict_to_classes(c: Cache, class_subset) -> Cache:
    """In-distribution reference for a shift that covers only some classes (ImageNet-R: 200):
    keep the images of those classes and let the model choose among them only, exactly as it
    does on the shift. Scores of the shift and of its reference are then on the same scale."""
    subset = np.asarray(class_subset)
    r = c.subset(np.nonzero(np.isin(c.labels, subset))[0])
    r.class_subset = subset
    return r
