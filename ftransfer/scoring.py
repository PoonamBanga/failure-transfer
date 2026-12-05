"""Turn cached logits/features into detector scores and correctness labels."""
from __future__ import annotations

import numpy as np

from .cache import Cache, Scores
from .detectors import LOGIT_DETECTORS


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
