"""Compare two step-1 caches of the same images, e.g. fp16 vs fp32, or Mac (MPS) vs CUDA.

    python scripts/compare_caches.py cache_fp32 cache_fp16

For every model/dataset present in both: accuracy in each, top-1 agreement, how far the
logits and the max softmax probability move, and the mean cosine similarity of the features.
Use fp16 for the full run only if agreement is ~99.9% or better and accuracies match closely.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ftransfer.cache import load_cache  # noqa: E402
from ftransfer.detectors import softmax  # noqa: E402


def predictions(c):
    if c.class_subset is None:
        return c.logits.argmax(1), c.logits
    sub = np.asarray(c.class_subset)
    lg = c.logits[:, sub]
    return sub[lg.argmax(1)], lg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", help="reference cache folder (e.g. fp32)")
    p.add_argument("b", help="cache folder to check (e.g. fp16)")
    args = p.parse_args()
    a, b = Path(args.a), Path(args.b)
    pairs = sorted(f.relative_to(a) for f in a.glob("*/*.npz") if (b / f.relative_to(a)).exists())
    if not pairs:
        sys.exit("no model/dataset files present in both folders")
    print(f"{'model/dataset':42s} {'n':>5s} {'acc_a':>7s} {'acc_b':>7s} {'agree':>7s} "
          f"{'max|dlogit|':>11s} {'max|dMSP|':>9s} {'feat_cos':>8s}")
    worst = 1.0
    for rel in pairs:
        ca, cb = load_cache(a / rel), load_cache(b / rel)
        if not np.array_equal(ca.paths, cb.paths):
            print(f"{str(rel):42s} DIFFERENT IMAGES, skipped")
            continue
        pa, la = predictions(ca)
        pb, lb = predictions(cb)
        fa, fb = ca.features.astype(np.float32), cb.features.astype(np.float32)
        cos = (fa * fb).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1) + 1e-12)
        agree = float((pa == pb).mean())
        worst = min(worst, agree)
        print(f"{str(rel.with_suffix('')):42s} {len(pa):5d} {(pa == ca.labels).mean():7.4f} "
              f"{(pb == cb.labels).mean():7.4f} {agree:7.4f} {np.abs(la - lb).max():11.4f} "
              f"{np.abs(softmax(la).max(1) - softmax(lb).max(1)).max():9.4f} {cos.mean():8.5f}")
    print(f"\nlowest top-1 agreement: {worst:.4f}")


if __name__ == "__main__":
    main()
