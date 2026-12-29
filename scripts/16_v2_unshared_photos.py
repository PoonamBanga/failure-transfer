"""Step 16 (CPU): does the harm on the two new ImageNet-V2 sets remain without the photos they share with the main V2 set?

    python scripts/16_v2_unshared_photos.py

Corrupted minus clean training (E minus D), failure AUROC, on all photos of a set and on the photos that are not in the
main table's V2 set. Same detectors, scores and resampling as scripts/10_gain_split.py; nothing is trained again.
Writes results/v2_unshared_photos.csv.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import load_cache  # noqa: E402
from ftransfer.metrics import Ranked  # noqa: E402

RESAMPLES = 2000


def names(model: str, dataset: str) -> np.ndarray:
    return np.array([Path(str(p)).name for p in load_cache(ROOT / "cache" / model / f"{dataset}.npz").paths])


def run(model: str, dataset: str) -> list[dict]:
    z = np.load(ROOT / "scores_detectors" / model / f"{dataset}.npz")
    ok = z["correct"].astype(bool)
    cache = load_cache(ROOT / "cache" / model / f"{dataset}.npz")
    assert np.array_equal(ok, cache.logits.argmax(1) == cache.labels), "photo order differs between cache and scores"
    new = ~np.isin(names(model, dataset), names(model, "imagenet_v2"))
    rows = []
    for photos, keep in (("all", np.ones(len(ok), bool)), ("not in the main V2 set", new)):
        r = {k: [Ranked(u[keep], ok[keep]) for u in z[k]] for k in ("D_clean_all", "E_corrupted_all")}
        n = int(keep.sum())
        mean = {k: np.mean([d.metrics(np.ones(n))[0] for d in v]) for k, v in r.items()}
        rng = np.random.RandomState(0)
        boot = []
        for b in range(RESAMPLES):
            w = np.bincount(rng.randint(0, n, n), minlength=n).astype(np.float64)
            d, e = (r[k][b % len(r[k])].metrics(w)[0] for k in ("D_clean_all", "E_corrupted_all"))
            boot.append(e - d)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"model": model, "test_set": dataset, "photos": photos, "n": n, "wrong": int((~ok[keep]).sum()),
                     "gain": mean["E_corrupted_all"] - mean["D_clean_all"], "lo": lo, "hi": hi})
    return rows


def main() -> None:
    models = sorted(p.name for p in (ROOT / "scores_detectors").iterdir() if p.is_dir())
    jobs = [(m, d) for d in ("imagenet_v2_threshold", "imagenet_v2_top") for m in models]
    rows = [r for part in Parallel(6)(delayed(run)(*j) for j in jobs) for r in part]
    for r in rows:
        print(f"{r['test_set']:22s} {r['model']:16s} {r['photos']:24s} n={r['n']:5d} {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
    for d in ("imagenet_v2_threshold", "imagenet_v2_top"):
        for p in ("all", "not in the main V2 set"):
            s = [r for r in rows if r["test_set"] == d and r["photos"] == p]
            print(f"{d:22s} {p:24s} average {np.mean([r['gain'] for r in s]):+.4f}, clearly better {sum(r['lo'] > 0 for r in s)}, clearly worse {sum(r['hi'] < 0 for r in s)}")
    with open(ROOT / "results" / "v2_unshared_photos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
