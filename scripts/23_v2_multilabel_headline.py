"""Step 23 (CPU): the paper's headline numbers when every valid label counts on ImageNet-V2.

    python scripts/23_v2_multilabel_headline.py

I decided this after seeing check B (JOURNAL.md, section 28), so it is outside every rule of section 27, and the tables with the
original labels stay the main ones. The detectors, their scores and the settings of the simple repair and CANARY are the same;
only right and wrong on ImageNet-V2 change (scripts/20_v2_multilabel.py). ImageNet-R and Sketch have no such labels, so
their part of the average is the same for both kinds of label. "original" uses the same 9,871 ImageNet-V2 photos, so it can
differ slightly from results/main_table.csv, which uses all 10,000.

Writes results/v2_multilabel_headline.csv: failure AUROC of A (MSP), B (simple repair), D (clean photos), E (corrupted photos)
and N (CANARY), and their differences, on ImageNet-V2 and averaged over ImageNet-V2, ImageNet-R and Sketch. "share_clean" is
the part of the total gain that is there without corrupted photos: (D minus A) / (E minus A), only where E minus A is above 0.01.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import load_scores  # noqa: E402
from ftransfer.metrics import Ranked, percentile_ci  # noqa: E402

spec = importlib.util.spec_from_file_location("multilabel", ROOT / "scripts" / "20_v2_multilabel.py")
multilabel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multilabel)

METHODS = {"A": "A_msp", "B": "B_repair", "D": "D_clean_all", "E": "E_corrupted_all", "N": "N_canary"}
GAPS = [("E", "A"), ("D", "A"), ("E", "B"), ("D", "B"), ("B", "A"), ("E", "D"), ("N", "A"), ("N", "E")]
SETS = ["imagenet_r", "imagenet_sketch", "imagenet_v2"]  # sorted, so the seeds are those of 06_main_table.py
RESAMPLES = 1000  # as in 06_main_table.py, where the paper takes these numbers from


def auroc(model: str, dataset: str, valid: dict | None):
    """method -> (failure AUROC averaged over the draws, its value on each resample), for the original or the valid labels"""
    z = np.load(ROOT / "scores_detectors" / model / f"{dataset}.npz")
    ok, keep = z["correct"].astype(bool), np.ones(len(z["correct"]), bool)
    if dataset == "imagenet_v2":
        s = load_scores(ROOT / "scores" / model / "imagenet_v2.npz")
        assert np.array_equal(z["paths"], s.paths)
        multi, keep = multilabel.rescore(s.pred, [Path(str(p)).name for p in s.paths], multilabel.valid_labels())
        ok = multi if valid else ok
    ok = ok[keep]
    ranked = {k: [Ranked(u[keep], ok) for u in z[name]] for k, name in METHODS.items()}
    n, ones = len(ok), np.ones(len(ok))
    rng, boot = np.random.RandomState(1000 + SETS.index(dataset)), {k: np.empty(RESAMPLES) for k in METHODS}
    for b in range(RESAMPLES):
        w = np.bincount(rng.randint(0, n, n), minlength=n).astype(np.float64)
        for k, r in ranked.items():
            boot[k][b] = r[b % len(r)].metrics(w)[0]
    return {k: (np.mean([x.metrics(ones)[0] for x in r]), boot[k]) for k, r in ranked.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/v2_multilabel_headline.csv")
    args = p.parse_args()
    multilabel.valid_labels()  # download once, before the parallel jobs
    models = sorted(d.name for d in (ROOT / "scores_detectors").iterdir() if d.is_dir())
    jobs = [(m, s, v) for m in models for s, v in (("imagenet_r", False), ("imagenet_sketch", False), ("imagenet_v2", False), ("imagenet_v2", True))]
    done = dict(zip(jobs, Parallel(4)(delayed(auroc)(*j) for j in jobs)))
    rows = []
    for m in models:
        for labels, v in (("original", False), ("all valid", True)):
            v2 = done[m, "imagenet_v2", v]
            parts = [v2, done[m, "imagenet_r", False], done[m, "imagenet_sketch", False]]
            average = {k: tuple(np.mean([x[k][i] for x in parts], axis=0) for i in (0, 1)) for k in METHODS}
            for test, x in (("imagenet_v2", v2), ("natural_mean", average)):
                ea = x["E"][0] - x["A"][0]
                share = f"{(x['D'][0] - x['A'][0]) / ea:.4f}" if ea > 0.01 else ""
                for k in METHODS:
                    lo, hi = percentile_ci(x[k][1])
                    rows.append([m, labels, test, k, x[k][0], lo, hi, ""])
                for a, b in GAPS:
                    lo, hi = percentile_ci(x[a][1] - x[b][1])
                    rows.append([m, labels, test, f"{a}-{b}", x[a][0] - x[b][0], lo, hi, share if (a, b) == ("D", "A") else ""])
    with open(ROOT / args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "labels", "test_set", "row", "failure_auroc", "lo", "hi", "share_clean"])
        w.writerows([*r[:4], *(f"{x:.6f}" for x in r[4:7]), r[7]] for r in rows)
    for r in rows:
        if "-" in r[3]:
            print(f"{r[2]:13s} {r[1]:10s} {r[0]:16s} {r[3]} {r[4]:+.4f} [{r[5]:+.4f}, {r[6]:+.4f}] {r[7]}")


if __name__ == "__main__":
    main()
