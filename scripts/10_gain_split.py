"""Step 10 (CPU): split the gain of a learned failure detector into three parts, with stricter statistics.

    python scripts/06_main_table.py --bootstrap 0 --out /tmp/x.csv --save-to scores_detectors
    python scripts/10_gain_split.py --out results/gain_split.csv

    repair   B - A   what a simple confidence fix gives
    learn    D - B   what learning from clean photos adds to that
    shift    E - D   what seeing corrupted photos adds to that (our question)

The three parts add up to E - A. For every model, test set and part:
    lo, hi          95% range over the test photos and the training draws
    p, p_holm       is the difference zero? p_holm allows for asking the same question about every model and test set
    small           the whole 95% range lies within +-MARGIN, so the difference is too small to matter.
                    MARGIN was chosen after the main table was known.
Four metrics: failure AUROC (higher is better; the main one), AURC, AUGRC, and the error rate that is left when
the 20% least certain answers are refused (lower is better for these three). `better` says which way the gain goes.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.metrics import RANKED_METRICS, Ranked, bootstrap_p, holm, percentile_ci  # noqa: E402

METHODS = ["A_msp", "B_repair", "D_clean_all", "E_corrupted_all"]
PARTS = {"repair": ("B_repair", "A_msp"), "learn": ("D_clean_all", "B_repair"), "shift": ("E_corrupted_all", "D_clean_all")}
MARGIN = 0.01  # failure AUROC


def run(path, n_boot, seed):
    z = np.load(path)
    ok = z["correct"].astype(bool)
    ranked = {k: [Ranked(u, ok) for u in z[k]] for k in METHODS}
    ones = np.ones(len(ok))
    point = {k: np.mean([r.metrics(ones) for r in ranked[k]], axis=0) for k in METHODS}
    boot = {k: np.empty((n_boot, len(RANKED_METRICS))) for k in METHODS}
    rng = np.random.RandomState(seed)
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, len(ok), len(ok)), minlength=len(ok)).astype(np.float64)
        for k in METHODS:
            boot[k][b] = ranked[k][b % len(ranked[k])].metrics(w)
    return path.parent.name, path.stem, str(z["kind"]), point, boot


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detectors", default="scores_detectors", help="folder written by 06_main_table.py --save-to")
    p.add_argument("--kind", default="natural", help="natural or new_natural")
    p.add_argument("--average", nargs="+", metavar="MODEL", help="also write the average over these models on every test set "
                   "(model = \"average\"), outside the Holm correction")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--out", default="results/gain_split.csv")
    args = p.parse_args()
    paths = [f for f in sorted(Path(args.detectors).glob("*/*.npz")) if str(np.load(f)["kind"]) == args.kind]
    seeds = {n: 1000 + j for j, n in enumerate(sorted({f.stem for f in paths}))}  # same resamples for every model
    done = Parallel(n_jobs=min(6, len(paths)))(delayed(run)(f, args.bootstrap, seeds[f.stem]) for f in paths)

    results = {(m, n): (point, boot) for m, n, _, point, boot in done}
    if args.kind == "natural":  # the new sets are not averaged: two of them share photos
        for m in sorted({m for m, _ in results}):
            mine = [results[m, n] for n in seeds]
            results[m, "natural_mean"] = tuple({k: np.mean([r[i][k] for r in mine], axis=0) for k in METHODS} for i in (0, 1))

    averaged = {}
    if args.average:
        for n in sorted({n for _, n in results}):
            mine = [results[m, n] for m in args.average]
            averaged["average", n] = tuple({k: np.mean([r[i][k] for r in mine], axis=0) for k in METHODS} for i in (0, 1))

    rows = []
    for i, metric in enumerate(RANKED_METRICS):
        sign = 1 if metric == "failure_auroc" else -1
        for part, (x, y) in PARTS.items():
            block = []
            for (m, n), (point, boot) in {**results, **averaged}.items():
                diff = boot[x][:, i] - boot[y][:, i]
                lo, hi = percentile_ci(diff)
                gain = point[x][i] - point[y][i]
                block.append({"metric": metric, "part": part, "model": m, "heldout": n, "gain": gain, "lo": lo, "hi": hi,
                              "better": "yes" if gain * sign > 0 else "no", "p": bootstrap_p(diff), "p_holm": "",
                              "small": ("yes" if max(abs(lo), abs(hi)) < MARGIN else "no") if metric == "failure_auroc" else ""})
            single = [r for r in block if r["heldout"] != "natural_mean" and r["model"] != "average"]
            for r, q in zip(single, holm([r["p"] for r in single])):
                r["p_holm"] = q
            rows += block
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    for r in rows:
        if r["part"] == "shift":
            print(f"  {r['metric']:14s} {r['model']:16s} {r['heldout']:22s} {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] "
                  f"p_holm={r['p_holm'] if r['p_holm'] == '' else round(r['p_holm'], 4)} small={r['small']}")


if __name__ == "__main__":
    main()
