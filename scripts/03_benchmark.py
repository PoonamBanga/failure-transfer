"""Step 3, RQ1 (CPU): failure-detection metrics for every model x dataset x detector,
next to the standard OOD AUROC.

    python scripts/03_benchmark.py --scores scores --out results/benchmark.csv [--bootstrap 1000]

Columns: failure_auroc (main metric), aurc, e_aurc, augrc, fpr95, ood_auroc
(shift vs id_test; empty for id_test itself), accuracy, n, n_errors.
The gap between ood_auroc and failure_auroc is the first key finding.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ftransfer.cache import load_scores, reference_path  # noqa: E402
from ftransfer.metrics import FAILURE_METRICS, bootstrap_failure_auroc, ood_auroc, percentile_ci  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores")
    p.add_argument("--out", default="results/benchmark.csv")
    p.add_argument("--bootstrap", type=int, default=0,
                   help="bootstrap resamples: 95%% CI on failure AUROC and on its difference from MSP (paired)")
    args = p.parse_args()

    rows = []
    for mdir in sorted(Path(args.scores).iterdir()):
        if not mdir.is_dir() or not (mdir / "id_test.npz").exists():
            continue
        for f in sorted(mdir.glob("*.npz")):
            if f.stem == "id_calib":
                continue
            s = load_scores(f)
            id_test = load_scores(reference_path(mdir, f.stem, "test"))  # matched classes for ImageNet-R
            boot = bootstrap_failure_auroc(s.scores, s.correct, args.bootstrap) if args.bootstrap else None
            for det, u in s.scores.items():
                row = {"model": mdir.name, "dataset": f.stem, "kind": s.meta.get("kind"),
                       "group": s.meta.get("group"), "detector": det,
                       "accuracy": s.correct.mean(), "n": len(s), "n_errors": int((~s.correct).sum())}
                for name, fn in FAILURE_METRICS.items():
                    row[name] = fn(u, s.correct)
                row["ood_auroc"] = "" if f.stem == "id_test" else ood_auroc(id_test.scores[det], u)
                if boot is not None:
                    row["failure_auroc_lo"], row["failure_auroc_hi"] = percentile_ci(boot[det])
                    row["delta_vs_msp_lo"], row["delta_vs_msp_hi"] = percentile_ci(boot[det] - boot["msp"])
                rows.append(row)

    if not rows:
        sys.exit(f"no score files under {args.scores}; run 02_score.py first")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")

    print("\nbest detector by failure AUROC (model / dataset):")
    for key in sorted({(r["model"], r["dataset"]) for r in rows}):
        rs = [r for r in rows if (r["model"], r["dataset"]) == key]
        best = max(rs, key=lambda r: r["failure_auroc"])
        msp = next(r for r in rs if r["detector"] == "msp")
        print(f"  {key[0]:12s} {key[1]:40s} acc={best['accuracy']:.3f}  best={best['detector']:12s} "
              f"{best['failure_auroc']:.3f}  (msp {msp['failure_auroc']:.3f})")


if __name__ == "__main__":
    main()
