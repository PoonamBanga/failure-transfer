"""Step 9: how damaged is each model's confidence?

    python scripts/09_confidence_damage.py

Damage is what the best simple repair gains over MSP (failure AUROC) on the clean calib photos: a healthy model gains
almost nothing. The range comes from resampling the calib photos, with the repair chosen again on each resample. Writes
results/confidence_damage.csv, next to the detector's total gain (E minus A) from results/main_table.csv. --scores,
--main-table and --out do the same for another group of models.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("main_table", ROOT / "scripts" / "06_main_table.py")
main_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main_table)

from sklearn.metrics import roc_auc_score  # noqa: E402

from ftransfer.cache import load_cache, load_scores  # noqa: E402
from ftransfer.detectors import maxlogit_pnorm, msp, temperature_msp  # noqa: E402

RESAMPLES = 1000


def damage(model: str, scores: str = "scores") -> dict:
    calib = load_scores(ROOT / scores / model / "id_calib.npz")
    cache = load_cache(ROOT / "cache" / model / "imagenet_val.npz")
    where = {p: i for i, p in enumerate(cache.paths)}
    logits = cache.logits[[where[p] for p in calib.paths]]
    wrong = ~calib.correct
    # every candidate the main table chooses from, MSP first
    cand = np.stack([msp(logits)] + [temperature_msp(logits, t) for t in main_table.TEMPERATURES]
                    + [maxlogit_pnorm(logits, p) for p in main_table.P_NORMS])

    def gain(idx):
        auc = [roc_auc_score(wrong[idx], c[idx]) for c in cand]
        return max(auc) - auc[0]

    rng = np.random.default_rng(0)
    boot = [gain(rng.integers(0, len(wrong), len(wrong))) for _ in range(RESAMPLES)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"model": model, "damage": gain(np.arange(len(wrong))), "low": lo, "high": hi}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores")
    p.add_argument("--main-table", default="results/main_table.csv")
    p.add_argument("--out", default="results/confidence_damage.csv")
    p.add_argument("--digits", type=int, default=4)
    args = p.parse_args()
    with open(ROOT / args.main_table, newline="") as f:
        gain = {(r["model"], r["heldout"]): float(r["failure_auroc"]) for r in csv.DictReader(f) if r["row"] == "E-A"}
    models = sorted({m for m, _ in gain})
    with ProcessPoolExecutor(6) as pool:
        rows = sorted(pool.map(damage, models, [args.scores] * len(models)), key=lambda r: -r["damage"])
    for r in rows:
        for shift in ("natural_mean", "imagenet_v2", "imagenet_r", "imagenet_sketch"):
            r[f"gain_{shift}"] = gain[r["model"], shift]
        print(f"{r['model']:16s} damage {r['damage']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]  gain {r['gain_natural_mean']:+.4f}")
    with open(ROOT / args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: v if isinstance(v, str) else f"{v:.{args.digits}f}" for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
