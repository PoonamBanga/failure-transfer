"""Task A (report/NEXT_TASKS.md): does our CANARY behave like the published one (arXiv 2610.33063, version 1)?

    python scripts/14_canary_published.py --models resnet50_a1 vit_b16

The rule was written in JOURNAL.md (section 21) before this was run. As close to the paper as our data allows:
- The model may choose any of the 1,000 classes on every set: pred = logits.argmax(1).
- CANARY is fitted on imagenet_train100 (100 training photos per class); Canary.fit keeps the correctly answered ones.
- k is set by hand: 50 (main) and 20. The paper's k = 100 is impossible with at most 100 photos per class.
- w: the best of 0, 0.05, ..., 1 on one random half of imagenet_val, five times, then the average.
- Percentiles against all correctly answered imagenet_val photos.
- Nothing is chosen on ImageNet-R or ObjectNet.
Writes results/canary_vs_published.csv (rows of other models already in it are kept). Changes nothing in
ftransfer/canary.py or in any existing table. Needs cache/<model>/imagenet_train100.npz; for resnet50_a1 run first:

    python scripts/01_extract.py --config configs/experiment.json --family imagenet --precision fp32 \\
        --num-workers 8 --batch-size 64 --models resnet50_a1 --datasets imagenet_train100
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ftransfer.cache import load_cache  # noqa: E402
from ftransfer.canary import WEIGHTS, Canary  # noqa: E402
from ftransfer.detectors import msp  # noqa: E402
from ftransfer.metrics import bootstrap_failure_auroc, e_aurc, failure_auroc, percentile_ci  # noqa: E402

NAN = float("nan")
# (model, test set): MSP AUROC, CANARY AUROC, gain, MSP e-AURC x 1000, CANARY e-AURC x 1000, where in the paper
PUBLISHED = {
    ("resnet50_a1", "imagenet_val"): (0.8757, NAN, NAN, NAN, NAN, "Table 7"),
    ("resnet50_a1", "imagenet_r"): (0.8244, 0.8306, 0.0062, 126.9, 121.4, "Table 10"),
    ("resnet50_a1", "objectnet"): (0.8104, 0.8121, 0.0018, 120.1, 118.4, "Table 14"),
    ("vit_b16", "imagenet_val"): (0.8651, NAN, NAN, NAN, NAN, "Table 7"),
    ("vit_b16", "objectnet"): (NAN, NAN, 0.0104, NAN, NAN, "Section 6.2 (augreg2 control)"),
}
NOT_PUBLISHED = (NAN, NAN, NAN, NAN, NAN, "")
TEST_SETS = ("imagenet_val", "imagenet_r", "objectnet")
KS = (50, 20)
MAIN_K = 50
TOLERANCE = 0.005
N_HALVES = 5
COLUMNS = ["model", "test_set", "k", "in_pass_rule", "passes", "gain_published", "gain_ours", "gain_low", "gain_high",
           "msp_auroc_published", "msp_auroc_ours", "canary_auroc_published", "canary_auroc_ours",
           "msp_eaurc_published", "msp_eaurc_ours", "canary_eaurc_published", "canary_eaurc_ours",
           "w", "w_per_half", "n", "accuracy", "where_in_paper", "note"]


def choose_w(parts, correct, n_halves: int = N_HALVES, seed: int = 0):
    """The paper's rule for w: the best weight on one random half of the clean images, `n_halves` times, then
    the average. `parts` = (ln s_m, ln s_r) of every image. Ties go to the smaller weight, as in Canary.tune."""
    correct = np.asarray(correct, dtype=bool)
    rng = np.random.RandomState(seed)
    best = []
    for _ in range(n_halves):
        half = rng.permutation(len(correct))[: len(correct) // 2]
        auroc = [failure_auroc(Canary._mix((parts[0][half], parts[1][half]), w), correct[half]) for w in WEIGHTS]
        best.append(float(WEIGHTS[int(np.nanargmax(auroc))]))
    return float(np.mean(best)), best


def passes(ours: float, published: float, tolerance: float = TOLERANCE):
    """The pass rule in JOURNAL.md: same sign as the published gain and within `tolerance` of it.
    None when nothing was published."""
    if not np.isfinite(published):
        return None
    return bool(np.sign(ours) == np.sign(published) and abs(ours - published) <= tolerance + 1e-12)


def run_model(m: str, cache_dir: Path, n_boot: int, seed: int) -> list:
    t0 = time.time()
    fit = load_cache(cache_dir / m / "imagenet_train100.npz")
    canary = Canary().fit(fit.features, fit.labels, fit.logits.argmax(1))
    n_fit, n_kept = len(fit.labels), sum(len(b) for b in canary.bank_.values())
    smallest = min(len(b) for b in canary.bank_.values())
    print(f"[{m}] fitted on {n_kept} of {n_fit} training photos (answered correctly), {len(canary.bank_)} classes, "
          f"fewest per class {smallest}, directions={canary.n_directions_}", flush=True)
    del fit
    gc.collect()

    val = load_cache(cache_dir / m / "imagenet_val.npz")
    val_pred = val.logits.argmax(1)
    val_ok = val_pred == val.labels
    val_u = msp(val.logits)
    val_d = canary.distances(val.features, val_pred, KS)
    ref = {k: (val_u[val_ok], val_d[k][val_ok]) for k in KS}
    w = {k: choose_w(Canary._log_percentiles(val_u, val_d[k], *ref[k]), val_ok, seed=seed) for k in KS}
    for k in KS:
        print(f"[{m}] k={k}: w per half {w[k][1]} -> w={w[k][0]:.3f}", flush=True)

    rows = []
    for t in TEST_SETS:
        path = cache_dir / m / f"{t}.npz"
        if not path.exists():
            print(f"[{m}] no {path}, skipped", flush=True)
            continue
        c = val if t == "imagenet_val" else load_cache(path)
        assert c.logits.shape[1] == 1000 and c.labels.max() < 1000, "expected all 1,000 classes"
        pred = c.logits.argmax(1)  # any of the 1,000 classes, also on ImageNet-R and ObjectNet
        ok = pred == c.labels
        u = msp(c.logits)
        d = val_d if t == "imagenet_val" else canary.distances(c.features, pred, KS)
        pub = PUBLISHED.get((m, t), NOT_PUBLISHED)
        for k in KS:
            canary.k, canary.w = k, w[k][0]
            s = canary.score(u, d[k], *ref[k])
            boot = bootstrap_failure_auroc({"msp": u, "canary": s}, ok, n_boot=n_boot, seed=seed)
            low, high = percentile_ci(boot["canary"] - boot["msp"])
            a_msp, a_canary = failure_auroc(u, ok), failure_auroc(s, ok)
            in_rule = k == MAIN_K and np.isfinite(pub[2])
            verdict = passes(a_canary - a_msp, pub[2]) if in_rule else None
            rows.append({
                "model": m, "test_set": t, "k": k, "in_pass_rule": in_rule,
                "passes": "" if verdict is None else ("yes" if verdict else "no"),
                "gain_published": pub[2], "gain_ours": a_canary - a_msp, "gain_low": low, "gain_high": high,
                "msp_auroc_published": pub[0], "msp_auroc_ours": a_msp,
                "canary_auroc_published": pub[1], "canary_auroc_ours": a_canary,
                "msp_eaurc_published": pub[3], "msp_eaurc_ours": 1000 * e_aurc(u, ok),
                "canary_eaurc_published": pub[4], "canary_eaurc_ours": 1000 * e_aurc(s, ok),
                "w": w[k][0], "w_per_half": " ".join(f"{x:.2f}" for x in w[k][1]),
                "n": len(ok), "accuracy": float(ok.mean()), "where_in_paper": pub[5],
                "note": "w chosen on these photos" if t == "imagenet_val" else "",
            })
            r = rows[-1]
            print(f"[{m}] {t:12s} k={k:<3d} MSP {a_msp:.4f}  CANARY {a_canary:.4f}  gain {r['gain_ours']:+.4f} "
                  f"[{low:+.4f}, {high:+.4f}]  published {pub[2]:+.4f}  {r['passes']}", flush=True)
        if c is not val:
            del c
            gc.collect()
    print(f"[{m}] done in {time.time() - t0:.0f} s", flush=True)
    return rows


def write_rows(out: Path, rows: list, models) -> None:
    """Replace the rows of `models` in `out` and keep everything else."""
    keep = []
    if out.exists():
        with open(out, newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["model"] not in models]
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else v  # noqa: E731
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        for r in keep + [{k: fmt(v) for k, v in r.items()} for r in rows]:
            wr.writerow(r)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["resnet50_a1", "vit_b16"])
    p.add_argument("--cache", default=str(ROOT / "cache"))
    p.add_argument("--out", default=str(ROOT / "results" / "canary_vs_published.csv"))
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cache_dir, done, rows = Path(args.cache), [], []
    for m in args.models:
        if not (cache_dir / m / "imagenet_train100.npz").exists():
            print(f"[{m}] no {cache_dir / m / 'imagenet_train100.npz'}: extract it first (see the top of this file)")
            continue
        rows += run_model(m, cache_dir, args.bootstrap, args.seed)
        done.append(m)
    if done:
        write_rows(Path(args.out), rows, done)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
