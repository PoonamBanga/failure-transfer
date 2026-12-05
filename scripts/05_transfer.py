"""Step 5, RQ3 (CPU): does a learned failure detector transfer to shifts it has not seen?

Protocols:
  loso              leave-one-group-out within one model: train on every other shift group,
                    test on the held-out group. Both severities of a corruption form one group,
                    so the held-out corruption is never seen at any severity.
  synth2nat         train on all synthetic shifts, test on each natural shift (headline experiment)
  cross             train on one model's shifts, test on another's, e.g. CIFAR-10-C on a CIFAR
                    ResNet-18 -> natural ImageNet shifts on ResNet-50. Use --train-* / --test-* flags.

    python scripts/05_transfer.py --protocol loso
    python scripts/05_transfer.py --protocol synth2nat
    python scripts/05_transfer.py --protocol cross --train-model resnet18_sn_seed0 --train-kind synthetic \
        --test-model resnet50 --test-kind natural

Every row compares the learned detector with (a) the single score that was best on the
*training* shifts and (b) MSP. The held-out shift's labels are used only for evaluation.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ftransfer.cache import load_scores  # noqa: E402
from ftransfer.metrics import aurc, augrc, failure_auroc  # noqa: E402
from ftransfer.transfer import fit_and_predict  # noqa: E402

DEFAULT_DETECTORS = ["msp", "max_logit", "energy", "entropy", "doctor", "margin", "mahalanobis", "knn", "gda"]


def load_model_scores(scores_dir: Path, model: str):
    mdir = scores_dir / model
    calib = load_scores(mdir / "id_calib.npz")
    shifts = {f.stem: load_scores(f) for f in sorted(mdir.glob("*.npz")) if f.stem not in ("id_calib", "id_test")}
    return calib, shifts


def evaluate(rows, protocol, model_desc, test_name, test_set, preds):
    for method, u in preds.items():
        rows.append({"protocol": protocol, "model": model_desc, "heldout": test_name,
                     "kind": test_set.meta.get("kind"), "accuracy": test_set.correct.mean(), "method": method,
                     "failure_auroc": failure_auroc(u, test_set.correct),
                     "aurc": aurc(u, test_set.correct), "augrc": augrc(u, test_set.correct)})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", choices=["loso", "synth2nat", "cross"], required=True)
    p.add_argument("--scores", default="scores")
    p.add_argument("--models", nargs="*", help="loso/synth2nat: models to run (default: all)")
    p.add_argument("--train-model")
    p.add_argument("--train-kind", default="synthetic")
    p.add_argument("--test-model")
    p.add_argument("--test-kind", default="natural")
    p.add_argument("--detectors", nargs="+", default=DEFAULT_DETECTORS)
    p.add_argument("--learner", choices=["logreg", "gbm"], default="logreg")
    p.add_argument("--norm", choices=["robust_z", "percentile"], default="robust_z")
    p.add_argument("--max-per-shift", type=int, default=5000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    scores_dir = Path(args.scores)
    rows = []
    kw = dict(detectors=args.detectors, learner=args.learner, norm=args.norm, max_per_block=args.max_per_shift)

    if args.protocol == "cross":
        tr_calib, tr_shifts = load_model_scores(scores_dir, args.train_model)
        te_calib, te_shifts = load_model_scores(scores_dir, args.test_model)
        train = [s for s in tr_shifts.values() if s.meta.get("kind") == args.train_kind]
        for name, s in te_shifts.items():
            if s.meta.get("kind") != args.test_kind:
                continue
            preds = fit_and_predict(train, [tr_calib] * len(train), s, te_calib, **kw)
            evaluate(rows, "cross", f"{args.train_model}->{args.test_model}", name, s, preds)
    else:
        models = args.models or sorted(d.name for d in scores_dir.iterdir() if (d / "id_calib.npz").exists())
        for m in models:
            calib, shifts = load_model_scores(scores_dir, m)
            if args.protocol == "loso":
                for group in sorted({s.meta["group"] for s in shifts.values()}):
                    train = [s for s in shifts.values() if s.meta["group"] != group]
                    for name, s in shifts.items():
                        if s.meta["group"] == group:
                            preds = fit_and_predict(train, [calib] * len(train), s, calib, **kw)
                            evaluate(rows, "loso", m, name, s, preds)
            else:
                train = [s for s in shifts.values() if s.meta.get("kind") == "synthetic"]
                if not train:
                    print(f"[{m}] no synthetic shifts; skipping")
                    continue
                for name, s in shifts.items():
                    if s.meta.get("kind") == "natural":
                        preds = fit_and_predict(train, [calib] * len(train), s, calib, **kw)
                        evaluate(rows, "synth2nat", m, name, s, preds)

    if not rows:
        sys.exit("nothing to evaluate: check --scores and that 02_score.py has run")
    out = Path(args.out or f"results/transfer_{args.protocol}_{args.learner}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    for r in rows:
        print(f"  {r['model']:28s} {r['heldout']:40s} {r['method']:36s} AUROC={r['failure_auroc']:.3f}")


if __name__ == "__main__":
    main()
