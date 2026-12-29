"""Step 5, RQ3 (CPU): does a learned failure detector transfer to shifts it has not seen?

Protocols:
  loso              leave-one-group-out within one model: train on every other shift group,
                    test on the held-out group. Both severities of a corruption form one group,
                    so the held-out corruption is never seen at any severity.
  synth2nat         train on all synthetic shifts, test on each natural shift (headline experiment)
  cross             train on one model's shifts, test on another's, e.g. CIFAR-10-C on a CIFAR
                    ResNet-18 -> natural ImageNet shifts on ResNet-50. Use --train-* / --test-* flags.

  clean_vs_synth    does the detector need shifted training images at all? Train once on clean ID images and
                    once on synthetic shifts, with the same number of images, and test both on each natural
                    shift. Repeated over --draws random training samples and averaged.

    python scripts/05_transfer.py --protocol loso
    python scripts/05_transfer.py --protocol synth2nat --groups default --bootstrap 1000
    python scripts/05_transfer.py --protocol cross --train-model resnet18_sn_seed0 --train-kind synthetic \
        --test-model resnet50 --test-kind natural
    python scripts/05_transfer.py --protocol clean_vs_synth --train-sizes 5000 30000 --bootstrap 1000

--groups trains one learned detector per group of scores, on the same data, in one run:
  default           conf (6 logit scores), ood (Mahalanobis, kNN, GDA) and both
  all               one detector on all 9 scores (the original setup)
  name=a,b,c ...    your own groups
Every row also reports the single score that was best on the *training* shifts (per group), MSP,
and SIRC where it was scored. The held-out shift's labels are used only for evaluation. Each shift
is standardised against its matching in-distribution calib scores (ImageNet-R: the same 200 classes).

With --bootstrap N, every method gets a 95% CI on failure AUROC and a paired CI on its difference
from MSP, and each pair of groups gets a paired difference row (method "delta[a-b]").
"""
from __future__ import annotations

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import load_scores, reference_path  # noqa: E402
from ftransfer.detectors import SIRC_PAIRS  # noqa: E402
from ftransfer.metrics import aurc, augrc, bootstrap_failure_auroc, failure_auroc, percentile_ci  # noqa: E402
from ftransfer.transfer import feature_matrix, fit_and_predict, make_learner, wrong_score  # noqa: E402

CONF = ["msp", "max_logit", "energy", "entropy", "doctor", "margin"]
OOD = ["mahalanobis", "knn", "gda"]
DEFAULT_DETECTORS = CONF + OOD
GROUP_PRESETS = {"default": {"conf": CONF, "ood": OOD, "both": CONF + OOD}, "all": {"all": DEFAULT_DETECTORS}}
TEST_ONLY = ("new_natural", "drawn")  # kinds of shift that nothing may be trained or tuned on
BASELINES = ["msp", *SIRC_PAIRS]  # MSP and every SIRC variant


def parse_groups(specs):
    if len(specs) == 1 and specs[0] in GROUP_PRESETS:
        return GROUP_PRESETS[specs[0]]
    groups = {}
    for spec in specs:
        name, _, dets = spec.partition("=")
        if not dets:
            raise SystemExit(f"--groups: expected name=det1,det2 or a preset {list(GROUP_PRESETS)}, got {spec!r}")
        groups[name] = dets.split(",")
    return groups


def load_model_scores(scores_dir: Path, model: str):
    """Shift scores and, for each shift, its matching in-distribution calib scores. The sets kept for testing a
    prediction (TEST_ONLY) are left out: leave-one-shift-out would train on them, and ObjectNet may never be used for training."""
    mdir = scores_dir / model
    shifts = {f.stem: load_scores(f) for f in sorted(mdir.glob("*.npz")) if f.stem not in ("id_calib", "id_test")}
    shifts = {n: s for n, s in shifts.items() if s.meta.get("kind") not in TEST_ONLY}
    calib_paths = {name: reference_path(mdir, name, "calib") for name in shifts}
    loaded = {p: load_scores(p) for p in set(calib_paths.values())}
    return shifts, {name: loaded[p] for name, p in calib_paths.items()}


def run_all_groups(train_names, test_name, shifts, calibs, groups, kw):
    train = [shifts[n] for n in train_names]
    tcal = [calibs[n] for n in train_names]
    preds = {}
    for tag, dets in groups.items():
        preds.update(fit_and_predict(train, tcal, shifts[test_name], calibs[test_name], dets, tag=tag,
                                     baselines=[b for b in BASELINES if b in shifts[test_name].scores], **kw))
    return preds


def evaluate(rows, protocol, model_desc, test_name, test_set, preds, n_boot):
    base = {"protocol": protocol, "model": model_desc, "heldout": test_name, "kind": test_set.meta.get("kind"),
            "accuracy": test_set.correct.mean()}
    boot = bootstrap_failure_auroc(preds, test_set.correct, n_boot) if n_boot else None
    for method, u in preds.items():
        row = {**base, "method": method, "failure_auroc": failure_auroc(u, test_set.correct),
               "aurc": aurc(u, test_set.correct), "augrc": augrc(u, test_set.correct)}
        if boot is not None:
            row["failure_auroc_lo"], row["failure_auroc_hi"] = percentile_ci(boot[method])
            d = boot[method] - boot["msp"]
            row["delta_vs_msp"] = row["failure_auroc"] - failure_auroc(preds["msp"], test_set.correct)
            row["delta_vs_msp_lo"], row["delta_vs_msp_hi"] = percentile_ci(d)
        rows.append(row)
    if boot is not None:
        learned = [m for m in preds if m.startswith("learned_")]
        for a, b in combinations(learned, 2):
            tag_a, tag_b = a[a.index("[") + 1:-1], b[b.index("[") + 1:-1]
            d = boot[a] - boot[b]
            lo, hi = percentile_ci(d)
            rows.append({**base, "method": f"delta[{tag_a}-{tag_b}]",
                         "failure_auroc": failure_auroc(preds[a], test_set.correct)
                         - failure_auroc(preds[b], test_set.correct),
                         "aurc": "", "augrc": "", "failure_auroc_lo": lo, "failure_auroc_hi": hi})


def clean_vs_synth(scores_dir, m, groups, sizes, draws, n_boot, learner, norm):
    """Learned detectors trained on n clean images vs n synthetic-shift images. The clean pool is the ID
    calib + test images: the feature detectors were not fitted on them. AUROCs are averaged over the draws;
    intervals resample the test images, and draw_sd is the spread over the training draws."""
    shifts, calibs = load_model_scores(scores_dir, m)
    id_calib, id_test = (load_scores(scores_dir / m / f"id_{x}.npz") for x in ("calib", "test"))
    synth = [n for n, s in shifts.items() if s.meta.get("kind") == "synthetic"]
    natural = [n for n, s in shifts.items() if s.meta.get("kind") == "natural"]
    pools = {"clean": [(id_calib, id_calib), (id_test, id_calib)], "synthetic": [(shifts[n], calibs[n]) for n in synth]}
    size_of = {k: sum(len(s) for s, _ in v) for k, v in pools.items()}
    for n in sizes:
        if n > min(size_of.values()):
            raise SystemExit(f"--train-sizes {n}: only {size_of} images available")

    preds, share = {name: {"msp": shifts[name].scores["msp"]} for name in natural}, {}
    for src, sets in pools.items():
        y = np.concatenate([~s.correct for s, _ in sets]).astype(int)
        for tag, dets in groups.items():
            x = np.vstack([feature_matrix(s, c, dets, norm) for s, c in sets])
            x_test = {name: feature_matrix(shifts[name], calibs[name], dets, norm) for name in natural}
            for n in sizes:
                for d in range(draws):
                    idx = np.random.RandomState(d).choice(len(y), size=n, replace=False)
                    share.setdefault((src, n), []).append(y[idx].mean())
                    model = make_learner(learner, d).fit(x[idx], y[idx])
                    for name in natural:
                        preds[name][src, tag, n, d] = wrong_score(model, x_test[name])

    # per shift: point estimates [draws] and bootstrap samples [n_boot], one entry per method
    point, boot = {}, {}
    for i, name in enumerate(natural):
        ok = shifts[name].correct
        b = bootstrap_failure_auroc(preds[name], ok, n_boot, seed=i) if n_boot else None
        a = {k: failure_auroc(u, ok) for k, u in preds[name].items()}
        keys = {k[:3] for k in a if k != "msp"}
        point[name] = {"msp": np.full(draws, a["msp"]), **{k: np.array([a[(*k, d)] for d in range(draws)]) for k in keys}}
        if b is not None:
            boot[name] = {"msp": b["msp"], **{k: np.mean([b[(*k, d)] for d in range(draws)], axis=0) for k in keys}}
    point["natural_mean"] = {k: np.mean([point[n][k] for n in natural], axis=0) for k in point[natural[0]]}
    if n_boot:
        boot["natural_mean"] = {k: np.mean([boot[n][k] for n in natural], axis=0) for k in boot[natural[0]]}

    rows = []
    for name in [*natural, "natural_mean"]:
        def row(method, value, samples, **extra):
            r = {"protocol": "clean_vs_synth", "model": m, "heldout": name, "kind": "natural", "method": method,
                 "failure_auroc": value.mean(), "draw_sd": value.std(ddof=1) if draws > 1 else "", "draws": draws, **extra}
            if n_boot:
                r["failure_auroc_lo"], r["failure_auroc_hi"] = percentile_ci(samples(boot[name]))
            rows.append(r)

        pt = point[name]
        row("msp", pt["msp"], lambda b: b["msp"])
        for n in sizes:
            for tag in groups:
                for src in pools:
                    k = (src, tag, n)
                    extra = {"train_images": n, "train_error_rate": np.mean(share[src, n]),
                             "delta_vs_msp": (pt[k] - pt["msp"]).mean()}
                    if n_boot:
                        extra["delta_vs_msp_lo"], extra["delta_vs_msp_hi"] = percentile_ci(boot[name][k] - boot[name]["msp"])
                    row(f"learned_{learner}[{tag}]<-{src}", pt[k], lambda b, k=k: b[k], **extra)
                c, s = ("clean", tag, n), ("synthetic", tag, n)
                row(f"delta[synthetic-clean][{tag}]", pt[s] - pt[c], lambda b, c=c, s=s: b[s] - b[c], train_images=n)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", choices=["loso", "synth2nat", "cross", "clean_vs_synth"], required=True)
    p.add_argument("--scores", default="scores")
    p.add_argument("--models", nargs="*", help="loso/synth2nat: models to run (default: all)")
    p.add_argument("--train-model")
    p.add_argument("--train-kind", default="synthetic")
    p.add_argument("--test-model")
    p.add_argument("--test-kind", default="natural")
    p.add_argument("--groups", nargs="+", default=["default"])
    p.add_argument("--detectors", nargs="+", help="shorthand for one group: --groups custom=<these>")
    p.add_argument("--learner", choices=["logreg", "gbm"], default="logreg")
    p.add_argument("--norm", choices=["robust_z", "percentile"], default="robust_z")
    p.add_argument("--max-per-shift", type=int, default=5000)
    p.add_argument("--bootstrap", type=int, default=0)
    p.add_argument("--train-sizes", type=int, nargs="+", default=[5000, 30000], help="clean_vs_synth: training images")
    p.add_argument("--draws", type=int, default=10, help="clean_vs_synth: random training samples to average over")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    groups = {"custom": args.detectors} if args.detectors else parse_groups(args.groups)
    scores_dir = Path(args.scores)
    rows = []
    kw = dict(learner=args.learner, norm=args.norm, max_per_block=args.max_per_shift)

    if args.protocol == "cross":
        tr_shifts, tr_calibs = load_model_scores(scores_dir, args.train_model)
        te_shifts, te_calibs = load_model_scores(scores_dir, args.test_model)
        train_names = [n for n, s in tr_shifts.items() if s.meta.get("kind") == args.train_kind]
        for name, s in te_shifts.items():
            if s.meta.get("kind") != args.test_kind:
                continue
            train = [tr_shifts[n] for n in train_names]
            tcal = [tr_calibs[n] for n in train_names]
            preds = {}
            for tag, dets in groups.items():
                preds.update(fit_and_predict(train, tcal, s, te_calibs[name], dets, tag=tag,
                                             baselines=[b for b in BASELINES if b in s.scores], **kw))
            evaluate(rows, "cross", f"{args.train_model}->{args.test_model}", name, s, preds, args.bootstrap)
    else:
        models = args.models or sorted(d.name for d in scores_dir.iterdir() if (d / "id_calib.npz").exists())
        if args.protocol == "clean_vs_synth":
            done = Parallel(n_jobs=min(3, len(models)))(
                delayed(clean_vs_synth)(scores_dir, m, groups, args.train_sizes, args.draws, args.bootstrap,
                                        args.learner, args.norm) for m in models)
            rows = [r for part in done for r in part]
            models = []
        for m in models:
            shifts, calibs = load_model_scores(scores_dir, m)
            if args.protocol == "loso":
                for group in sorted({s.meta["group"] for s in shifts.values()}):
                    train_names = [n for n, s in shifts.items() if s.meta["group"] != group]
                    for name, s in shifts.items():
                        if s.meta["group"] == group:
                            preds = run_all_groups(train_names, name, shifts, calibs, groups, kw)
                            evaluate(rows, "loso", m, name, s, preds, args.bootstrap)
            else:
                train_names = [n for n, s in shifts.items() if s.meta.get("kind") == "synthetic"]
                if not train_names:
                    print(f"[{m}] no synthetic shifts; skipping")
                    continue
                for name, s in shifts.items():
                    if s.meta.get("kind") == "natural":
                        preds = run_all_groups(train_names, name, shifts, calibs, groups, kw)
                        evaluate(rows, "synth2nat", m, name, s, preds, args.bootstrap)

    if not rows:
        sys.exit("nothing to evaluate: check --scores and that 02_score.py has run")
    out = Path(args.out or f"results/transfer_{args.protocol}_{args.learner}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    for r in rows:
        ci = f"  [{r['failure_auroc_lo']:.3f}, {r['failure_auroc_hi']:.3f}]" if "failure_auroc_lo" in r else ""
        print(f"  {r['model']:28s} {r['heldout']:40s} {r['method']:40s} {r['failure_auroc']:+.3f}{ci}")


if __name__ == "__main__":
    np.seterr(over="ignore")
    main()
