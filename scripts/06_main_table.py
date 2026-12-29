"""Step 6 (CPU): what does a failure detector gain from seeing shifted images, beyond a simple confidence fix?

    python scripts/06_main_table.py --bootstrap 1000 --out results/main_table.csv

Every row is tested on the same natural shifts:
    A  MSP
    B  simple repair, tuned on clean calib images: temperature scaling or MaxLogit-pNorm
    S  SIRC, the version that is best on the clean calib images
    N  CANARY, adapted to our fitting set (ftransfer/canary.py); fitted and tuned on clean images only
    C  detector trained on clean images, confidence scores only
    D  detector trained on clean images, all 9 scores         D - C: value of the OOD scores
    E  detector trained on corrupted images, all 9 scores     E - D: value of seeing (synthetic) shift
    F  detector trained on the other natural shifts, all 9    F - E: do real shifts teach more?
    D+, E+  D and E with CANARY's distance as a tenth score   E+ - N: is seeing shift worth more than CANARY,
                                                              once both have the same information?

The training sets are matched. Every clean test photo also has one version with a random corruption
(imagenet_c_mix). Each draw takes --photos photos at random: C and D see them clean, E sees the corrupted
version of the same photos. Corrupted photos are answered wrongly far more often, and extra mistakes would be an
unfair advantage, so within a draw both sets are cut to the same number of wrong and of right answers.
F gets the same numbers, half from each of the other two natural shifts.

--test-kind picks other test sets with the same training (scripts/run_new_shifts.sh). Row F and the average over the
shifts exist only for the three main shifts.

Everything is averaged over --draws training draws. Each bootstrap resample of the test images uses
one draw, so the 95% intervals cover both the test images and which photos were drawn for training.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.canary import NO_IMAGES, Canary  # noqa: E402
from ftransfer.cache import MATCHED_DIR, load_cache, load_scores, reference_path  # noqa: E402
from ftransfer.detectors import SIRC_PAIRS, maxlogit_pnorm, msp, temperature_msp  # noqa: E402
from ftransfer.scoring import restrict_to_classes  # noqa: E402
from ftransfer.metrics import _tie_groups, _weighted_auroc, aurc, failure_auroc, percentile_ci  # noqa: E402
from ftransfer.transfer import feature_matrix, make_learner, matched_draw, wrong_score  # noqa: E402

CONF = ["msp", "max_logit", "energy", "entropy", "doctor", "margin"]
ALL = CONF + ["mahalanobis", "knn", "gda"]
TEMPERATURES = np.geomspace(0.05, 20, 40)
P_NORMS = range(1, 11)
TRAINED = ["C_clean_conf", "D_clean_all", "E_corrupted_all", "F_natural_all", "D+_clean", "E+_corrupted"]
GAPS = [("B_repair", "A_msp"), ("D_clean_all", "A_msp"), ("E_corrupted_all", "A_msp"),
        ("C_clean_conf", "B_repair"), ("D_clean_all", "C_clean_conf"),
        ("E_corrupted_all", "D_clean_all"), ("E_corrupted_all", "B_repair"), ("F_natural_all", "E_corrupted_all"),
        ("N_canary", "A_msp"), ("D_clean_all", "N_canary"), ("E_corrupted_all", "N_canary"),
        ("E+_corrupted", "N_canary"), ("E+_corrupted", "D+_clean")]


def tune_repairs(logits, correct):
    """Temperature and p with the best failure AUROC on clean calib images. MSP itself competes, so
    the repair falls back to it when neither fix helps on clean images."""
    temp = {t: failure_auroc(temperature_msp(logits, t), correct) for t in TEMPERATURES}
    norm = {p: failure_auroc(maxlogit_pnorm(logits, p), correct) for p in P_NORMS}
    t, p = max(temp, key=temp.get), max(norm, key=norm.get)
    calib = {"A_msp": failure_auroc(msp(logits), correct), "B_temperature": temp[t], "B_pnorm": norm[p]}
    return float(t), int(p), max(calib, key=calib.get), calib


def fit_canary(m, id_cache, calib, clean, fit_cache):
    """Fit on clean photos, choose k and w on the clean calib split. Default fitting photos: the clean photos
    that are in neither the calib nor the test split, the same ones the OOD scores were fitted on."""
    where = {p: i for i, p in enumerate(id_cache.paths)}
    calib_cache = id_cache.subset([where[p] for p in calib.paths])
    if fit_cache is None:
        used = set(calib.paths) | set(clean.paths)
        fit_cache = id_cache.subset([i for p, i in where.items() if p not in used])
    canary = Canary().fit(fit_cache.features, fit_cache.labels, fit_cache.logits.argmax(1))
    canary.tune(calib_cache.features, calib.pred, calib.scores["msp"], calib.correct)
    print(f"[{m}] CANARY fitted on {len(fit_cache.labels)} photos, directions={canary.n_directions_} k={canary.k} w={canary.w:.2f} "
          f"calib failure AUROC: distance={canary.k_auroc_[canary.k]:.4f}, mix={canary.w_auroc_[canary.w]:.4f}", flush=True)
    return canary, calib_cache


def real_distance(d, floor=0.0):
    """For the learned detectors: images without a distance get the largest real one instead of NO_IMAGES."""
    real = d < NO_IMAGES
    return np.where(real, d, max(floor, d[real].max()))


def canary_score(canary, calib_cache, shift_cache, s, ref):
    """CANARY's score. Percentiles are taken against correct clean photos scored over the same classes as the
    shift. Also stores the distances in `s` and `ref` as "canary_distance", for the detectors D+ and E+."""
    if shift_cache.class_subset is not None:
        calib_cache = restrict_to_classes(calib_cache, shift_cache.class_subset)
    if not np.array_equal(calib_cache.paths, ref.paths):
        raise SystemExit("CANARY's clean reference does not match the saved scores")
    ok, d, d_ref = ref.correct, canary.distance(shift_cache.features, s.pred), canary.distance(calib_cache.features, ref.pred)
    ref.scores["canary_distance"] = real_distance(d_ref)
    s.scores["canary_distance"] = real_distance(d, ref.scores["canary_distance"].max())
    return canary.score(s.scores["msp"], d, ref.scores["msp"][ok], d_ref[ok])


def run_model(scores_dir, cache_dir, id_name, mix_name, m, photos, draws, n_boot, learner, canary_fit=None, test_kind="natural", save_to=None, skip_natural_row=False):
    mdir, cdir = Path(scores_dir) / m, Path(cache_dir) / m
    load = lambda n: (load_scores(mdir / f"{n}.npz"), load_scores(reference_path(mdir, n, "calib")))  # noqa: E731
    shifts = {f.stem: load(f.stem) for f in sorted(mdir.glob("*.npz")) if f.stem not in ("id_calib", "id_test")}
    natural = [n for n, (s, _) in shifts.items() if s.meta["kind"] == test_kind]
    if not natural:
        raise SystemExit(f"[{m}] no scored shifts of kind {test_kind}")
    main_shifts = test_kind == "natural"
    with_f = main_shifts and not skip_natural_row
    trained = [k for k in TRAINED if with_f or k != "F_natural_all"]
    calib, clean = load_scores(mdir / "id_calib.npz"), load_scores(mdir / "id_test.npz")
    mix = load_scores(mdir / MATCHED_DIR / f"{mix_name}.npz")

    # B and S: tuned on the clean calib split
    id_cache = load_cache(cdir / f"{id_name}.npz")
    where = {p: i for i, p in enumerate(id_cache.paths)}
    calib_logits = id_cache.logits[[where[p] for p in calib.paths]]
    temp, p_norm, repair, on_calib = tune_repairs(calib_logits, calib.correct)
    best_sirc = max((k for k in SIRC_PAIRS if k in calib.scores),
                    key=lambda k: failure_auroc(calib.scores[k], calib.correct))
    print(f"[{m}] T={temp:.2f} p={p_norm} repair={repair} sirc={best_sirc} calib failure AUROC: "
          + ", ".join(f"{k}={v:.4f}" for k, v in on_calib.items()), flush=True)

    canary, calib_cache = fit_canary(m, id_cache, calib, clean, load_cache(cdir / f"{canary_fit}.npz") if canary_fit else None)

    if not np.array_equal(clean.paths, mix.paths):
        raise SystemExit(f"{mix_name} does not hold the same photos as the clean test split")
    x_clean, y_clean = feature_matrix(clean, calib, ALL), ~clean.correct
    x_mix, y_mix = feature_matrix(mix, calib, ALL), ~mix.correct
    x_nat = {n: feature_matrix(*shifts[n], ALL) for n in natural}
    n_conf = len(CONF)

    out, boots, fixed, points, train_n = [], {}, {}, {}, []
    preds = {n: {} for n in natural}
    for n in natural:
        s, c = shifts[n][0], load_cache(cdir / f"{n}.npz")
        logits = c.logits if c.class_subset is None else c.logits[:, c.class_subset]
        fixed[n] = {"A_msp": s.scores["msp"], "B_temperature": temperature_msp(logits, temp),
                    "B_pnorm": maxlogit_pnorm(logits, p_norm), "S_sirc": s.scores[best_sirc]}
        fixed[n]["B_repair"] = fixed[n][repair]
        fixed[n]["N_canary"] = canary_score(canary, calib_cache, c, *shifts[n])

    # D+ and E+: the same matrices with CANARY's distance as a tenth column
    for s, feats in ((calib, calib_cache.features), (clean, id_cache.features[[where[p] for p in clean.paths]]),
                     (mix, load_cache(cdir / f"{mix_name}.npz").features)):
        s.scores["canary_distance"] = real_distance(canary.distance(feats, s.pred), calib.scores.get("canary_distance", np.zeros(1)).max())
    plus = lambda x, s, ref: np.hstack([x, feature_matrix(s, ref, ["canary_distance"])])  # noqa: E731
    x_clean10, x_mix10 = plus(x_clean, clean, calib), plus(x_mix, mix, calib)
    x_nat10 = {n: plus(x_nat[n], *shifts[n]) for n in natural}

    fit = lambda x, y: make_learner(learner).fit(x, y.astype(int))  # noqa: E731
    for d in range(draws):
        rng = np.random.RandomState(d)
        c_idx, m_idx, n_wrong, n_right = matched_draw(rng, y_clean, y_mix, photos)
        train_n.append((n_wrong + n_right, n_wrong))
        models = {"C_clean_conf": fit(x_clean[c_idx][:, :n_conf], y_clean[c_idx]),
                  "D_clean_all": fit(x_clean[c_idx], y_clean[c_idx]),
                  "E_corrupted_all": fit(x_mix[m_idx], y_mix[m_idx]),
                  "D+_clean": fit(x_clean10[c_idx], y_clean[c_idx]),
                  "E+_corrupted": fit(x_mix10[m_idx], y_mix[m_idx])}
        for n in natural:
            for k, model in models.items():
                x = x_nat[n][:, :n_conf] if k == "C_clean_conf" else x_nat10[n] if "+" in k else x_nat[n]
                preds[n][k, d] = wrong_score(model, x)
            if not with_f:
                continue
            others = [o for o in natural if o != n]  # half from each of the other two shifts
            xs, ys = [], []
            for lab, total in ((True, n_wrong), (False, n_right)):
                for i, o in enumerate(others):
                    pool = np.nonzero(~shifts[o][0].correct == lab)[0]
                    k = total // len(others) + (i < total % len(others))
                    idx = rng.choice(pool, size=k, replace=False)
                    xs.append(x_nat[o][idx])
                    ys.append(np.full(k, lab))
            preds[n]["F_natural_all", d] = wrong_score(fit(np.vstack(xs), np.concatenate(ys)), x_nat[n])

    methods = ["A_msp", "B_temperature", "B_pnorm", "B_repair", "S_sirc", "N_canary", *trained]
    for j, n in enumerate(natural):
        ok = shifts[n][0].correct
        get = lambda k, d: preds[n][k, d] if k in TRAINED else fixed[n][k]  # noqa: E731
        n_draws = lambda k: draws if k in TRAINED else 1  # noqa: E731
        if save_to:  # one row per draw, or a single row for the methods without training
            (Path(save_to) / m).mkdir(parents=True, exist_ok=True)
            np.savez(Path(save_to) / m / f"{n}.npz", correct=ok, paths=shifts[n][0].paths, kind=test_kind,
                     **{k: np.stack([get(k, d) for d in range(n_draws(k))]) for k in methods})
        points[n] = {"auroc": {k: np.resize([failure_auroc(get(k, d), ok) for d in range(n_draws(k))], draws) for k in methods},
                     "aurc": {k: np.mean([aurc(get(k, d), ok) for d in range(n_draws(k))]) for k in methods}}
        groups = {(k, d): _tie_groups(get(k, d)) for k in methods for d in range(n_draws(k))}
        rng, boots[n] = np.random.RandomState(1000 + j), {k: np.empty(n_boot) for k in methods}
        for b in range(n_boot):
            w = np.bincount(rng.randint(0, len(ok), len(ok)), minlength=len(ok)).astype(np.float64)
            for k in methods:
                boots[n][k][b] = _weighted_auroc(*groups[k, b % draws if k in TRAINED else 0], w * ~ok, w * ok)
    if main_shifts:
        points["natural_mean"] = {"auroc": {k: np.mean([points[n]["auroc"][k] for n in natural], axis=0) for k in methods},
                                  "aurc": {k: np.mean([points[n]["aurc"][k] for n in natural]) for k in methods}}
        boots["natural_mean"] = {k: np.mean([boots[n][k] for n in natural], axis=0) for k in methods}

    for n in points:
        a, b = points[n]["auroc"], boots[n]
        common = {"model": m, "heldout": n}
        for k in methods:
            r = {**common, "row": k, "failure_auroc": a[k].mean(), "aurc": points[n]["aurc"][k],
                 "draw_sd": a[k].std(ddof=1) if k in TRAINED and draws > 1 else ""}
            if n_boot:
                r["lo"], r["hi"] = percentile_ci(b[k])
            if k in TRAINED:
                r["train_images"], r["train_wrong"] = np.mean(train_n, axis=0)
            r["note"] = {"B_temperature": f"T={temp:.3f}", "B_pnorm": f"p={p_norm}", "B_repair": repair,
                         "S_sirc": best_sirc, "N_canary": f"k={canary.k} w={canary.w:.2f}"}.get(k, "")
            out.append(r)
        for x, y in GAPS:
            if x not in methods:
                continue
            r = {**common, "row": f"{x.split('_')[0]}-{y.split('_')[0]}", "failure_auroc": (a[x] - a[y]).mean(),
                 "draw_sd": (a[x] - a[y]).std(ddof=1) if draws > 1 else ""}
            if n_boot:
                r["lo"], r["hi"] = percentile_ci(b[x] - b[y])
            out.append(r)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores")
    p.add_argument("--cache", default="cache")
    p.add_argument("--id-dataset", default="imagenet_val", help="cached dataset that holds the clean photos")
    p.add_argument("--corrupted", default="imagenet_c_mix", help="its matched corrupted version")
    p.add_argument("--models", nargs="*", help="default: every scored model")
    p.add_argument("--photos", type=int, default=12500, help="photos per training draw, out of the clean test photos")
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--canary-fit", help="fit CANARY on this cached dataset instead (e.g. imagenet_train100)")
    p.add_argument("--test-kind", default="natural", help="test on the shifts with this kind in the config")
    p.add_argument("--save-to", help="also save every detector's score for every test photo (for 10_gain_split.py)")
    p.add_argument("--skip-natural-row", action="store_true", help="leave out row F: with many --photos the other natural "
                   "shifts don't have enough right or wrong answers for it")
    p.add_argument("--learner", choices=["logreg", "gbm"], default="logreg")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", default="results/main_table.csv")
    args = p.parse_args()
    models = args.models or sorted(d.name for d in Path(args.scores).iterdir() if (d / "id_calib.npz").exists())
    done = Parallel(n_jobs=min(3, len(models)))(
        delayed(run_model)(args.scores, args.cache, args.id_dataset, args.corrupted, m, args.photos, args.draws, args.bootstrap, args.learner, args.canary_fit, args.test_kind, args.save_to, args.skip_natural_row) for m in models)
    rows = [r for part in done for r in part]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    for r in rows:
        ci = f"  [{r['lo']:+.4f}, {r['hi']:+.4f}]" if "lo" in r else ""
        print(f"  {r['model']:16s} {r['heldout']:16s} {r['row']:16s} {r['failure_auroc']:+.4f}{ci}  {r.get('note', '')}")


if __name__ == "__main__":
    main()
