"""End-to-end check of the CPU pipeline on synthetic caches (no images or GPU needed)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from ftransfer.cache import load_scores, save_cache
from ftransfer.config import expand_datasets
from ftransfer.data import stratified_splits
from ftransfer.transfer import make_learner, percentile_rank, robust_z, wrong_score

ROOT = Path(__file__).resolve().parents[1]


def test_stratified_splits_partition():
    labels = np.repeat(np.arange(10), 50)
    s = stratified_splits(labels, {"fit": 200, "calib": 50, "test": 250}, seed=0)
    assert sum(len(v) for v in s.values()) == 500
    assert len(np.unique(np.concatenate(list(s.values())))) == 500
    for v in s.values():
        assert len(np.unique(labels[v])) == 10  # every class in every part


def test_grid_expansion():
    d = expand_datasets({"c": {"type": "cifar10c_grid", "root": "r", "corruptions": ["fog", "snow"],
                               "severities": [1, 5], "family": "cifar10", "role": "shift", "kind": "synthetic"},
                         "v2": {"type": "imagenet_v2", "root": "r", "family": "imagenet", "role": "shift"}})
    assert set(d) == {"c-fog-s1", "c-fog-s5", "c-snow-s1", "c-snow-s5", "v2"}
    assert d["c-fog-s5"]["group"] == "c-fog" and d["v2"]["group"] == "v2"


def test_normalisers():
    ref = np.arange(100.0)
    assert robust_z(np.array([49.5]), ref)[0] == 0.0
    assert percentile_rank(np.array([1000.0]), ref)[0] == 1.0


def test_learned_scores_are_not_tied_far_from_the_training_data():
    rng = np.random.RandomState(0)
    x = rng.randn(500, 2)
    for kind in ("logreg", "gbm"):
        assert np.ndim(wrong_score(make_learner(kind).fit(x, (x[:, 0] > 0).astype(int)), x)) == 1
    model = make_learner("logreg").fit(x, (x[:, 0] + rng.randn(500) > 0).astype(int))
    far = np.column_stack([np.linspace(100, 200, 50), np.zeros(50)])
    assert (model.predict_proba(far)[:, 1] == 1).all()  # the probability can't tell them apart
    assert (np.diff(wrong_score(model, far)) > 0).all()


def _fake_cache(path, n, n_classes, shift, seed, subset=None, labels=None, names=None):
    """Synthetic model outputs whose features drift and logits flatten with `shift`."""
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, n_classes, n) if labels is None else labels
    logits = rng.randn(n, n_classes) * (1 + shift)
    logits[np.arange(n), labels] += 4.0 / (1 + shift)
    feats = rng.randn(n, 16) + shift
    feats[np.arange(n), labels] += 3.0  # class-informative feature, plus a drift that grows with the shift
    save_cache(path, logits, feats, labels, names or [f"img{i}" for i in range(n)], subset, {})


def test_cpu_pipeline_end_to_end(tmp_path):
    n_classes = 10
    cfg = {
        "imagenet_wnids_from": "idset",
        "models": {"toy": {"type": "timm", "name": "unused"}},
        "families": {"toy": {"models": ["toy"], "id": "idset",
                             "split_sizes": {"fit": 600, "calib": 200, "test": 200},
                             "gda_covariance": "tied", "knn_k": 10}},
        "datasets": {
            "idset": {"type": "x", "family": "toy", "role": "id"},
            "nat_a": {"type": "x", "family": "toy", "role": "shift", "kind": "natural"},
            "nat_b": {"type": "x", "family": "toy", "role": "shift", "kind": "natural"},
            "syn_a": {"type": "x", "family": "toy", "role": "shift", "kind": "synthetic"},
            "syn_b": {"type": "x", "family": "toy", "role": "shift", "kind": "synthetic"},
            "nat_sub": {"type": "x", "family": "toy", "role": "shift", "kind": "natural"},
        },
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    cache = tmp_path / "cache" / "toy"
    _fake_cache(cache / "idset.npz", 1000, n_classes, 0.0, 0)
    for i, (name, shift) in enumerate([("nat_a", 0.5), ("nat_b", 1.0), ("syn_a", 0.7), ("syn_b", 1.5)]):
        _fake_cache(cache / f"{name}.npz", 500, n_classes, shift, i + 1)
    _fake_cache(cache / "nat_sub.npz", 500, n_classes, 0.8, 9, subset=[0, 2, 4, 6, 8])  # like ImageNet-R

    def run(script, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=tmp_path,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout

    run("02_score.py", "--config", str(cfg_path), "--family", "toy")
    s = load_scores(tmp_path / "scores" / "toy" / "nat_a.npz")
    assert {"msp", "mahalanobis", "knn", "gda", "doctor", "residual", "feature_l1"} <= set(s.scores)
    assert {"sirc_msp_l1", "sirc_msp_res", "sirc_ent_l1", "sirc_ent_res", "sirc_msp_knn"} <= set(s.scores)
    run("03_benchmark.py", "--bootstrap", "50")
    run("04_quadrants.py")
    assert (tmp_path / "scores" / "toy" / "ref" / "nat_sub__calib.npz").exists()
    ref = load_scores(tmp_path / "scores" / "toy" / "ref" / "nat_sub__calib.npz")
    assert set(np.unique(ref.labels)) <= {0, 2, 4, 6, 8} and "sirc_msp_maha" in ref.scores
    run("05_transfer.py", "--protocol", "loso")
    run("05_transfer.py", "--protocol", "synth2nat", "--learner", "gbm", "--bootstrap", "50")
    out = (tmp_path / "results" / "transfer_synth2nat_gbm.csv").read_text()
    assert "learned_gbm[both]" in out and "delta[conf-ood]" in out and "sirc_msp_maha" in out
    assert (tmp_path / "results" / "benchmark.csv").exists()
    assert (tmp_path / "results" / "transfer_synth2nat_gbm.csv").exists()

    # same number of clean and synthetic training images
    run("05_transfer.py", "--protocol", "clean_vs_synth", "--train-sizes", "100", "300", "--draws", "2", "--bootstrap", "20")
    with open(tmp_path / "results" / "transfer_clean_vs_synth_logreg.csv") as fh:
        rows = {(r["heldout"], r["method"], r["train_images"]): r for r in csv.DictReader(fh)}
    val = lambda method, n: float(rows["natural_mean", method, n]["failure_auroc"])  # noqa: E731
    for n in ("100", "300"):
        gap = val("learned_logreg[both]<-synthetic", n) - val("learned_logreg[both]<-clean", n)
        assert np.isclose(gap, val("delta[synthetic-clean][both]", n))
    assert {k[0] for k in rows} == {"nat_a", "nat_b", "nat_sub", "natural_mean"}

    # a separate fitting set (like 100 ImageNet training images per class): calib/test unchanged
    _fake_cache(cache / "extra_fit.npz", 1500, n_classes, 0.0, 42)
    run("02_score.py", "--config", str(cfg_path), "--family", "toy", "--fit-dataset", "extra_fit", "--out", "scores_fit")
    s2 = load_scores(tmp_path / "scores_fit" / "toy" / "nat_a.npz")
    assert s2.meta["n_fit"] == 1500 and s2.meta["fit_source"] == "extra_fit" and s.meta["fit_source"] == "id_split_fit"
    assert (s2.correct == s.correct).all() and np.allclose(s2.scores["msp"], s.scores["msp"])

    # the same source, cut to 20 images per class
    run("02_score.py", "--config", str(cfg_path), "--family", "toy", "--fit-dataset", "extra_fit",
        "--fit-per-class", "20", "--out", "scores_fit20")
    s3 = load_scores(tmp_path / "scores_fit20" / "toy" / "nat_a.npz")
    assert s3.meta["n_fit"] == 20 * n_classes and (s3.correct == s.correct).all()


def test_main_table_matches_training_sets(tmp_path):
    entry = lambda role, kind=None: {"type": "x", "family": "toy", "role": role, **({"kind": kind} if kind else {})}  # noqa: E731
    sizes = {"fit": 600, "calib": 200, "test": 400}
    cfg = {"imagenet_wnids_from": "idset", "models": {"toy": {}},
           "families": {"toy": {"models": ["toy"], "id": "idset", "split_sizes": sizes, "knn_k": 5}},
           "datasets": {"idset": entry("id"), "nat_a": entry("shift", "natural"), "nat_b": entry("shift", "natural"),
                        "nat_sub": entry("shift", "natural"), "new": entry("shift", "new_natural"), "cartoon": entry("shift", "drawn"),
                        "mix": entry("matched", "synthetic")}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    cache = tmp_path / "cache" / "toy"
    labels = np.random.RandomState(0).randint(0, 10, 1200)
    _fake_cache(cache / "idset.npz", 1200, 10, 0.3, 0, labels=labels)
    _fake_cache(cache / "nat_a.npz", 500, 10, 0.5, 1)
    _fake_cache(cache / "nat_b.npz", 500, 10, 1.0, 2)
    sub_labels = np.random.RandomState(1).choice([0, 2, 4, 6, 8], 500)
    _fake_cache(cache / "nat_sub.npz", 500, 10, 0.8, 3, subset=[0, 2, 4, 6, 8], labels=sub_labels)
    _fake_cache(cache / "new.npz", 500, 10, 0.8, 5, subset=[0, 2, 4, 6, 8], labels=sub_labels)
    _fake_cache(cache / "cartoon.npz", 500, 10, 0.8, 6)
    test = stratified_splits(labels, sizes, 0)["test"]  # the matched set holds a corrupted version of each
    _fake_cache(cache / "mix.npz", len(test), 10, 0.7, 4, labels=labels[test], names=[f"img{k}" for k in test])
    for args in (["02_score.py", "--config", "cfg.json", "--family", "toy"],
                 ["06_main_table.py", "--id-dataset", "idset", "--corrupted", "mix", "--photos", "200", "--draws", "3", "--bootstrap", "30"],
                 ["02_score.py", "--config", "cfg.json", "--family", "toy", "--shifts", "new", "cartoon"],
                 ["06_main_table.py", "--id-dataset", "idset", "--corrupted", "mix", "--photos", "200", "--draws", "3", "--bootstrap", "30",
                  "--test-kind", "new_natural", "--out", "results/new.csv"],
                 ["06_main_table.py", "--id-dataset", "idset", "--corrupted", "mix", "--photos", "200", "--draws", "3", "--bootstrap", "0",
                  "--skip-natural-row", "--out", "results/no_f.csv"],
                 ["05_transfer.py", "--protocol", "loso", "--groups", "conf=msp,entropy", "--out", "results/loso.csv"]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / args[0]), *args[1:]], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    with open(tmp_path / "results" / "main_table.csv") as fh:
        rows = {(r["heldout"], r["row"]): r for r in csv.DictReader(fh)}
    assert {k[0] for k in rows} == {"nat_a", "nat_b", "nat_sub", "natural_mean"}
    val = lambda row: float(rows["natural_mean", row]["failure_auroc"])  # noqa: E731
    assert np.isclose(val("E-D"), val("E_corrupted_all") - val("D_clean_all"))
    assert np.isclose(val("E+-N"), val("E+_corrupted") - val("N_canary"))  # CANARY and the detectors that use its distance
    assert 0.5 < val("N_canary") <= 1
    assert 0 < float(rows["nat_a", "D_clean_all"]["train_wrong"]) < float(rows["nat_a", "D_clean_all"]["train_images"]) <= 200
    # new test sets get their own table, with the same training and no row F or average
    with open(tmp_path / "results" / "new.csv") as fh:
        new = {(r["heldout"], r["row"]): r for r in csv.DictReader(fh)}
    assert {k[0] for k in new} == {"new"} and not any("F" in k[1] for k in new)
    assert new["new", "D_clean_all"]["train_wrong"] == rows["nat_a", "D_clean_all"]["train_wrong"]
    # leaving out row F changes nothing else
    with open(tmp_path / "results" / "no_f.csv") as fh:
        no_f = {(r["heldout"], r["row"]): r["failure_auroc"] for r in csv.DictReader(fh)}
    assert set(no_f) == {k for k in rows if "F" not in k[1]} and all(rows[k]["failure_auroc"] == v for k, v in no_f.items())
    # nothing may train on the new or the drawn sets (ObjectNet forbids it)
    with open(tmp_path / "results" / "loso.csv") as fh:
        assert {r["heldout"] for r in csv.DictReader(fh)} == {"nat_a", "nat_b", "nat_sub"}
    # the matched set must stay out of the benchmark and the transfer protocols
    assert not (tmp_path / "scores" / "toy" / "mix.npz").exists()
