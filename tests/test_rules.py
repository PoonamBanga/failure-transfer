"""The rules of JOURNAL.md, section 27, on made-up results."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ftransfer import rules as R
from ftransfer.metrics import failure_auroc, paired_gain

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def g(gain, p=0.001, half=0.002):
    return {"gain": gain, "lo": gain - half, "hi": gain + half, "p_holm": p}


UP, DOWN, FLAT = g(0.03), g(-0.03), g(0.0, p=1.0)
WIDE = g(0.02, p=0.4, half=0.05)


def test_clear_needs_the_corrected_p_value():
    assert R.clear_gain(UP) and R.clear_loss(DOWN) and not R.clear_gain(DOWN) and not R.clear_loss(UP)
    assert not R.clear_gain(g(0.03, p=0.05)) and not R.clear_loss(FLAT)


def test_check_a():
    assert R.group_state([UP] * 3 + [WIDE] * 2) == "help"
    assert R.group_state([FLAT] * 2 + [DOWN] + [UP] * 2) == "no help"
    assert R.group_state([UP] * 2 + [WIDE] * 3) == "unclear"
    assert R.group_state([g(0.005)] * 5) == "unclear"  # clear, but too small to matter: both rules are met
    assert R.check_a("help", "no help", 50, 41) == "the help follows not being a photo"
    assert R.check_a("help", "no help", 50, 40) == "the help follows not being a photo"
    assert R.check_a("help", "no help", 50, 39) == "style and strength can't be separated"
    assert R.check_a("help", "no help", 50, 61) == "unclear"
    assert R.check_a("help", "help", 50, 50) == "the help is not about drawings"
    assert R.check_a("no help", "help", 50, 50) == R.check_a("no help", "unclear", 50, 50) == "rethink what drives the help on ImageNet-R"
    assert R.check_a("unclear", "help", 50, 50) == R.check_a("help", "unclear", 50, 50) == "unclear"


def test_check_b():
    assert R.check_b([DOWN, DOWN, FLAT], 0) == "the harm holds"
    assert R.check_b([DOWN, FLAT, FLAT], -0.001) == "mostly a label effect"
    assert R.check_b([DOWN, FLAT, FLAT], -0.002) == "partly"


def test_check_c():
    out = R.check_c1([UP] * 4 + [DOWN], [DOWN, DOWN, FLAT], {"a": [DOWN] * 3 + [UP] + [FLAT] * 3, "b": [DOWN] * 3 + [UP] * 2 + [FLAT] * 2})
    assert list(out.values()) == [True, True, False]
    sketch, v2 = {1000: -1, 2500: 0.02, 5000: 0.02, 12500: 0.02, 25000: 0.01}, {1000: 1, 2500: -0.01, 5000: 0, 12500: -0.01, 25000: -0.01}
    assert R.check_c2(sketch, v2) == {"the sign holds": True, "the help needs scarce data": False}  # 1,000 photos don't count
    assert R.check_c2({**sketch, 25000: 0.009}, {**v2, 5000: 0.001}) == {"the sign holds": False, "the help needs scarce data": True}


def test_check_d():
    assert [R.drawn_state([UP] * n + [FLAT] * (5 - n)) for n in range(6)] == ["no help"] * 2 + ["unclear"] + ["help"] * 3
    rising = ([0.0, 0.01, 0.02, 0.03], [10, 20, 30, 40])
    assert R.check_d("help", ["help"] * 3, *rising)[0] == "style"
    assert R.check_d("no help", ["no help"] * 3, *rising)[0] == "neither"
    assert R.check_d("no help", ["no help", "unclear", "help"], *rising) == ("strength", pytest.approx(1))
    assert R.check_d("no help", ["no help", "unclear", "help"], [0.0, 0.02, 0.01, 0.03], [10, 20, 30, 40]) == ("strength", pytest.approx(0.8))
    assert R.check_d("no help", ["no help", "unclear", "help"], [0.03, 0.02, 0.01, 0.0], [10, 20, 30, 40])[0] == "mixed"
    assert R.check_d("unclear", ["help"] * 3, *rising)[0] == "mixed"


def test_check_e():
    out = R.check_e({"V1": 0.0099, "V2": 0.015}, {"V1": 0.005, "V2": 0.01}, {"V1": UP, "V2": UP}, {"V1": DOWN, "V2": UP})
    assert out == {"E1 V2": True, "E1 V1": True, "E2 V2": True, "E2 V1": False, "E3": True, "E4": True}


def test_paired_gain_matches_the_gain_split_script(tmp_path):
    rng = np.random.RandomState(0)
    ok = rng.rand(300) < 0.6
    d, e = (rng.randn(3, 300) + s * ~ok for s in (0.5, 1.0))
    (tmp_path / "m").mkdir()
    np.savez(tmp_path / "m" / "x.npz", correct=ok, kind="natural", A_msp=d[:1], B_repair=d[:1], D_clean_all=d, E_corrupted_all=e)
    gain, boot = paired_gain(e, d, ok, n_boot=20, seed=3)
    _, _, _, point, b = script("10_gain_split").run(tmp_path / "m" / "x.npz", 20, 3)
    assert np.isclose(gain, point["E_corrupted_all"][0] - point["D_clean_all"][0])
    assert np.allclose(boot, b["E_corrupted_all"][:, 0] - b["D_clean_all"][:, 0])
    assert np.isclose(gain, np.mean([failure_auroc(x, ok) for x in e]) - np.mean([failure_auroc(x, ok) for x in d]))


def test_picture_types_cover_each_other_once():
    m = script("19_imagenet_r_by_type")
    assert m.picture_type("n01443537/art_0.jpg") == "art"
    listed = m.OBJECTS + m.DRAWN + m.UNCLEAR
    assert len(listed) == len(set(listed)) == 15


def test_any_valid_label_counts():
    valid = {"a": {1, 2}, "b": {3}, "c": set()}
    ok, keep = script("20_v2_multilabel").rescore(np.array([2, 1, 0]), ["a", "b", "c"], valid)
    assert ok.tolist() == [True, False, False] and keep.tolist() == [True, True, False]
    # a photo that is not in the label file (most of the two new ImageNet-V2 sets) is left out as well
    ok, keep = script("20_v2_multilabel").rescore(np.array([2, 5]), ["a", "not listed"], valid)
    assert ok.tolist() == [True, False] and keep.tolist() == [True, False]


def test_summary_reads_the_result_files(tmp_path, monkeypatch):
    """Check B from file to verdict; the checks without files are skipped."""
    m = script("21_new_checks_summary")
    monkeypatch.setattr(m, "RES", tmp_path)
    rows = [{"model": x, "labels": lab, "gain": v, "lo": v - 0.001, "hi": v + 0.001, "p_holm": 0.001}
            for lab in ("original", "all valid") for x, v in [*((x, -0.01) for x in R.V2_LOSERS), ("average, seven models", -0.004)]]
    with open(tmp_path / "v2_multilabel.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m.main()
    with open(tmp_path / "new_checks.csv", newline="") as f:
        out = list(csv.DictReader(f))
    assert len(out) == 1 and out[0]["result"] == "pass" and out[0]["found"].startswith("the harm holds. 3 of 3")
