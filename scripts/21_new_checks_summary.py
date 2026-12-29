"""Step 21 (CPU): the five checks of JOURNAL.md, section 27, against the rules written there.

    python scripts/21_new_checks_summary.py

Reads the result files of checks A to E (scripts/run_extra_checks.sh writes them), applies ftransfer/rules.py and writes
results/new_checks.csv: one row per rule, with what was written down before, what came out, and pass or fail. Checks A and D
had no prediction, only a table that says what each outcome means, so their result is "outcome". Checks without result
files yet are left out. The column "every_valid_label" shows the same comparison when every valid label of ImageNet-V2 counts, for the
checks that use its photos (D and E4). I added it after seeing check B: it never changes a result.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftransfer import rules as R  # noqa: E402

RES = ROOT / "results"
SIZES = [1000, 2500, 5000, 12500, 25000]
DRAWN = ["imagenet_v2_cartoon", "imagenet_v2_lines1", "imagenet_v2_lines2", "imagenet_v2_lines3"]
NEW_V2 = ["imagenet_v2_threshold", "imagenet_v2_top"]
REGNET = {"V1": "regnety032_v1", "V2": "regnety032_v2"}


def read(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def gain(r):
    return {k: float(r[k]) if r.get(k) not in ("", None) else None for k in ("gain", "lo", "hi", "p_holm")}


def split(name, metric="failure_auroc"):
    """(model, test set) -> E minus D, from a file of 10_gain_split.py"""
    return {(r["model"], r["heldout"]): gain(r) for r in read(name) if r["metric"] == metric and r["part"] == "shift"}


def show(g):
    return f"{g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]"


def valid(name):
    """(model, test set) -> E minus D with every valid label, from a file of 20_v2_multilabel.py"""
    return {(r["model"], r["heldout"]): gain(r) for r in read(name) if r["labels"] == "all valid"}


def tally(gains):
    return f"{R.count(gains, R.clear_gain)} clear gains and {R.count(gains, R.clear_loss)} clear losses of {len(gains)}"


def verdict(ok):
    return "pass" if ok else "fail"


def check_a():
    rows = {(r["model"], r["group"]): r for r in read("imagenet_r_by_type.csv")}
    state, drop, text = {}, {}, []
    for g, label in (("drawn", "drawn or painted"), ("objects", "photos of objects")):
        gains = [gain(rows[m, g]) for m in R.RESNETS]
        avg = rows["average, five ResNets", g]
        state[g], drop[g] = R.group_state(gains), float(avg["drop_points"])
        text.append(f"{label}: {state[g]} ({tally(gains)} ResNets; {sum(x['hi'] < 0.01 for x in gains)} with the upper end below +0.01; "
                    f"average {show(gain(avg))}, drop {drop[g]:.1f} points)")
    yield ("A", "ImageNet-R by type of picture", "no prediction, a table of outcomes",
           R.check_a(state["drawn"], state["objects"], drop["drawn"], drop["objects"]) + ". " + "; ".join(text), "outcome")


def check_b():
    rows = {(r["model"], r["labels"]): r for r in read("v2_multilabel.csv")}
    losers = [gain(rows[m, "all valid"]) for m in R.V2_LOSERS]
    avg = gain(rows["average, seven models", "all valid"])
    out = R.check_b(losers, avg["gain"])
    yield ("B", "ImageNet-V2 with every valid label", "the harm holds: at least 2 of the 3 clear losses remain",
           f"{out}. {R.count(losers, R.clear_loss)} of 3 remain; average of the seven models {show(avg)}, "
           f"with the original labels {show(gain(rows['average, seven models', 'original']))}", verdict(out == "the harm holds"))


def check_c1():
    main, new = split("gain_split_gbm.csv"), split("gain_split_gbm_new_shifts.csv")
    models = sorted({m for m, _ in new if m != "average"})
    sketch, v2 = [main[m, "imagenet_sketch"] for m in R.RESNETS], [main[m, "imagenet_v2"] for m in R.V2_LOSERS]
    new_v2 = {s: [new[m, s] for m in models] for s in NEW_V2}
    out = R.check_c1(sketch, v2, new_v2)
    found = {"help on Sketch": f"{tally(sketch)} ResNets", "harm on ImageNet-V2": f"{tally(v2)} models",
             "harm on the new V2 sets": "; ".join(f"{s}: {tally(g)} models" for s, g in new_v2.items())}
    asked = {"help on Sketch": "at least 4 clear gains of 5 ResNets", "harm on ImageNet-V2": "at least 2 clear losses of 3 models",
             "harm on the new V2 sets": "on each set at least 3 clear losses and at most 1 clear gain"}
    for i, part in enumerate(out, 1):
        yield f"C1, part {i}", f"Boosted trees: {part}", asked[part], found[part], verdict(out[part])
    yield "C1", "Boosted trees: the pattern holds", "all three parts hold", f"{sum(out.values())} of 3 parts hold", verdict(all(out.values()))


def check_c2():
    by = {n: split(f"gain_split_photos_{n}.csv") for n in SIZES}
    sketch, v2 = ({n: by[n]["average", s] for n in SIZES} for s in ("imagenet_sketch", "imagenet_v2"))
    out = R.check_c2({n: g["gain"] for n, g in sketch.items()}, {n: g["gain"] for n, g in v2.items()})
    row = lambda name, d: name + ": " + "; ".join(f"{n:,} photos {show(g)}" for n, g in d.items())  # noqa: E731
    yield ("C2", "The sign holds with more or fewer training photos", "from 2,500 photos up: above 0 on Sketch, at or below 0 on ImageNet-V2",
           row("Sketch", sketch) + ". " + row("ImageNet-V2", v2), verdict(out["the sign holds"]))
    yield ("C2", "The help needs scarce data", "true if the Sketch average at 25,000 photos is less than half that at 2,500",
           f"{out['the help needs scarce data']}: {sketch[25000]['gain']:+.4f} against {sketch[2500]['gain']:+.4f}", "outcome")


def check_d():
    g = split("gain_split_drawn.csv")
    drop = {(r["model"], r["test_set"]): 100 * (float(r["clean_accuracy"]) - float(r["accuracy"])) for r in read("drawn_accuracy_drop.csv")}
    gains = {s: [g[m, s] for m in R.RESNETS] for s in DRAWN}
    state = {s: R.drawn_state(x) for s, x in gains.items()}
    avg = [g["average", s]["gain"] for s in DRAWN]
    drops = [R.mean(drop[m, s] for m in R.RESNETS) for s in DRAWN]
    out, rho = R.check_d(state[DRAWN[0]], [state[s] for s in DRAWN[1:]], avg, drops)
    yield ("D", "Drawn versions of the ImageNet-V2 photos", "no prediction, a table of outcomes",
           f"{out}. " + "; ".join(f"{s.replace('imagenet_v2_', '')}: {state[s]} ({tally(gains[s])} ResNets, average {show(g['average', s])}, "
                                  f"drop {d:.1f} points)" for s, d in zip(DRAWN, drops)) + f"; Spearman {rho:.2f}", "outcome",
           drawn_valid(drops))


def drawn_valid(drops):
    v = valid("v2_multilabel_drawn.csv")
    gains = {s: [v[m, s] for m in R.RESNETS] for s in DRAWN}
    state = [R.drawn_state(gains[s]) for s in DRAWN]
    out, _ = R.check_d(state[0], state[1:], [v["average, five ResNets", s]["gain"] for s in DRAWN], drops)
    return f"{out}. " + "; ".join(f"{s.replace('imagenet_v2_', '')}: {x} ({tally(gains[s])} ResNets, average {show(v['average, five ResNets', s])})"
                                  for s, x in zip(DRAWN, state))


def check_e():
    damage = {r["model"]: float(r["damage"]) for r in read("regnet_confidence_damage.csv")}
    total = {r["model"]: float(r["failure_auroc"]) for r in read("regnet_main_table.csv") if r["row"] == "E-A" and r["heldout"] == "natural_mean"}
    g = split("gain_split_regnet.csv")
    pick = lambda d: {k: d[m] for k, m in REGNET.items()}  # noqa: E731
    damage, total = pick(damage), pick(total)
    sketch, v2 = ({k: g[m, s] for k, m in REGNET.items()} for s in ("imagenet_sketch", "imagenet_v2"))
    out = R.check_e(damage, total, sketch, v2)
    vl = {k: valid("v2_multilabel_regnet.csv")[m, "imagenet_v2"] for k, m in REGNET.items()}
    holm = lambda x: f"{show(x)}, p_holm {x['p_holm']:.4f}"  # noqa: E731
    yield "E1", "Damage, V2 weights (newer recipe)", "at least +0.015", f"{damage['V2']:+.4f}", verdict(out["E1 V2"])
    yield "E1", "Damage, V1 weights (simple recipe)", "below +0.010", f"{damage['V1']:+.4f}", verdict(out["E1 V1"])
    yield "E2", "Total gain, V2 weights", "at least +0.010", f"{total['V2']:+.4f}", verdict(out["E2 V2"])
    yield "E2", "Total gain, V1 weights", "below +0.005", f"{total['V1']:+.4f}", verdict(out["E2 V1"])
    yield "E3", "Corrupted photos help on Sketch", "clear gain for both weights", f"V1 {holm(sketch['V1'])}; V2 {holm(sketch['V2'])}", verdict(out["E3"])
    yield "E4", "Corrupted photos hurt on ImageNet-V2", "clear loss for V1", f"V1 {holm(v2['V1'])}; V2 {holm(v2['V2'])}", verdict(out["E4"]), \
        "; ".join(f"{k} {holm(v)}" for k, v in vl.items())
    recipe, pattern = out["E1 V1"] and out["E1 V2"], out["E3"] and out["E4"]
    yield "E", "The recipe causes the damage, outside ResNets too", "E1 holds for both weights", str(recipe), verdict(recipe)
    yield "E", "The corrupted-photo pattern replicates", "E3 and E4 hold", str(pattern), verdict(pattern)


def main() -> None:
    rows = []
    for check in (check_a, check_b, check_c1, check_c2, check_d, check_e):
        try:
            rows += check()
        except FileNotFoundError as e:
            print(f"{check.__name__}: not run yet ({Path(e.filename).name} is missing)")
    with open(RES / "new_checks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check", "rule", "written_before", "found", "result", "every_valid_label"])
        w.writerows([*r, ""][:6] for r in rows)
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()
