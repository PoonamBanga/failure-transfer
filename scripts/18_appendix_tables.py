"""Step 18 (CPU): the appendix tables of the paper, written from the result files.

    python scripts/18_appendix_tables.py

Reads results/*.csv only; nothing is trained or recomputed. Writes report/PAPER_APPENDIX.md. Rerun it whenever a table in
results/ changes, and never edit the numbers in that file by hand.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "PAPER_APPENDIX.md"

MODELS = ["resnet50", "resnet101", "vit_b16", "resnet50_a1", "clip_b32", "resnet50_plain", "resnet101_plain"]
RESNETS = ["resnet50", "resnet101", "resnet50_a1", "resnet50_plain", "resnet101_plain"]
REGNET = {"regnety032_v1": "RegNetY-3.2GF, V1 (simple recipe)", "regnety032_v2": "RegNetY-3.2GF, V2 (newer recipe)"}
DRAWN = {"imagenet_v2_cartoon": "Cartoon", "imagenet_v2_lines1": "Lines, σ = 0.7", "imagenet_v2_lines2": "Lines, σ = 1.4",
         "imagenet_v2_lines3": "Lines, σ = 2.8"}
FIVE, SEVEN = "average, five ResNets", "average, seven models"
NAME = {"resnet50": "ResNet-50 (newer recipe)", "resnet101": "ResNet-101 (newer recipe)", "vit_b16": "ViT-B/16",
        "resnet50_a1": "ResNet-50 A1", "clip_b32": "CLIP B/32", "resnet50_plain": "ResNet-50 plain",
        "resnet101_plain": "ResNet-101 plain"}
MAIN = {"imagenet_v2": "ImageNet-V2", "imagenet_r": "ImageNet-R", "imagenet_sketch": "ImageNet-Sketch"}
NEW = {"objectnet": "ObjectNet", "imagenet_v2_threshold": "ImageNet-V2 \"threshold 0.7\"", "imagenet_v2_top": "ImageNet-V2 \"top images\""}
ROWS = [("A_msp", "Plain confidence (MSP)"), ("B_repair", "Simple repair"), ("S_sirc", "SIRC, best variant on clean photos"),
        ("C_clean_conf", "Clean photos, confidence scores only"), ("D_clean_all", "Clean photos, all scores"),
        ("E_corrupted_all", "Corrupted photos, all scores"), ("F_natural_all", "Other natural shifts, all scores"),
        ("N_canary", "CANARY"), ("D+_clean", "Clean photos, all scores + CANARY's distance"),
        ("E+_corrupted", "Corrupted photos, all scores + CANARY's distance")]
MINUS = "\u2212"
SIRC_NAME = {"sirc_msp_l1": "MSP + feature L1 norm", "sirc_msp_res": "MSP + residual", "sirc_ent_l1": "entropy + feature L1 norm",
             "sirc_ent_res": "entropy + residual", "sirc_msp_knn": "MSP + kNN", "sirc_msp_maha": "MSP + Mahalanobis"}


def table(name: str) -> list[dict]:
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def signed(x: float, digits: int = 3) -> str:
    s = f"{x:+.{digits}f}"
    return s.replace("-", MINUS) if not s.startswith("+0." + "0" * digits) and not s.startswith("-0." + "0" * digits) else s.replace("-", "+")


def md(header: list[str], rows: list[list[str]], right_from: int = 1) -> str:
    align = ["---"] * right_from + ["---:"] * (len(header) - right_from)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def model_header(first: str) -> list[str]:
    return [first] + [NAME[m] for m in MODELS]


def per_set_tables(rows: list[dict], sets: dict, first: int) -> list[str]:
    by = {(r["model"], r["heldout"], r["row"]): r for r in rows}
    out = []
    for i, (s, title) in enumerate(sets.items()):
        body = []
        for key, label in ROWS:
            if (MODELS[0], s, key) not in by:
                continue
            vals = [float(by[m, s, key]["failure_auroc"]) for m in MODELS]
            body.append([label] + [f"{v:.3f}" for v in vals])
        where = "averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch (Table 2 with more rows)" if s == "natural_mean" else f"on {title}"
        out.append(f"**Table A{first + i}.** Failure AUROC {where}. Trained detectors: mean over the 20 training draws.\n\n"
                   + md(model_header("Method"), body))
    return out


def settings(rows: list[dict]) -> str:
    by = {(r["model"], r["row"]): r["note"] for r in rows if r["heldout"] == "natural_mean"}
    body = []
    for m in MODELS:
        repair = by[m, "B_repair"]
        setting = by[m, "B_temperature"] if repair == "B_temperature" else by[m, "B_pnorm"] if repair == "B_pnorm" else "MSP"
        kind = {"B_temperature": "temperature", "B_pnorm": "MaxLogit-pNorm"}.get(repair, "none (MSP)")
        k, w = by[m, "N_canary"].split()
        body.append([NAME[m], f"{kind}, {setting}", SIRC_NAME[by[m, "S_sirc"]], k.split("=")[1], w.split("=")[1]])
    return ("**Table A0.** Settings chosen on the 5,000 clean calibration photos. SIRC combines a softmax score with a feature "
            "score; MSP + Mahalanobis is my addition, the other variants come from the SIRC paper and its code.\n\n"
            + md(["Model", "Simple repair", "SIRC variant", "CANARY k", "CANARY w"], body, right_from=3))


def other_measures(gs: list[dict]) -> str:
    labels = {"failure_auroc": ("Failure AUROC", 1, 3), "aurc": ("AURC × 100", 100, 2), "augrc": ("AUGRC × 100", 100, 2),
              "error_at_80": ("Error rate after refusing 20% of the answers, in points", 100, 2)}
    by = {(r["metric"], r["model"], r["heldout"]): r for r in gs if r["part"] == "shift"}
    parts = []
    for metric, (label, scale, digits) in labels.items():
        body = []
        for m in MODELS:
            cells = []
            for s in MAIN:
                r = by[metric, m, s]
                star = "*" if r["p_holm"] and float(r["p_holm"]) < 0.05 else ""
                cells.append(signed(scale * float(r["gain"]), digits) + star)
            body.append([NAME[m]] + cells)
        better = "higher is better" if metric == "failure_auroc" else "lower is better"
        parts.append(f"*{label} ({better}).*\n\n" + md(["Model"] + list(MAIN.values()), body))
    return ("**Table B1.** What corrupted photos add (E minus D) under four measures. * = clear after the Holm correction "
            "over the 21 cases of each measure (10,000 resamples).\n\n" + "\n\n".join(parts))


def margin_sensitivity(gs: list[dict]) -> str:
    rows = [r for r in gs if r["metric"] == "failure_auroc" and r["part"] == "shift" and r["heldout"] in MAIN]
    body = []
    for limit in (0.005, 0.01, 0.015, 0.02):
        n = sum(max(abs(float(r["lo"])), abs(float(r["hi"]))) < limit for r in rows)
        body.append([f"{limit:.3f}" + (" (used)" if limit == 0.01 else ""), f"{n} of {len(rows)}"])
    return ("**Table B2.** How many of the 21 cases of Figure 1 (main sets) count as too small to matter, for other limits. "
            "The limit used, 0.01, was chosen after seeing the main results.\n\n" + md(["Limit", "Cases too small to matter"], body))


def heldout(hc: list[dict]) -> str:
    groups = ["noise", "blur", "weather", "digital"]
    by = {(r["model"], r["never_seen"], r["row"]): r for r in hc}
    body, n_help, n_hurt = [], 0, 0
    for m in MODELS:
        cells = []
        for g in groups:
            r = by[m, g, "E minus D"]
            lo, hi = float(r["lo"]), float(r["hi"])
            n_help, n_hurt = n_help + (lo > 0), n_hurt + (hi < 0)
            cells.append(signed(float(r["failure_auroc"])) + ("*" if lo > 0 or hi < 0 else ""))
        body.append([NAME[m]] + cells)
    photos = ", ".join(f"{g} {int(by[MODELS[0], g, 'E minus D']['photos']):,}" for g in groups)
    return (f"**Table C1.** Corruptions the detector never saw. D and E are trained without one group of corruptions, on photos "
            f"that are not in the test, and tested on the photos with that group ({photos}). E minus D, failure AUROC. "
            f"* = the 95% range excludes zero: {n_help} gains and {n_hurt} losses out of {len(MODELS) * len(groups)}.\n\n"
            + md(["Model", "Noise", "Blur", "Weather", "Digital"], body))


def which(ws: list[dict], sw: list[dict]) -> str:
    by = {(r["model"], r["heldout"], r["row"]): r for r in ws}
    cols = [("E_conf minus D_conf", "confidence only"), ("E_ood minus D_ood", "unfamiliarity only"), ("E_all minus D_all", "all nine")]
    parts = []
    for s, title in MAIN.items():
        body = []
        for m in MODELS:
            cells = []
            for key, _ in cols:
                r = by[m, s, key]
                star = "*" if float(r["lo"]) > 0 or float(r["hi"]) < 0 else ""
                cells.append(signed(float(r["failure_auroc"])) + star)
            body.append([NAME[m]] + cells)
        parts.append(f"*{title}.*\n\n" + md(["Model"] + [c for _, c in cols], body))
    w = {(r["model"], r["trained_on"]): r for r in sw}
    ood = lambda r: sum(float(r[k]) for k in ("mahalanobis", "knn", "gda"))  # noqa: E731
    body = [[NAME[m], f"{ood(w[m, 'clean']):.2f}", f"{ood(w[m, 'corrupted']):.2f}"] for m in MODELS]
    return ("**Table D1.** Which scores carry the effect of corrupted photos. E minus D when both detectors use only the six "
            "confidence scores, only the three unfamiliarity scores, or all nine. * = the 95% range excludes zero.\n\n"
            + "\n\n".join(parts)
            + "\n\n**Table D2.** Sum of the weights of the three unfamiliarity scores in the detector with all nine scores "
            "(standardised scores, averaged over the 20 draws).\n\n" + md(["Model", "Clean photos", "Corrupted photos"], body))


def labels() -> str:
    first, r1, r2 = (table(f) for f in ("hand_labels.csv", "hand_labels_second_person_round1.csv", "hand_labels_second_person_round2.csv"))
    groups = [("model_error", "True model error (only the dataset's label fits)"), ("both_fit", "Both names fit"),
              ("only_model_fits", "Only the model's answer fits"), ("neither_fits", "Neither fits"), ("cannot_tell", "Couldn't tell")]
    get = lambda t, d, g: next(r["images"] for r in t if r["dataset"] == d and r["group"] == g)  # noqa: E731
    body = [[label] + [get(t, d, g) for d in ("all", "imagenet_v2") for t in (first, r1, r2)] for g, label in groups]
    header = ["Answer"] + [f"{d}, {p}" for d in ("All 102", "ImageNet-V2 (34)") for p in ("first person", "second, round 1", "second, round 2")]
    agree = []
    for rnd in (1, 2):
        for r in table(f"label_agreement_round{rnd}.csv"):
            if r["dataset"] == "all":
                agree.append([f"Round {rnd}", r["question"], f"{r['same']} of {r['out_of']}", f"{float(r['kappa']):.2f}"])
    return ("**Table E1.** Hand labels of 102 images that the newer-recipe ResNet-50 got wrong although the Mahalanobis score "
            "called them familiar, 34 from each main natural shift. The page showed the dataset's label and the model's answer "
            "as A and B, without saying which was which.\n\n" + md(header, body)
            + "\n\n**Table E2.** Agreement between the two people.\n\n" + md(["Round", "Question", "Same answer", "Cohen's kappa"], agree, right_from=2))


def fitting_size() -> str:
    def load(path):
        out = {}
        for r in table(path):
            if r["kind"] == "natural" and r["detector"] in ("msp", "mahalanobis", "knn", "gda"):
                out[r["model"], r["dataset"], r["detector"]] = float(r["failure_auroc"])
        return out
    a, b = load("20-training-photos-per-class/benchmark.csv"), load("100-training-photos-per-class/benchmark.csv")
    body = []
    for m in sorted({k[0] for k in b}, key=MODELS.index):
        for det, label in (("msp", "MSP"), ("mahalanobis", "Mahalanobis"), ("knn", "kNN"), ("gda", "Feature density (DDU-style)")):
            x = sum(a[m, s, det] for s in MAIN) / 3
            y = sum(b[m, s, det] for s in MAIN) / 3
            worst = max(abs(b[m, s, det] - a[m, s, det]) for s in MAIN)
            body.append([NAME[m], label, f"{x:.3f}", f"{y:.3f}", signed(y - x), f"{worst:.3f}"])
    can = {(r["model"], r["row"]): float(r["failure_auroc"]) for r in table("100-training-photos-per-class/canary.csv") if r["heldout"] == "natural_mean"}
    main = {(r["model"], r["row"]): float(r["failure_auroc"]) for r in table("main_table.csv") if r["heldout"] == "natural_mean"}
    body2 = [[NAME[m], signed(main[m, "N-A"]), signed(can[m, "N-A"]), signed(can[m, "N-A"] - main[m, "N-A"], 4)]
             for m in MODELS if (m, "N-A") in can]
    return ("**Table F1.** Unfamiliarity scores set up on 20 or on 100 ImageNet *training* photos per class (three models). "
            "Failure AUROC averaged over the three main natural shifts, and the largest change on a single shift.\n\n"
            + md(["Model", "Score", "20 per class", "100 per class", "Change", "Largest change on one shift"], body, right_from=2)
            + "\n\n**Table F2.** CANARY's average gain over MSP on the three main natural shifts, set up on 20 validation photos "
            "per class (Table 2) or on 100 training photos per class.\n\n"
            + md(["Model", "20 validation photos per class", "100 training photos per class", "Change"], body2))


def drops() -> str:
    rows = table("accuracy_drop.csv")
    sets = {**MAIN, **NEW}
    by = {(r["model"], r["test_set"]): float(r["drop_points"]) for r in rows}
    names = MODELS + ["average of the seven"]
    body = [[NAME.get(m, "Average of the seven")] + [f"{by[m, s]:.1f}".replace("-", MINUS) for s in sets] for m in names]
    return ("**Table G1.** How many points lower the accuracy is than on clean photos of the same classes (negative: higher). "
            "For ImageNet-R and ObjectNet, the clean photos are those of the same classes, and the model chooses among those "
            "classes, as on the test set.\n\n" + md(["Model"] + list(sets.values()), body))


def canary_check() -> str:
    body = []
    for r in table("canary_vs_published.csv"):
        if r["in_pass_rule"] == "True":
            body.append([NAME[r["model"]], {"imagenet_r": "ImageNet-R", "objectnet": "ObjectNet"}[r["test_set"]],
                         signed(float(r["gain_published"]), 4),
                         f"{signed(float(r['gain_ours']), 4)} ({signed(float(r['gain_low']), 4)} to {signed(float(r['gain_high']), 4)})",
                         r["w"], r["passes"]])
    return ("**Table H1.** My version of CANARY against the published gains over MSP (failure AUROC), with settings as close to "
            "the paper as my data allow: all 1,000 classes, 100 training photos per class, k = 50, w chosen as in the paper. "
            "The pass rule (same sign, within 0.005) was written down before the run.\n\n"
            + md(["Model", "Test set", "Published", "Mine (95% range)", "w", "Passes"], body, right_from=2))


def cell(r: dict, digits: int = 3) -> str:
    """A gain, with a star when it is clear after the Holm correction."""
    return signed(float(r["gain"]), digits) + ("*" if r.get("p_holm") and float(r["p_holm"]) < 0.05 else "")


def ranged(r: dict, digits: int = 3) -> str:
    return f"{cell(r, digits)} ({signed(float(r['lo']), digits)} to {signed(float(r['hi']), digits)})"


def shift_part(name: str) -> dict:
    return {(r["model"], r["heldout"]): r for r in table(name) if r["metric"] == "failure_auroc" and r["part"] == "shift"}


def rules() -> str:
    body = [[r["check"], r["rule"], r["written_before"], r["found"], r["result"], r["every_valid_label"]] for r in table("new_checks.csv")]
    body = [[c.replace(" -0.", f" {MINUS}0.").replace("[-", f"[{MINUS}") for c in row] for row in body]
    return ("**Table I1.** The rules of five more checks, written into the project's journal and published before any of them was "
            "run, and what came out. Checks A and D had no prediction, only a table of what each outcome would mean. "
            "Square brackets: 95% ranges. The last column shows the same comparison with every valid label of ImageNet-V2, where it applies. I added it "
            "after seeing check B, and it changes no result.\n\n"
            + md(["Check", "Rule", "Written before", "Found", "Result", "With every valid label"], body, right_from=6))


def by_type() -> str:
    rows = {(r["model"], r["group"]): r for r in table("imagenet_r_by_type.csv")}
    types = [g for g in dict.fromkeys(g for _, g in rows) if g not in ("objects", "drawn")]
    label = {"objects": "Photos of objects", "drawn": "Drawn or painted"}
    body = [[NAME[m]] + [x for g in label for x in (cell(rows[m, g]), f"{float(rows[m, g]['drop_points']):.1f}")] for m in MODELS]
    body += [[n[0].upper() + n[1:]] + [x for g in label for x in (ranged(rows[n, g]), f"{float(rows[n, g]['drop_points']):.1f}")] for n in (FIVE, SEVEN)]
    order = sorted(types, key=lambda g: -float(rows[FIVE, g]["gain"]))
    single = [[g, f"{int(rows[FIVE, g]['photos']):,}", ranged(rows[FIVE, g]), f"{float(rows[FIVE, g]['drop_points']):.1f}"] for g in order]
    photos = {g: f"{int(rows[FIVE, g]['photos']):,}" for g in label}
    return (f"**Table I2.** ImageNet-R by type of picture: E minus D, failure AUROC, and how many points lower the accuracy is than on "
            f"clean photos of the same 200 classes. Photos of objects: toys, sculptures and origami ({photos['objects']}). Drawn or painted: "
            f"art, cartoons, deviantart, graffiti, graphics, paintings, sketches, stickers and tattoos ({photos['drawn']}). * = clear after "
            "the Holm correction over these 14 cases. The type is a search tag from the dataset's collection.\n\n"
            + md(["Model"] + [x for g in label.values() for x in (g, "Accuracy drop")], body)
            + "\n\n**Table I3.** The same for each type, averaged over the five ResNets (95% range). Outside the rule. The types "
            "misc, videogame and embroidery were left out of both groups as unclear.\n\n"
            + md(["Type", "Photos", "E minus D", "Accuracy drop"], single))


def valid_labels() -> str:
    rows = {(r["model"], r["labels"]): r for r in table("v2_multilabel.csv")}
    body = []
    for m in MODELS + [FIVE, SEVEN]:
        a, b = rows[m, "original"], rows[m, "all valid"]
        body.append([NAME.get(m, m[0].upper() + m[1:]), f"{100 * float(a['accuracy']):.1f}", f"{100 * float(b['accuracy']):.1f}", ranged(a), ranged(b)])
    return (f"**Table I4.** ImageNet-V2 scored with the original label and with every valid label (Anzaku et al., 2024), on the same "
            f"{int(rows[MODELS[0], 'original']['photos']):,} photos. E minus D, failure AUROC (95% range). The detectors and their scores are the same; "
            "only right and wrong change. * = clear after the Holm correction over the seven models, for each kind of label.\n\n"
            + md(["Model", "Accuracy (%), original", "Accuracy (%), all valid", "E minus D, original", "E minus D, all valid"], body))


def trees() -> str:
    old = {**shift_part("gain_split.csv"), **shift_part("gain_split_new_shifts.csv")}
    new = {**shift_part("gain_split_gbm.csv"), **shift_part("gain_split_gbm_new_shifts.csv")}
    sets = {**MAIN, **NEW}
    body = [[NAME[m]] + [f"{cell(new[m, s])} ({cell(old[m, s])})" for s in sets] for m in MODELS]
    return ("**Table I5.** E minus D, failure AUROC, when the detector is a set of boosted trees instead of a logistic regression "
            "(in brackets). * = clear after the Holm correction over 21 cases, separately for the three main and the three new sets.\n\n"
            + md(["Model"] + list(sets.values()), body))


def sizes() -> str:
    body = []
    for n in (1000, 2500, 5000, 12500, 25000):
        g = shift_part(f"gain_split_photos_{n}.csv")
        body.append([f"{n:,}" + (" (main table)" if n == 12500 else "")] + [ranged(g["average", s]) for s in MAIN])
    return ("**Table I6.** E minus D, failure AUROC, for other numbers of drawn training photos: average over the five ResNets "
            "(95% range).\n\n" + md(["Photos drawn"] + list(MAIN.values()), body))


def drawn() -> str:
    g = {**shift_part("gain_split_drawn.csv"), **shift_part("gain_split_regnet_drawn.csv")}
    drop = {(r["model"], r["test_set"]): float(r["drop_points"]) for r in table("drawn_accuracy_drop.csv") + table("regnet_accuracy_drop.csv")}
    names = {**NAME, **REGNET}
    body = [[names[m]] + [f"{cell(g[m, s])} ({drop[m, s]:.1f})" for s in DRAWN] for m in MODELS]
    body.append(["Average, five ResNets"] + [f"{ranged(g['average', s])} ({sum(drop[m, s] for m in RESNETS) / 5:.1f})" for s in DRAWN])
    body += [[names[m]] + [f"{cell(g[m, s])} ({drop[m, s]:.1f})" for s in DRAWN] for m in REGNET]
    return ("![Figure I1](figures/fig_drawn_examples.png)\n\n**Figure I1.** Eight photos from ImageNet-V2, picked at random, and their four drawn versions. "
            "The first random pick without people is shown.\n\n**Table I7.** Drawn versions of the ImageNet-V2 photos: E minus D, failure AUROC, and in the last brackets how many points lower the "
            "accuracy is than on clean photos. * = clear after the Holm correction over 28 cases (over 8 for the two RegNets, which are outside the rule).\n\n"
            + md(["Model"] + list(DRAWN.values()), body))


def regnets() -> str:
    acc = {(r["model"], r["photos_from"]): float(r["accuracy"]) for r in table("regnet_accuracy.csv")}
    damage = {r["model"]: r for r in table("regnet_confidence_damage.csv")}
    rows = {(r["model"], r["heldout"], r["row"]): r for r in table("regnet_main_table.csv") + table("regnet_new_shifts.csv")}
    g = {**shift_part("gain_split_regnet.csv"), **shift_part("gain_split_regnet_new_shifts.csv")}
    valid = {(r["model"], r["heldout"]): r for r in table("v2_multilabel_regnet.csv") if r["labels"] == "all valid"}
    auroc = lambda m, k: f"{float(rows[m, 'natural_mean', k]['failure_auroc']):.3f}"  # noqa: E731
    gap = lambda m, k: (lambda r: f"{signed(float(r['failure_auroc']))} ({signed(float(r['lo']))} to {signed(float(r['hi']))})")(rows[m, "natural_mean", k])  # noqa: E731
    lines = [("Accuracy on clean photos (%)", lambda m: f"{100 * acc[m, 'id_test']:.1f}"),
             ("Damage (95% range)", lambda m: f"{signed(float(damage[m]['damage']))} ({signed(float(damage[m]['low']))} to {signed(float(damage[m]['high']))})"),
             ("Average failure AUROC, MSP", lambda m: auroc(m, "A_msp")), ("Average failure AUROC, corrupted photos", lambda m: auroc(m, "E_corrupted_all")),
             ("Average failure AUROC, CANARY", lambda m: auroc(m, "N_canary")),
             ("Total gain, E minus A", lambda m: gap(m, "E-A")), ("Already there with clean photos, D minus A", lambda m: gap(m, "D-A")),
             *[(f"E minus D, {t}", lambda m, s=s: ranged(g[m, s])) for s, t in {**MAIN, **NEW}.items()],
             ("E minus D, ImageNet-V2, every valid label", lambda m: ranged(valid[m, "imagenet_v2"]))]
    return ("**Table I8.** One network outside the ResNets with two training recipes (torchvision's `regnet_y_3_2gf`). \"Average\" is over ImageNet-V2, "
            "ImageNet-R and ImageNet-Sketch. * = clear after the Holm correction over 6 cases, separately for the main and the new sets (over 5 in the last row).\n\n"
            + md(["", *REGNET.values()], [[label, *(f(m) for m in REGNET)] for label, f in lines]))


def every_valid_label() -> str:
    h = {(r["model"], r["labels"], r["test_set"], r["row"]): r for r in table("v2_multilabel_headline.csv")}
    show = lambda r: f"{signed(float(r['failure_auroc']), 4)} ({signed(float(r['lo']), 4)} to {signed(float(r['hi']), 4)})"  # noqa: E731
    kinds = {"original": "original", "all valid": "all valid"}
    body = []
    for m in MODELS:
        share = [h[m, k, "natural_mean", "D-A"]["share_clean"] for k in kinds]
        body.append([NAME[m]] + [show(h[m, k, "natural_mean", gap]) for gap in ("E-A", "N-E") for k in kinds]
                    + [f"{100 * float(x):.0f}%" if x and float(x) > 0 else "" for x in share])
    new = {(r["model"], r["heldout"], r["labels"]): r for r in table("v2_multilabel_new_versions.csv")}
    versions = {"imagenet_v2_threshold": "threshold 0.7", "imagenet_v2_top": "top images"}
    body2 = [[NAME.get(m, m[0].upper() + m[1:])] + [ranged(new[m, s, k]) for s in versions for k in kinds] for m in MODELS + [FIVE, SEVEN]]
    photos = ", ".join(f"{int(new[MODELS[0], s, 'original']['photos']):,} of \"{t}\"" for s, t in versions.items())
    dr = {(r["model"], r["heldout"], r["labels"]): r for f in ("v2_multilabel_drawn.csv", "v2_multilabel_regnet.csv") for r in table(f)}
    names = {**NAME, **REGNET}
    body3 = [[names.get(m, m[0].upper() + m[1:])] + [f"{cell(dr[m, s, 'original'])} / {cell(dr[m, s, 'all valid'])}" for s in DRAWN]
             for m in MODELS + [FIVE] + list(REGNET)]
    return ("Tables I9 to I11 are outside the rules: I decided on them after seeing check B. \"All valid\" counts every valid label of an ImageNet-V2 photo as right.\n\n"
            "**Table I9.** The headline numbers with both kinds of label, averaged over ImageNet-V2, ImageNet-R and ImageNet-Sketch (95% ranges). Only the "
            "ImageNet-V2 part changes. The original labels are used on the same 9,871 photos, so these numbers can differ slightly from Table 2. The last columns "
            "give the part of the gain that is there without corrupted photos, (D minus A) / (E minus A), where the gain is above 0.01 and D is above A.\n\n"
            + md(["Model", "E minus MSP, original", "E minus MSP, all valid", "CANARY minus E, original", "CANARY minus E, all valid",
                  "Clean photos' share, original", "Clean photos' share, all valid"], body)
            + f"\n\n**Table I10.** E minus D on the photos that the two new ImageNet-V2 versions share with the main one and that have a valid label ({photos}). "
            "They are not a random sample of either version. * = clear after the Holm correction over the 14 cases of each kind of label.\n\n"
            + md(["Model"] + [f"\"{t}\", {k}" for t in versions.values() for k in kinds], body2)
            + "\n\n**Table I11.** E minus D on the drawn versions of the ImageNet-V2 photos: original labels / every valid label, on the same 9,871 photos. "
            "* = clear after the Holm correction (over 28 cases for the seven models, and over 10 for the RegNets, ImageNet-V2 included).\n\n"
            + md(["Model"] + list(DRAWN.values()), body3))


def main() -> None:
    mt, ns = table("main_table.csv"), table("new_shifts.csv")
    gs = table("gain_split.csv")
    parts = [
        "# Appendix\n\n> Written by `scripts/18_appendix_tables.py` from `results/`. Don't edit the numbers by hand; rerun the script.",
        "## A. Every method on every test set", settings(mt), *per_set_tables(mt, {"natural_mean": "", **MAIN}, 1), *per_set_tables(ns, NEW, 5),
        "## B. Other measures, and the limit for \"too small to matter\"", other_measures(gs), margin_sensitivity(gs),
        "## C. Corruptions the detector never saw", heldout(table("heldout_corruptions.csv")),
        "## D. Which scores matter", which(table("which_scores.csv"), table("score_weights.csv")),
        "## E. Hand labels", labels(),
        "## F. How many photos per class the scores are set up on", fitting_size(),
        "## G. How strong each shift is", drops(),
        "## H. My version of CANARY against the published numbers", canary_check(),
        "## I. Five more checks, with the rules written first", rules(), by_type(), valid_labels(), trees(), sizes(), drawn(), regnets(), every_valid_label(),
    ]
    OUT.write_text("\n\n".join(parts) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
