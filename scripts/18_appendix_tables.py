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
    ]
    OUT.write_text("\n\n".join(parts) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
