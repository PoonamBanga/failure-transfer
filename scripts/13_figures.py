"""Step 13 (CPU): the paper's figures, drawn from the result tables only.

    python scripts/13_figures.py

fig1_corrupted_vs_clean   What seeing corrupted photos adds over clean photos (E minus D), on all six test sets
fig2_damage_vs_gain       How damaged a model's confidence is, against what the detector gains over MSP
fig3_canary               This study's detector and CANARY, both as the gain over MSP
fig4_gain_split           The gain in three parts: simple repair, learning from clean photos, seeing corrupted photos

Everything is failure AUROC with 95% ranges. Writes a PDF (for the paper) and a PNG (for reading) to report/figures/.
No number is typed in here: if a table changes, rerun this script.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

logging.getLogger("fontTools").setLevel(logging.ERROR)  # it reports every font table it leaves out

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

# most damaged confidence first (results/confidence_damage.csv)
MODELS = {"resnet50": "ResNet-50 (newer recipe)", "resnet101": "ResNet-101 (newer recipe)", "vit_b16": "ViT-B/16",
          "resnet50_a1": "ResNet-50 A1", "clip_b32": "CLIP B/32", "resnet50_plain": "ResNet-50 plain",
          "resnet101_plain": "ResNet-101 plain"}
SETS = {"imagenet_v2_top": "ImageNet-V2 “top images”", "imagenet_v2_threshold": "ImageNet-V2 “threshold 0.7”",
        "imagenet_v2": "ImageNet-V2 (main table)", "objectnet": "ObjectNet", "imagenet_r": "ImageNet-R",
        "imagenet_sketch": "ImageNet-Sketch", "natural_mean": "Average of V2, R and Sketch"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#8a8a8a"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 220})


def table(name: str) -> list[dict]:
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def signed(x: float, _=None) -> str:
    return "0" if abs(x) < 1e-9 else f"{x:+.2f}".replace("-", "−")


def panel(ax, title: str) -> None:
    """One small panel: models down the side, zero line, light vertical grid."""
    ax.set_title(title, pad=5)
    ax.set_ylim(len(MODELS) - 0.4, -0.6)
    ax.set_yticks(range(len(MODELS)), MODELS.values())
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(signed)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.9, zorder=1.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def dot(ax, y, r, value, color, filled=True, marker="o", size=5.6) -> None:
    lo, hi, v = float(r["lo"]), float(r["hi"]), float(r[value])
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(v, y, marker, ms=size, mfc=color if filled else "white", mec=color, mew=1.2, zorder=3)


def key(color, label, filled=True, marker="o"):
    return Line2D([], [], color=color, lw=1.6, marker=marker, ms=5.6, mfc=color if filled else "white", mec=color,
                  mew=1.2, label=label)


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(f"wrote report/figures/{name}.pdf and .png")


def gains(part: str) -> dict:
    rows = table("gain_split.csv") + table("gain_split_new_shifts.csv")
    return {(r["model"], r["heldout"]): r for r in rows if r["metric"] == "failure_auroc" and r["part"] == part}


def fig1() -> None:
    g = gains("shift")
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), sharex=True, sharey=True, layout="constrained")
    order = ["imagenet_v2_top", "imagenet_v2_threshold", "imagenet_v2", "objectnet", "imagenet_r", "imagenet_sketch"]
    for ax, s in zip(axes.flat, order):
        panel(ax, SETS[s])
        for y, m in enumerate(MODELS):
            r = g[m, s]
            clear = float(r["p_holm"]) < 0.05
            color = GRAY if not clear else BLUE if float(r["gain"]) > 0 else RED
            dot(ax, y, r, "gain", color, filled=clear)
    fig.supxlabel("Change in failure AUROC from training on corrupted instead of clean photos", fontsize=8, color=INK2)
    fig.legend(handles=[key(BLUE, "clearly helps"), key(RED, "clearly hurts"), key(GRAY, "not clear", False)],
               loc="outside upper center", ncols=3, frameon=False, fontsize=8)
    save(fig, "fig1_corrupted_vs_clean")


def fig2() -> None:
    damage = {r["model"]: r for r in table("confidence_damage.csv")}
    gain = {r["model"]: r for r in table("main_table.csv") if r["row"] == "E-A" and r["heldout"] == "natural_mean"}
    fig, ax = plt.subplots(figsize=(4.6, 3.1), layout="constrained")
    for m in MODELS:
        d, r = damage[m], gain[m]
        x, y = float(d["damage"]), float(r["failure_auroc"])
        ax.plot([float(d["low"]), float(d["high"])], [y, y], color=BLUE, lw=1.1, alpha=0.55)
        ax.plot([x, x], [float(r["lo"]), float(r["hi"])], color=BLUE, lw=1.1, alpha=0.55)
        ax.plot(x, y, "o", ms=6.5, mfc=BLUE, mec="white", mew=1.0, zorder=3)
    for m, dx, dy, ha in (("resnet50", -7, 7, "right"), ("resnet101", 7, 7, "left"), ("vit_b16", 7, 7, "left")):
        ax.annotate(MODELS[m], (float(damage[m]["damage"]), float(gain[m]["failure_auroc"])), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=8)
    ax.annotate("the other four models", (0.002, 0.0045), xytext=(0.0005, 0.0115), fontsize=8,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7})
    ax.axhline(0, color=INK2, lw=0.9, zorder=1.5)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK2, labelsize=7.5)
    ax.xaxis.set_major_formatter(signed)
    ax.yaxis.set_major_formatter(signed)
    ax.yaxis.set_major_locator(MultipleLocator(0.01))
    ax.set_xlabel("Damage: what the best simple repair gains on clean photos")
    ax.set_ylabel("Detector's gain over MSP,\naverage of V2, R and Sketch")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    save(fig, "fig2_damage_vs_gain")


def fig3() -> None:
    g = {(r["model"], r["heldout"], r["row"]): r for r in table("main_table.csv") + table("new_shifts.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.5), sharex=True, sharey=True, layout="constrained")
    order = ["natural_mean", "imagenet_v2", "imagenet_r", "imagenet_sketch", "objectnet"]
    for ax, s in zip(axes.flat, order):
        panel(ax, SETS[s])
        for y, m in enumerate(MODELS):
            dot(ax, y - 0.19, g[m, s, "E-A"], "failure_auroc", ORANGE, size=4.2)
            dot(ax, y + 0.19, g[m, s, "N-A"], "failure_auroc", BLUE, marker="D", size=3.4)
    axes[0, 2].tick_params(labelbottom=True)
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=[key(ORANGE, "This study's detector,\ntrained on corrupted photos"),
                               key(BLUE, "CANARY,\nclean photos only", marker="D")],
                      loc="center left", frameon=False, fontsize=8, labelspacing=1.2)
    fig.supxlabel("Gain in failure AUROC over plain confidence (MSP)", fontsize=8, color=INK2)
    save(fig, "fig3_canary")


def fig4() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True, sharey=True, layout="constrained")
    parts = {"repair": "Simple repair", "learn": "+ learning from clean photos", "shift": "+ seeing corrupted photos"}
    for ax, (part, title) in zip(axes, parts.items()):
        g = gains(part)
        panel(ax, title)
        for y, m in enumerate(MODELS):
            dot(ax, y, g[m, "natural_mean"], "gain", BLUE)
    fig.supxlabel("Change in failure AUROC, average of V2, R and Sketch", fontsize=8, color=INK2)
    save(fig, "fig4_gain_split")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (fig1, fig2, fig3, fig4):
        draw()
