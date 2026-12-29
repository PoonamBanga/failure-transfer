"""The rules of JOURNAL.md, section 27, as functions. Written before any of the five checks was run.

A "gain" is E minus D (corrupted minus clean training) for one model on one test set: a dict with gain, lo, hi and p_holm,
where p_holm is the p-value after the Holm correction within the family of its check.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

RESNETS = ["resnet50", "resnet101", "resnet50_a1", "resnet50_plain", "resnet101_plain"]
V2_LOSERS = ["vit_b16", "resnet50_plain", "resnet101_plain"]  # clear losses on ImageNet-V2 in the main table


def clear_gain(g) -> bool:
    return g["gain"] > 0 and g["p_holm"] < 0.05


def clear_loss(g) -> bool:
    return g["gain"] < 0 and g["p_holm"] < 0.05


def count(gains, test) -> int:
    return sum(map(test, gains))


def group_state(gains) -> str:
    """Check A, the five ResNets on one group of ImageNet-R photos."""
    helps = count(gains, clear_gain) >= 3
    none = count(gains, lambda g: g["hi"] < 0.01) >= 3
    return "help" if helps and not none else "no help" if none and not helps else "unclear"


def check_a(drawn: str, objects: str, drop_drawn: float, drop_objects: float) -> str:
    if drawn == "no help":
        return "rethink what drives the help on ImageNet-R"
    if drawn == objects == "help":
        return "the help is not about drawings"
    if drawn == "help" and objects == "no help":
        if abs(drop_objects - drop_drawn) <= 10:
            return "the help follows not being a photo"
        if drop_objects < drop_drawn:
            return "style and strength can't be separated"
    return "unclear"


def check_b(losers, average: float) -> str:
    """losers: the gains of V2_LOSERS with the new labels. average: the mean gain of the seven models."""
    n = count(losers, clear_loss)
    return "the harm holds" if n >= 2 else "mostly a label effect" if average > -0.002 else "partly"


def check_c1(sketch_resnets, v2_losers, new_v2: dict) -> dict:
    return {"help on Sketch": count(sketch_resnets, clear_gain) >= 4,
            "harm on ImageNet-V2": count(v2_losers, clear_loss) >= 2,
            "harm on the new V2 sets": all(count(g, clear_loss) >= 3 and count(g, clear_gain) <= 1 for g in new_v2.values())}


def check_c2(sketch: dict, v2: dict) -> dict:
    """Number of photos -> average gain of the five ResNets."""
    sizes = [n for n in sketch if n >= 2500]
    return {"the sign holds": all(sketch[n] > 0 and v2[n] <= 0 for n in sizes),
            "the help needs scarce data": sketch[25000] < sketch[2500] / 2}


def drawn_state(gains) -> str:
    n = count(gains, clear_gain)
    return "help" if n >= 3 else "no help" if n <= 1 else "unclear"


def check_d(cartoon: str, lines: list, gains, drops):
    """lines: the states at sigma 0.7, 1.4 and 2.8. gains, drops: five-ResNet averages on the four sets, in one order."""
    rho = float(spearmanr(drops, gains)[0])
    states = [cartoon, *lines]
    if all(s == "help" for s in states):
        return "style", rho
    if all(s == "no help" for s in states):
        return "neither", rho
    if cartoon == "no help" and lines[-1] == "help" and round(rho, 6) >= 0.8:
        return "strength", rho
    return "mixed", rho


def check_e(damage: dict, total: dict, sketch: dict, v2: dict) -> dict:
    """Each dict: "V1" and "V2" (the two sets of weights) -> value or gain."""
    return {"E1 V2": damage["V2"] >= 0.015, "E1 V1": damage["V1"] < 0.010,
            "E2 V2": total["V2"] >= 0.010, "E2 V1": total["V1"] < 0.005,
            "E3": clear_gain(sketch["V1"]) and clear_gain(sketch["V2"]), "E4": clear_loss(v2["V1"])}


def mean(values) -> float:
    return float(np.mean(list(values)))
