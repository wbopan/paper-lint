"""Independent advisory measurements with their own frozen, leave-one-out references."""

import gzip
import json
from pathlib import Path

import numpy as np

from . import density
from .visual_checks import printed

TEXT = {
    "distinct_hyp2": (
        "Distinct hyphenated modifiers in two sentences",
        "",
        "Several modifiers before nouns can slow a first reading.",
        "Check whether each distinction is needed here. Technical terms can be appropriate.",
    ),
    "body_nn100": (
        "Common noun compounds per 100 body words",
        "",
        "Dense noun sequences can hide relationships. Examples favor pairs absent from the early vocabulary.",
        "Read these sentences for clarity. The parser can misclassify a word.",
    ),
}
VISUAL = {
    "TB.narrow_fill": (
        "Narrowest full-width table band",
        "%",
        "A narrow table can interrupt both columns.",
        "Check whether the table and any neighboring panel need the full width.",
    ),
    "rail.foreign": (
        "Vertical axis title near a neighboring plot",
        " pt",
        "A label close to the previous plot can appear to belong to it.",
        "Check the gap on each side of the label at print scale.",
    ),
    "fit.f_scatter": (
        "Variation in printed figure caption lengths",
        "% CV",
        "Captions use similar amounts of horizontal space.",
        "Check whether each caption explains what to look for. Similar lengths alone need no edit.",
    ),
    "seq.wide": (
        "Pages with full-width floats on pages 2–7",
        "",
        "Repeated wide floats can interrupt both columns.",
        "Review the reading order on the listed pages.",
    ),
    "sw.pale_steps": (
        "Lightness levels within one hue",
        "",
        "Adjacent shades can be hard to distinguish in print.",
        "Inspect the legend at final size. A continuous scale may be intentional.",
    ),
    "inline.weight": (
        "Longest inline emphasis as a share of column width",
        "%",
        "The longest emphasized phrase covers little of a line.",
        "Check whether key distinctions are easy to find. Follow venue typography.",
    ),
    "place.mix_run": (
        "Consecutive pages with adjacent figures and tables",
        "",
        "Repeated stacks may separate text from its illustrations.",
        "Check that each pair supports the same comparison.",
    ),
    "seam.optical": (
        "Header rule as a share of the printed gap",
        "%",
        "A heavy line in a small gap can crowd the header.",
        "Check row padding around the rule.",
    ),
    "cap.figure_height": (
        "Largest caption height relative to figure ink",
        "%",
        "Short captions may leave readers to infer the comparison.",
        "Check whether axes and panel meanings are clear.",
    ),
    "review.collision": (
        "Review line numbers over printed ink",
        "",
        "A displaced margin number can cover text or graphics.",
        "Inspect the listed lines in the review PDF.",
    ),
    "route.third": (
        "Extra click regions on wrapped links",
        "",
        "A line break can add a third click region, sometimes over another link or a margin number.",
        "Inspect the listed coordinates measured from the page’s top left.",
    ),
}
QA = {"review.collision", "route.third"}
HIGH = {"distinct_hyp2", "TB.narrow_fill", "review.collision"}


def reference(mode):
    with gzip.open(Path(__file__).parent / "data" / f"ref_{mode}.json.gz") as f:
        rows = json.load(f)
    if (
        len(rows) != 171
        or len({r["digest"] for r in rows}) != 171
        or sum(r["systems"] for r in rows) != 22
        or any(not r["values"] or not all(map(np.isfinite, r["values"].values())) for r in rows)
    ):
        raise ValueError(f"Invalid {mode} reference")
    return rows


def assess(key, value, sample, unit):
    if key in QA:
        return (
            value > 0,
            "Any verified overlap"
            if key == "review.collision"
            else "Any intervening same-destination rectangle on a same-column wrap",
        )
    low = key in printed.LOW
    threshold = np.percentile(sample, 10 if low else 90)
    return (value < threshold if low else value > threshold), (
        "Below P10 " if low else "Above P90 "
    ) + display(threshold, unit)


def display(value, unit):
    return f"{value * (100 if unit.startswith('%') else 1):.5g}{unit}"


def checks(paper, result, mode):
    from .checks import GOOD, IMPROVE, check

    rows = [r for r in reference(mode) if r["year"] < 2023 and r["digest"] != result["paper"]["sha256"]]
    if mode == "density":
        rules = TEXT
        systems = result["coverage"]["slice"] == "systems"
        vocab = {t for r in rows for t in r["terms"]}
        rows = [r for r in rows if r["systems"] == systems]
        label = "Systems" if systems else "ML/NLP"
        values, where, _ = density.measure(paper, vocab)
    else:
        rules = VISUAL
        columns = 1 + int(paper.is_two_col)
        rows = [r for r in rows if not r["systems"] and r["columns"] == columns]
        label = f"{columns}-column"
        values, where, _ = printed.measure(paper)
    missing = []
    for k, (title, unit, why, advice) in rules.items():
        sample = [r["values"][k] for r in rows if k in r["values"]]
        result["raw_metrics"][k] = values.get(k)
        if k not in values or (not sample and k not in QA):
            missing.append(k)
            continue
        flag, criterion = assess(k, values[k], sample, unit)
        if k not in QA:
            criterion += f" · 2020–22 {label}, n={len(sample)}"
        row = check(k, title, IMPROVE if flag else GOOD, display(values[k], unit), why, where[k], criterion)
        row.update(priority="High" if k in HIGH else "Mid", suggestion=advice)
        yield row
    if missing:
        result["coverage"]["notes"].append(
            f"{mode.title()} N/A (insufficient evidence or reference) · " + ", ".join(missing)
        )
