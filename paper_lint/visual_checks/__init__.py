"""Column-matched, advisory visual comparisons. No shared parser state is changed."""

import json
from pathlib import Path

import numpy as np

from .measure import measure

HIGH = {
    "FG.bold_sans_subpanel",
    "FG.open_l_axes",
    "FG.multipanel_share",
    "LY.para_height_uniform",
    "TB.non_numeric_share",
    "LY.zero_footnotes",
    "tab.rule_heavy",
    "cell.header_width_tax",
    "place.turn_next",
    "pxplot.panel_size",
}
LOWER = {
    "FG.tall_subplot",
    "FG.squashed_subplot",
    "LY.para_height_uniform",
    "sw.drift",
    "sw.chroma_balance",
    "face.heading_gap",
    "rhythm.wider",
}

# Each observation has a unit, readable title, interpretation and concrete editing decision.
RULES = {
    "FG.bold_sans_subpanel": (
        "%",
        "Bold sans-serif panel labels",
        "Large differences in weight can compete with the caption.",
        "Compare the embedded (a) and (b) labels with the caption, including labels beneath the plot.",
    ),
    "FG.open_l_axes": (
        "",
        "Open axes throughout",
        "An open frame exposes only the left and bottom spines.",
        "Check whether a shared scale remains clear without a top or right boundary.",
    ),
    "FG.multipanel_share": (
        "%",
        "Figures with paired panel labels",
        "A high share of lettered figures can require repeated cross-referencing.",
        "Group panels that support a single comparison.",
    ),
    "LY.para_height_uniform": (
        " CV",
        "Variation in paragraph line counts",
        "Similar paragraph heights can make transitions hard to scan.",
        "Check paragraph breaks at changes of topic.",
    ),
    "TB.non_numeric_share": (
        "%",
        "Text-dominated tables",
        "Tables with few numbers rely on row and column alignment to make comparisons clear.",
        "Check whether the entries can be compared across rows.",
    ),
    "LY.zero_footnotes": (
        "",
        "No ruled notes after page one",
        "The first page can contain author and venue notes.",
        "Check where supporting details appear. A paper may legitimately need no footnotes.",
    ),
    "TB.yesno_matrix": (
        "",
        "Categorical comparison matrices",
        "Brief labels can hide different definitions of support.",
        "Clarify what a check mark or partial result means in the table.",
    ),
    "LY.stacked_top_floats": (
        "%",
        "Pages with stacked top floats",
        "Stacked figures and tables can separate prose from its continuation.",
        "Check the reading order across each pair.",
    ),
    "TB.tiny_fullwidth": (
        "",
        "Full-width tables of six rows or fewer",
        "A shallow table can interrupt both columns.",
        "Check whether the data could fit one column at a readable size.",
    ),
    "FG.nonblack_strokes": (
        "%",
        "Gray share of dark neutral vector strokes",
        "Light strokes can lose definition in print.",
        "Inspect the axes and connectors at print scale.",
    ),
    "FG.nonblack_text": (
        "%",
        "Gray share of dark neutral figure text",
        "Muted text can become hard to read in print.",
        "Review annotation and tick contrast at final size.",
    ),
    "FG.tall_subplot": (
        "",
        "Minimum axes width relative to height",
        "A tall frame can crowd horizontal comparisons.",
        "Check the x-axis spacing. Widen the panel or reduce its height if the data allow.",
    ),
    "FG.squashed_subplot": (
        "×",
        "Frame height relative to tick size",
        "A low height in tick ems leaves little vertical space to compare values.",
        "Inspect the shortest scaled frame, including in single-frame figures. Marginal plots may intentionally be shallow.",
    ),
    "LY.abstract_bold": (
        "%",
        "Bold type in the abstract",
        "Emphasis in the abstract can compete with heading weight.",
        "Check that the emphasis follows venue conventions.",
    ),
    "TB.italic_subheaders": (
        "%",
        "Tables with italic group rows",
        "Isolated italic rows can resemble data entries.",
        "Check that each group label clearly spans its rows.",
    ),
    "TB.mono_in_table": (
        "%",
        "Monospaced text in a table",
        "Fixed-width strings can widen columns.",
        "Keep literal identifiers legible and check wrapping.",
    ),
    "tab.rule_heavy": (
        " pt",
        "First interior header rule",
        "Heavy separators can dominate the table hierarchy.",
        "Compare header thickness with the outer rules.",
    ),
    "cell.header_width_tax": (
        "%",
        "Table width added by column headings",
        "This measures the horizontal overhang beyond aligned body columns, excluding the stub.",
        "Check the widest headings for shorter labels or line breaks.",
    ),
    "place.turn_next": (
        "%",
        "Floats on later pages than their first mention",
        "A forward page turn interrupts comparison with the text.",
        "Check placement near the first callout, especially across multiple pages.",
    ),
    "pxplot.panel_size": (
        "×",
        "Largest to smallest frame area",
        "This compares independent axes frames, including insets and auxiliary plots within a lettered panel.",
        "Compare the space given to peer plots. Marginal histograms may need less space.",
    ),
    "pxplot.panel_spread": (
        " pp",
        "Ink density range across frames",
        "Uneven grayscale ink coverage can draw attention to just one frame.",
        "Check whether the difference reflects data density or styling.",
    ),
    "sw.drift": (
        " ΔE76",
        "Median palette distance across figures",
        "Repeated solid colors can suggest a common meaning across figures.",
        "Check whether reused colors denote the same groups.",
    ),
    "sw.chroma_balance": (
        "%",
        "Peak chromatic share of color variation",
        "A low share means lightness explains much of the variation in the dominant colors.",
        "Check that neighboring shades remain distinct.",
    ),
    "face.heading_gap": (
        "%",
        "Smallest panel label relative to caption",
        "Small panel letters can be hard to locate from a caption.",
        "Read the lettering at final column width.",
    ),
    "node.two_ends": (
        "",
        "Double-headed vector arrows",
        "A bidirectional connector may obscure which way information travels.",
        "Confirm both directions are intended. Only separate native vector arrowheads are measurable.",
    ),
    "rhythm.space_drift": (
        " lines",
        "Range of same-level heading gaps",
        "Very uniform or uneven spacing can reflect layout constraints.",
        "Compare the widest and narrowest gaps before changing template spacing.",
    ),
    "rhythm.wider": (
        " em",
        "Narrowest right margin on a heading",
        "A long heading nearly fills its column.",
        "Inspect line endings and hanging indents.",
    ),
}


def peers(rows, key, columns, digest):
    return [
        r["values"][key]
        for r in rows
        if r["columns"] == columns and r["year"] < 2023 and r["digest"] != digest and key in r["values"]
    ]


def decision(key, value, sample):
    lo, hi = np.percentile(sample, [10, 90])
    if key in {"LY.zero_footnotes", "FG.open_l_axes"}:
        return value == 1, f"Review occurrence ({sum(sample):g}/{len(sample)} peers)"
    if key == "rhythm.space_drift":
        return value < lo or value > hi, f"P10–P90 {lo:.4g}–{hi:.4g} lines"
    if key in LOWER:
        return value < lo, "Below P10 " + display(key, lo)
    return value > hi, "Above P90 " + display(key, hi)


def display(key, value):
    if key in {"LY.zero_footnotes", "FG.open_l_axes"}:
        return "Yes" if value else "No"
    unit = RULES[key][0]
    if unit in ("%", " pp"):
        value *= 100
    return f"{value:.4g}{unit}"


def checks(paper, result):
    from ..checks import GOOD, IMPROVE, check

    rows = json.loads(Path(__file__).parents[1].joinpath("data/ref_visual.json").read_text())
    if (
        len({r["digest"] for r in rows}) != 149
        or len(rows) != 149
        or any(
            r["systems"]
            or r["columns"] not in (1, 2)
            or not r["values"]
            or not r["values"].keys() <= RULES.keys()
            or not all(map(np.isfinite, r["values"].values()))
            for r in rows
        )
        or [sum(r["columns"] == c and r["year"] < 2023 for r in rows) for c in (1, 2)] != [54, 48]
    ):
        raise ValueError("Invalid visual reference data")
    columns = 1 + int(paper.is_two_col)
    digest = result["paper"]["sha256"]
    systems = result["coverage"]["slice"] == "systems"
    aspects = json.loads(Path(__file__).parents[1].joinpath("data/ref_aspect.json").read_text())
    aspect_key = "FG.tall_subplot"
    if (
        len(aspects) != 100
        or len({r["digest"] for r in aspects}) != 100
        or sum(r["systems"] for r in aspects) != 20
        or any(
            r["columns"] not in (1, 2)
            or not 0 < r["values"][aspect_key] < np.inf
            for r in aspects
        )
    ):
        raise ValueError("Invalid axes aspect reference data")
    aspect_sample = peers([r for r in aspects if r["systems"] == systems], aspect_key, columns, digest)
    limit = np.percentile(aspect_sample, 10) if aspect_sample else None
    values, where, details = measure(paper, aspect_limit=limit)
    raw = result["raw_metrics"]
    raw["visual_geometry"] = details
    missing = []
    for key, (_, title, why, advice) in RULES.items():
        if columns == 1 and key == "LY.zero_footnotes":
            raw[key] = None
            missing.append(key)
            continue
        sample = aspect_sample if key == aspect_key else peers(rows, key, columns, digest)
        raw[key] = values.get(key)
        if key not in values or not sample:
            missing.append(key)
            continue
        value = values[key]
        flag, criterion = decision(key, value, sample)
        domain = "Systems, " if key == aspect_key and systems else ""
        criterion += f" · 2020–22, {domain}{columns}-column, n={len(sample)}"
        row = check(key, title, IMPROVE if flag else GOOD, display(key, value), why, where[key], criterion)
        row.update(priority="High" if key in HIGH else "Mid", suggestion=advice)
        yield row
    if missing:
        result["coverage"]["notes"].append(
            "Visual N/A (insufficient evidence or reference data) · " + ", ".join(missing)
        )
