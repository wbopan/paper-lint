"""Aggregate printed geometry by paper, retaining physical evidence."""

import re
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from statistics import median

import numpy as np
import pymupdf as pm

from ..figure_lint.extract import is_bold
from ..layout import first_mentions
from .axes import cx, cy
from .figures import drift, figure
from .geometry import (
    bands,
    columns,
    footnotes,
    headings,
    inside,
    pixel_rules,
    rules,
    table,
    text,
)

MEANS = {
    "FG.multipanel_share",
    "FG.bold_sans_subpanel",
    "FG.nonblack_strokes",
    "FG.nonblack_text",
    "TB.non_numeric_share",
    "TB.italic_subheaders",
    "place.turn_next",
}
COUNTS = {"TB.yesno_matrix", "TB.tiny_fullwidth"}
MINIMA = {"FG.squashed_subplot", "face.heading_gap", "rhythm.wider"}


def measure(p):
    samples = defaultdict(list)
    details = {}
    palettes = []
    styles = []
    notes = []
    gaps = defaultdict(list)
    leading = []
    stacks = []
    body = [q for q in p.paragraphs if q.zone == "main_core"]
    mentions = first_mentions(body)
    captions = [c for c in p.captions if c.zone == "main_core" and c.kind in ("figure", "table")]
    counts = Counter((c.kind, c.num) for c in captions)
    for c in captions:
        key = c.kind, c.num
        if counts[key] == 1 and key in mentions:
            first = mentions[key][0]
            samples["place.turn_next"].append(
                (int(c.page > first), f"{c.kind.title()} {c.num} first p.{first} → p.{c.page}")
            )
    sizes = [q.n_lines for q in body if not q.is_list_item and q.n_lines >= 2]
    if len(sizes) > 1:
        samples["LY.para_height_uniform"].append(
            (np.std(sizes) / np.mean(sizes), f"{len(sizes)} non-list paragraphs of at least two lines")
        )
    with pm.open(p.path) as doc:
        cols = columns(p, doc)
        for i in range(1, p.main_core_end_page + 1):
            page = doc[i - 1]
            ss = list(text(page))
            em = p.body_size
            figs = [f for f in p.figure_regions if f.page == i and f.zone == "main_core"]
            tabs = [t for t in p.tables if t.page == i and t.zone == "main_core"]
            paths = page.get_drawings(extended=bool(figs))
            lines = list(rules(paths))
            images = [pm.Rect(a["bbox"]) for a in page.get_image_info()] if figs else []
            masks = []
            floats = []
            for obj in tabs + figs:
                kind = "figure" if obj in figs else "table"
                cap = next(
                    (c for c in captions if c.page == i and c.kind == kind and c.num == obj.caption_num), None
                )
                b = pm.Rect(obj.bbox) & page.rect
                if kind == "figure" and cols:
                    b.x0 = max(b.x0, cols[0].x0 - 4)
                    b.x1 = min(b.x1, cols[-1].x1 + 4)
                    if (
                        len(cols) == 2
                        and cap
                        and not cap.bbox[0]
                        < page.rect.width / 2 - 15
                        < page.rect.width / 2 + 15
                        < cap.bbox[2]
                    ):
                        col = cols[int(cx(cap.bbox) > page.rect.width / 2)]
                        b.x0 = max(b.x0, col.x0 - 4)
                        b.x1 = min(b.x1, col.x1 + 4)
                    for other in tabs + [c for c in captions if c.page == i and c != cap]:
                        if b.intersects(other.bbox) and other.bbox[3] < cy(b):
                            b.y0 = max(b.y0, other.bbox[3])
                if b.is_empty:
                    continue
                outer = b | pm.Rect(cap.bbox) if cap else b
                masks.append(outer)
                loc = f"{kind.title()} {obj.caption_num} p.{i}"
                floats.append((outer, loc))

                def add(key, value, extra="", location=loc):
                    samples[key].append((value, location + (" · " + extra if extra else "")))

                spans = [s for s in ss if inside(s, b)]
                if kind == "table":
                    table(obj, spans, lines, p.text_frame[0] if p.is_two_col and p.text_frame else None, add)
                    continue
                cap_sizes = [s["em"] for s in ss if cap and inside(s, cap.bbox)]
                selected = [
                    d
                    for d in paths
                    if (r := d.get("scissor") if d["type"] == "clip" else d.get("rect")) is not None
                    and b.x0 <= cx(r) <= b.x1
                    and b.y0 <= cy(r) <= b.y1
                    and d["type"] in ("f", "s", "fs", "clip")
                ]
                sw, frames = figure(
                    page, b, selected, spans, median(cap_sizes) if cap_sizes else None, images, add
                )
                if sw:
                    palettes.append(sw)
                if frames:
                    styles.append((loc, frames))
            for (a, s), (b, t) in combinations(sorted(floats, key=lambda f: f[0].y0), 2):
                if (
                    a.y0 < 0.22 * page.rect.height
                    and b.y0 < 0.65 * page.rect.height
                    and -2 <= b.y0 - a.y1 <= 50
                    and min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 * min(a.width, b.width)
                ):
                    stacks.append(s + " + " + t)
                    break
            if p.abstract_text and i == 1:
                norm = lambda v: re.sub(r"\s+", "", v).lower()
                abstract = norm(p.abstract_text)
                label = next((s for s in ss if norm(s["text"]) == "abstract"), None)
                content = []
                if label:
                    for s in ss:
                        if s["y"] <= label["y"] or not 0.7 * em < s["em"] < 1.04 * em:
                            continue
                        if (
                            p.is_two_col
                            and abs(cx(label["bbox"]) - page.rect.width / 2) > 30
                            and (cx(s["bbox"]) < page.rect.width / 2)
                            != (cx(label["bbox"]) < page.rect.width / 2)
                        ):
                            continue
                        if len(norm(s["text"])) >= 4 and norm(s["text"]) in abstract:
                            content.append(s)
                if content:
                    samples["LY.abstract_bold"].append(
                        (
                            sum(len(s["text"]) for s in content if is_bold(s))
                            / sum(len(s["text"]) for s in content),
                            "Abstract p.1",
                        )
                    )
            for k, col in enumerate(cols):
                visible = [
                    s
                    for s in ss
                    if col.x0 - 2 <= cx(s["bbox"]) <= col.x1 + 2
                    and col.y0 - em < s["y"] < col.y1 + 1.45 * em
                    and not any(inside(s, b) for b in masks)
                ]
                pool = lines
                if not any(abs(r[0] - col.x0) < 0.48 * em and r[1] > cy(col) for r in lines) and any(
                    0.65 * em < s["em"] < 0.96 * em and s["y"] > col.y1 - 6 * em for s in visible
                ):
                    pool = lines + list(pixel_rules(page, col))
                if footnotes(
                    col,
                    visible,
                    [
                        r
                        for r in pool
                        if not any(
                            b.x0 <= r[0] + 1 <= b.x1 and b.y0 - 0.5 <= r[1] <= b.y1 + 0.5 for b in masks
                        )
                    ],
                    em,
                    i == 1,
                ):
                    notes.append(i)
                main = bands([s for s in visible if abs(s["em"] - em) < 0.05 * em], 0.22 * em)
                leading.extend(
                    b[0]["y"] - a[0]["y"] for a, b in pairwise(main) if em < b[0]["y"] - a[0]["y"] < 1.6 * em
                )
                for num, level, right, gap in headings(page, col, visible, em):
                    loc = f"§{num} p.{i}"
                    samples["rhythm.wider"].append((right / em, f"{loc} · {right:.2f} pt clearance"))
                    if gap is not None:
                        gaps[level].append((gap, loc))
        if leading:
            for group in gaps.values():
                if len(group) >= 2:
                    lo, s = min(group)
                    hi, t = max(group)
                    samples["rhythm.space_drift"].append(
                        ((hi - lo) / median(leading), f"{s} {lo:.2f} pt vs {t} {hi:.2f} pt")
                    )
        if cols and body and p.main_core_end_page > 1:
            later = sum(i > 1 for i in notes)
            details["footnotes"] = dict(total=len(notes), after_first=later, pages=notes)
            samples["LY.zero_footnotes"].append(
                (int(not later), f"{len(notes)} separator blocks total, {later} after p.1")
            )
        if (
            len(captions) >= 2
            and len([v for v in p.tables + p.figure_regions if v.zone == "main_core"]) >= 2
            and p.main_core_end_page
        ):
            samples["LY.stacked_top_floats"].append(
                (len(stacks) / p.main_core_end_page, ", ".join(stacks) or "No stacked pairs")
            )
    if len(palettes) > 1:
        samples["sw.drift"].append((drift(palettes), f"{len(palettes)} figures with solid colors"))
    if styles:
        frames = [v for _, group in styles for v in group]
        details["frames"] = styles
        samples["FG.open_l_axes"].append(
            (
                int(len(frames) >= 3 and set(frames) == {"open"}),
                ", ".join(f"{name} ({group.count('open')}/{len(group)} open)" for name, group in styles),
            )
        )
    values = {}
    where = {}
    for key, items in samples.items():
        if key in MEANS | COUNTS:
            total = sum(v for v, _ in items)
            val = total / len(items) if key in MEANS else total
            spots = [s for v, s in items if v]
            loc = ", ".join(spots) or "No matches"
            if all(v in (0, 1) for v, _ in items):
                loc = f"{int(total)}/{len(items)} · " + loc
        else:
            val, loc = (min if key in MINIMA else max)(items)
            if key == "tab.rule_heavy":
                loc = ", ".join(f"{s} {v:.3f} pt" for v, s in items)
        values[key] = round(float(val), 7)
        where[key] = loc
    return values, where, details
