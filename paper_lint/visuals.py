"""Printed figure widths, table focus and exact label comparisons."""

import re
import unicodedata
from collections import defaultdict
from statistics import median

import numpy as np
import pymupdf as pm

from .layout import prose_end_page, prefix

FAMILIES = {
    "percentage": r"%|\bpercent(?:age)?s?\b",
    "time": r"\b(?:wall(?:[- ]?clock)?|latency|runtime|run time|time|hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|milliseconds?|days?)\b|(?-i:(?:\b\d+(?:\.\d+)?\s*|\()(?:s|h|ms)\b|\b\d+\s*m\s*(?=cap|\(%))|\bwall\s*\(m\)",
    "money": r"\$|\b(?:usd|dollars?|euros?)\b|€",
    "length/scale": r"\b(?:tokens?|toks?|words?|lengths?)\b|\b\d+(?:\.\d+)?\s?(?-i:[KM])\b",
    "count": r"#\s*[A-Za-z]|\b(?:counts?|turns?|messages?|alerts?|posts?|runs?|steps?|calls?|seeds?|samples?|tasks?|examples?|iterations?|epochs?|requests?|agents?)\b",
    "score": r"\b(?:scores?|ratings?|ratios?|ranks?|f[- ]?1|accuracy|acc|bleu|rouge|auc|mse|rmse|mae|perplexity|ppl|precision|recall|reward)\b",
}


def figure_widths(doc, paper):
    caps = [c for c in paper.captions if c.kind == "figure" and c.zone == "main_core" and c.num]
    if not paper.is_two_col or len(caps) < 2:
        return []
    w = paper.page_width
    mid = w / 2
    spans = [
        (l["bbox"][0], l["bbox"][2])
        for i in range(min(6, prose_end_page(paper)))
        for b in doc[i].get_text("dict", flags=0)["blocks"]
        for l in b["lines"]
        if 0.29 * w < l["bbox"][2] - l["bbox"][0] < 0.43 * w
        and any(abs(s["size"] - paper.body_size) < 0.5 for s in l["spans"])
    ]
    left = [x for x, _ in spans if x < 0.24 * w]
    right = [u for _, u in spans if u > 0.76 * w]
    if not left or not right:
        return []
    width = median(right) - median(left)
    rows = []
    for c in caps:
        x, y, u, _ = c.bbox
        wide = x < mid - 6 and u > mid + 6
        clip = pm.Rect(
            (w - width) / 2 - 5 if wide or x < mid - 6 else mid,
            55,
            (w + width) / 2 + 5 if wide or x > mid - 6 else mid,
            y - 1,
        )
        if clip.is_empty:
            return []
        pix = doc[c.page - 1].get_pixmap(matrix=pm.Matrix(2, 2), clip=clip, colorspace=pm.csGRAY)
        mat = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 185
        active = np.flatnonzero(mat.any(axis=1))
        if not active.size:
            return []
        gaps = np.where(np.diff(active) > 20)[0]
        start = next((active[g + 1] for g in gaps[::-1] if active[-1] - active[g + 1] > 55), 0)
        ink = np.flatnonzero(mat[start:].any(axis=0))
        ratio = (ink[-1] - ink[0] + 1) / (2 * width)
        size = "single" if ratio <= 0.55 else "full" if ratio > 0.60 else "uncertain"
        rows.append((size, f"Fig. {c.num} p.{c.page} {size} ({ratio:.1%})"))
    return rows


def table_rows(page, table):
    x, y, u, v = table.bbox
    lines = []
    for b in page.get_text("dict", flags=0)["blocks"]:
        for l in b["lines"]:
            a, top, r, z = l["bbox"]
            if x - 1 <= (a + r) / 2 <= u + 1 and y <= (top + z) / 2 <= v:
                lines.append(((top + z) / 2, a, "".join(s["text"] for s in l["spans"]).strip()))
    bands = []
    for yy, xx, s in sorted(lines):
        if not bands or yy - bands[-1][0] > 3:
            bands.append((yy, []))
        bands[-1][1].append((xx, s))
    return [" ".join(s for _, s in sorted(cells)).strip() for _, cells in bands]


def themes(rows):
    text = " | ".join(rows)
    families = [k for k, p in FAMILIES.items() if re.search(p, text, re.IGNORECASE)]
    # Exclude row indices such as "(b) 0.4" and subfigure labels below the table.
    panels = []
    for i, row in enumerate(rows):
        if re.match(r"^\(a\)\s+[A-Z]", row):
            for later in rows[i + 2 :]:
                if re.match(r"^\(b\)\s+[A-Z]", later):
                    panels = [row, later]
                    break
    terms = [set(re.findall("[a-z]{2,}", s.lower())) for s in rows]
    for j, h in enumerate(terms[:2]):
        for k in range(j + 3, len(rows)):
            if min(len(h), len(terms[k])) < 2 or any(
                len(row.split()) < 2 or "{" in row for row in (rows[j], rows[k])
            ):
                continue
            repeated = len(h & terms[k]) >= 0.75 * len(h | terms[k])
            switched = (
                rows[j][0].isalpha()
                and rows[j].split()[0] == rows[k].split()[0]
                and all(
                    any(re.search(p, row, re.IGNORECASE) for p in FAMILIES.values())
                    for row in (rows[j], rows[k])
                )
            )
            if (
                (repeated or switched)
                and not re.search(r"\b\d+\s+\d+\b|\d\.\d|[∀∈]", rows[j] + " " + rows[k])
                and any(re.search(r"\d", row) for row in rows[j + 1 : k])
            ):
                panels.extend([rows[j], rows[k]])
    if panels or len(families) >= 4:
        return ", ".join(families + [f"“{x}”" for x in dict.fromkeys(panels)])


OUTCOMES = {
    "breach",
    "count",
    "success",
    "failure",
    "score",
    "error",
    "rate",
    "violation",
    "accuracy",
    "pass",
    "reward",
    "loss",
    "cost",
    "time",
}
BUDGET = re.compile(r"\b([a-zA-Z]{3,})[‐‑– -]([a-zA-Z]{3,})\s*\(\s*/?(\d+|%)\s*\)")


def label_differences(headers, caption):
    def words(text):
        return re.findall("[a-z]+", unicodedata.normalize("NFKC", text).lower())

    def noun(w):
        return w.removesuffix("es") if w.endswith(("ches", "sses")) else w.removesuffix("s")

    original = re.findall("[a-zA-Z]+", unicodedata.normalize("NFKC", caption))
    w = words(caption)
    for h in headers:
        a = words(h)
        if len(a) < 3 or min(map(len, a[:2])) < 3 or noun(a[2]) not in OUTCOMES:
            continue
        for i in range(len(w) - 2):
            if a[:2] == w[i : i + 2] and noun(w[i + 2]) in OUTCOMES and noun(w[i + 2]) != noun(a[2]):
                yield f"header “{h}” vs caption “{' '.join(original[i : i + 3])}”"


def visuals(paper):
    focus, differences = [], []
    labels = defaultdict(dict)
    captions = {(c.page, c.num): c.text for c in paper.captions if c.kind == "table"}
    with pm.open(paper.path) as doc:
        widths = figure_widths(doc, paper)
        for kind, regions in (("Table", paper.tables), ("Figure", paper.figure_regions)):
            for region in regions:
                if not region.caption_num or region.zone not in {"main_core", "appendix"}:
                    continue
                page = doc[region.page - 1]
                loc = prefix(region) + f"{kind} {region.caption_num} p.{region.page}"
                if kind == "Table":
                    if (hit := themes(table_rows(page, region))):
                        focus.append(f"{loc} · {hit}")
                    caption = captions.get((region.page, region.caption_num), "")
                    differences.extend(f"{loc} {d}" for d in label_differences(region.header_cells, caption))
                for line in page.get_text(clip=pm.Rect(region.bbox)).splitlines():
                    for m in BUDGET.finditer(unicodedata.normalize("NFKC", line)):
                        a, b, unit = m.groups()
                        key = (a.lower(), b.lower().removesuffix("ing"), unit)
                        labels[key].setdefault(b.lower(), f"{loc} “{m[0]}”")
    differences.extend(" vs ".join(forms.values()) for forms in labels.values() if len(forms) > 1)
    return widths, focus, differences
