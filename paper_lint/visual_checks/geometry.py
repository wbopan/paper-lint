"""Independent PDF geometry for main-body visual measurements."""

import re
from itertools import pairwise
from statistics import median, mode

import numpy as np
import pymupdf as pm

from ..figure_lint.extract import is_bold
from ..layout import prose_end_page
from ..pdf_parser import is_mono_span
from .axes import cx, cy, segments

# Computer Modern, TX/PX, AMS and Euler mathematical faces, including PDF subset names.
_MATH_FONT = re.compile(r"math|(?:cm|tx|px)(?:mi|b?sy|ex)|ms[ab]m|eu[fsr][mb]", re.I)


def vertical_em(size, trace):
    return size**2 / trace if trace and trace > 0 else size


def text(page, *, directions=False):
    # Microtype stretches only the horizontal axis. Match PDF glyph origins before undoing it.
    traces = {}
    hidden = set()
    for run in page.get_texttrace():
        visible = run["type"] != 3 and run.get("opacity") != 0
        for _, _, (x, y), _ in run["chars"]:
            key = round(x, 1), round(y, 1)
            if visible:
                traces[key] = run["size"] if run["dir"][0] > 0.99 else None
            else:
                hidden.add(key)
    for b in page.get_text("dict", flags=pm.TEXTFLAGS_DICT & ~pm.TEXT_PRESERVE_IMAGES)["blocks"]:
        for l in b.get("lines", []):
            for s in l["spans"]:
                if s.get("alpha") == 0 or not s["text"].strip():
                    continue
                x, y = s["origin"]
                key = round(x, 1), round(y, 1)
                if key in hidden and key not in traces:
                    continue
                trace = traces.get(key) if l["dir"][0] > 0.99 else None
                if directions:
                    s = dict(s, direction=l["dir"], line=l["bbox"])
                yield dict(s, em=vertical_em(s["size"], trace), y=y)


def painted(paths):
    """Keep clipping geometry, but exclude unpainted components of mixed paths."""
    for d in paths:
        if d["type"] == "clip":
            yield d
            continue
        fill = d.get("fill") if d.get("fill_opacity") != 0 else None
        stroke = d.get("color") if d.get("stroke_opacity") != 0 else None
        if fill is None and stroke is None:
            continue
        if fill != d.get("fill") or stroke != d.get("color"):
            d = dict(d, fill=fill, color=stroke, type="f" if fill else "s")
        yield d


def inside(s, b):
    return b[0] <= cx(s["bbox"]) <= b[2] and b[1] <= cy(s["bbox"]) <= b[3]


def rules(paths):
    # A stroked booktabs rule can be a zero-height rectangle.
    for d in paths:
        r = d.get("rect")
        if r is None or r.width < 10:
            continue
        if d.get("fill_opacity") != 0 and d.get("fill") and min(d["fill"]) < 0.85 and 0 < r.height < 3:
            yield r.x0, cy(r), r.x1, r.height
        elif d.get("stroke_opacity") != 0 and d.get("color") and min(d["color"]) < 0.85 and d.get("width"):
            for a, b in segments(d):
                if abs(a.y - b.y) < 0.05 and abs(a.x - b.x) > 10:
                    yield min(a.x, b.x), a.y, max(a.x, b.x), d["width"]


def bands(ss, tol):
    rows = []
    for s in sorted(ss, key=lambda s: s["y"]):
        if not rows or s["y"] - rows[-1][0]["y"] > tol:
            rows.append([])
        rows[-1].append(s)
    return [sorted(r, key=lambda s: s["bbox"][0]) for r in rows]


def abstract_spans(p, ss, cols):
    """Recover the first-page abstract from ordered lines in the heading's column."""

    def norm(value):
        return re.sub(r"\s+", "", value).casefold()

    label = next((s for s in ss if norm(s["text"]) == "abstract"), None)
    if not label:
        return
    lines = [
        norm(line)
        for q in p.paragraphs
        if q.zone == "abstract"
        for page, line in zip(q.line_pages, q.line_texts)
        if page == 1
    ]
    mid = p.page_width / 2
    x = cx(label["bbox"])
    narrow = p.is_two_col and abs(x - mid) > 30
    left = cols[0].x0 if cols else 0
    right = cols[-1].x1 if cols else p.page_width
    first = next((norm(q["title"]) for q in p.sections if q["zone"] == "main_core" and q["page"] == 1), None)
    em = p.body_size
    below = [
        s
        for s in ss
        if s["y"] > label["y"] + 0.4 * em
        and left <= cx(s["bbox"]) <= right
        and (not narrow or (cx(s["bbox"]) < mid) == (x < mid))
        and s["em"] >= 0.7 * em
    ]
    rows = bands(below, 0.25 * em)
    cursor = 0
    matched = []
    boundary = None
    for i, row in enumerate(rows):
        value = norm("".join(s["text"] for s in row))
        if (
            value == first
            or re.fullmatch(r"(?:(?:1|i)\.?)?introduction", value)
            or (re.match(r"^1\.?[a-z]", value) and all(is_bold(s) for s in row))
        ):
            boundary = i
            break
        # Anchor the geometry to complete lines in reading order, never individual words.
        if value in lines[cursor:]:
            cursor = lines.index(value, cursor) + 1
            matched.append(i)
    if not matched:
        return
    # A printed line can be split or reordered by the prose parser. Recover
    # such lines between anchors, and a short final line before a known heading.
    left = min(rows[i][0]["bbox"][0] for i in matched)
    size = median(rows[i][0]["em"] for i in matched)
    end = matched[-1]
    if boundary == end + 2:
        end += 1
    for i in range(matched[0], end + 1):
        row = rows[i]
        if i not in matched and not (
            0.8 * size < row[0]["y"] - rows[i - 1][0]["y"] < 1.55 * size
            and abs(row[0]["bbox"][0] - left) <= 0.5 * size
            and abs(row[0]["em"] - size) <= 0.05 * size
        ):
            continue
        # Bold mathematical variables are not typographic emphasis in prose.
        for s in row:
            if not _MATH_FONT.search(s["font"]):
                yield s


def cells(row, em):
    out = []
    for s in row:
        b = pm.Rect(s["bbox"])
        if not out or b.x0 - out[-1].x1 >= 0.52 * em:
            out.append(b)
        else:
            out[-1] |= b
    return out


def header_tax(rows, n, em, width):
    header = cells(rows[n - 1], em)
    body = [cells(r, em) for r in rows[n:]]
    regular = [r for r in body if len(r) == len(header)]
    if len(header) < 2 or len(regular) < 2 or len(regular) * 2 < len(body):
        return
    zones = [(min(v.x0 for v in col), max(v.x1 for v in col)) for col in zip(*regular)]
    for j, ((_, r), (l, _)) in enumerate(pairwise(zones)):
        if l - r < 0.09 * em or not cx(header[j]) <= (l + r) / 2 <= cx(header[j + 1]):
            return
    return sum(max(0, l - b.x0) + max(0, b.x1 - r) for (l, r), b in zip(zones[1:], header[1:])) / width


def table(t, ss, lines, frame_width, add):
    if not ss:
        return
    b = pm.Rect(t.bbox)
    em = median(s["em"] for s in ss)
    if not em or not b.width:
        return
    rows = bands([s for s in ss if 0.55 * em <= s["em"] <= 1.28 * em], 0.24 * em)
    if len(rows) < 2:
        return
    for left, y, right, weight in sorted(lines, key=lambda x: x[1]):
        if (
            min(right, b.x1) - max(left, b.x0) < 0.88 * b.width
            or abs((left + right) / 2 - cx(b)) > 0.065 * b.width
        ):
            continue
        n = sum(r[0]["y"] < y for r in rows)
        if 0 < n <= min(3, len(rows) / 2) and b.y0 < y < b.y1:
            add("tab.rule_heavy", weight)
            value = header_tax(rows, n, em, b.width)
            if value is not None:
                add("cell.header_width_tax", value)
            break
    if frame_width:
        add(
            "TB.tiny_fullwidth",
            int(b.width > 0.60 * frame_width and len(rows) <= 6),
            f"{len(rows)} rows, {b.width / max(1, b.height):.1f}× wide",
        )
    italic = any(
        len(cells(row, em)) == 1
        and all(s["flags"] & 2 or "ital" in s["font"].lower() for s in row)
        and sum(len(s["text"]) for s in row) > 5
        for row in rows[1:-1]
    )
    add("TB.italic_subheaders", int(italic))
    add(
        "TB.mono_in_table",
        sum(len(s["text"]) for s in ss if is_mono_span(s)) / sum(len(s["text"]) for s in ss),
    )
    if t.n_cells:
        prose = t.n_numeric_cells / t.n_cells < 0.25 and t.number_count < 6
        add("TB.non_numeric_share", int(prose))
        data = [c.strip().lower() for row in t.cell_rows[1:] for c in row[1:] if c.strip()]
        if data:
            markers = {"yes", "no", "✓", "✗", "✔", "✘", "partial", "multi", "pipe", "✕", "✖", "√"}
            choices = markers | {
                "single",
                "full",
                "both",
                "none",
                "true",
                "false",
                "n/a",
                "y",
                "n",
                "–",
                "-",
                "×",
            }
            add(
                "TB.yesno_matrix",
                int(
                    prose
                    and len(data) >= 6
                    and not markers.isdisjoint(data)
                    and sum(c in choices for c in data) >= 0.45 * len(data)
                ),
            )


def footnotes(col, ss, lines, em, first):
    """Count separator blocks, not superscripts or individual note numbers."""
    for x, y, u, weight in sorted(lines, key=lambda r: -r[1]):
        if abs(x - col.x0) > 0.48 * em or not 0.064 * col.width <= u - x < 1.025 * col.width or weight > 1.8:
            continue
        if not col.y0 + 0.56 * col.height < y < col.y1 + em:
            continue
        below = [s for s in ss if y < s["y"] < col.y1 + 1.45 * em and 0.42 * em < s["em"] < 1.5 * em]
        regular = [
            s
            for s in below
            if (s["em"] >= 0.67 * em or (s["em"] >= 0.60 * em and len(s["text"]) > 4)) and not s["flags"] & 1
        ]
        if not regular:
            continue
        row = min(regular, key=lambda s: s["y"])
        if row["y"] - y > (2.08 if first else 1.82) * em:
            continue
        if sum(len(s["text"]) for s in regular if s["em"] > 0.963 * em) > 0.22 * sum(
            len(s["text"]) for s in regular
        ):
            continue
        marked = any(
            s["em"] <= 0.79 * em
            and -0.3 * em <= s["bbox"][0] - col.x0 <= 3.45 * em
            and 0.08 * em < row["y"] - s["y"] < em
            and -0.36 * em < row["bbox"][0] - s["bbox"][2] < 2.1 * em
            for s in below
        )
        if marked or (
            first
            and row["bbox"][0] < col.x0 + 2.45 * em
            and max(s["bbox"][3] for s in regular) > col.y1 - 2 * em
        ):
            return 1
    return 0


def headings(page, col, ss, em):
    """Recover separate numbers and hanging continuations without altering parser headings."""
    rows = bands([s for s in ss if 0.76 * em < s["em"] < 1.68 * em], 0.2 * em)
    bold = lambda s: is_bold(s) or "medi" in s["font"].lower()
    for j, row in enumerate(rows):
        s = row[0]
        if abs(s["bbox"][0] - col.x0) > 0.32 * em or not bold(s) or s["em"] < 0.91 * em:
            continue
        title = " ".join(v["text"].strip() for v in row)
        m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+\S", title)
        if not m or sum(len(v["text"]) for v in row if bold(v)) < 0.8 * len(title.replace(" ", "")):
            continue
        level = m[1].count(".") + 1
        if level == 1 and s["em"] < 1.035 * em and len(row) == 1:
            continue
        left = row[1]["bbox"][0] if len(row) > 1 else None
        last = s
        right = max(v["bbox"][2] for v in row)
        gap = None
        for nxt in rows[j + 1 :]:
            r = nxt[0]
            dy = r["y"] - last["y"]
            if (
                left
                and 0.79 * s["em"] < dy < 1.54 * s["em"]
                and abs(r["bbox"][0] - left) < 0.36 * s["em"]
                and all(bold(v) for v in nxt)
            ):
                last = r
                right = max(right, max(v["bbox"][2] for v in nxt))
                continue
            if (
                0.96 * em <= r["em"] <= 1.05 * em
                and dy < 4 * em
                and not re.match(r"^\d+(?:\.\d+)*\s*$", r["text"])
            ):
                clip = pm.Rect(col.x0, last["y"] - 0.4 * em, col.x1, r["y"])
                pix = page.get_pixmap(clip=clip, matrix=pm.Matrix(3, 3), colorspace=pm.csGRAY, annots=False)
                ink = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width).min(1) < 220
                occupied = np.flatnonzero(ink)
                if len(occupied) > 1:
                    gap = (np.diff(occupied).max() - 1) / 3
            break
        yield m[1], level, col.x1 - right, gap


def columns(p, doc):
    if not p.text_frame:
        return []
    width, height = p.text_frame
    x = (p.page_width - width) / 2
    y = (p.page_height - height) / 2
    # Recover the printed text origin. Page boxes can include asymmetric crop margins,
    # and the parser's height can exclude a sparse footnote band.
    starts = [[], []]
    bottoms = []
    for j in range(1, min(6, prose_end_page(p))):
        for block in doc[j].get_text("dict", flags=pm.TEXTFLAGS_DICT & ~pm.TEXT_PRESERVE_IMAGES)["blocks"]:
            for line in block.get("lines", []):
                if not any(s.get("alpha") != 0 for s in line["spans"]):
                    continue
                a, _, u, bottom = line["bbox"]
                frac = (u - a) / width
                if 0.35 < frac < 0.51 if p.is_two_col else 0.7 < frac < 1.04:
                    k = int(a > p.page_width / 2)
                    if abs(a - (x if not k else p.page_width / 2)) < 35:
                        starts[k].append(a)
                        if bottom < p.page_height - 25:
                            bottoms.append(bottom)
    left = mode(round(v, 2) for v in starts[0]) if starts[0] else x
    floor = max(y + height, max(bottoms, default=0))
    if not p.is_two_col:
        return [pm.Rect(left, y, left + width, floor)]
    right = mode(round(v, 2) for v in starts[1]) if starts[1] else left + width / 2 + 8
    return [pm.Rect(left, y, 2 * left + width - right, floor), pm.Rect(right, y, left + width, floor)]


def pixel_rules(page, col):
    """Recover left-aligned glyph separators when no vector rule was emitted."""
    b = pm.Rect(col.x0 - 6, col.y0 + 0.56 * col.height, col.x1 + 6, col.y1 + 10)
    pix = page.get_pixmap(clip=b, matrix=pm.Matrix(3, 3), colorspace=pm.csGRAY, annots=False)
    mask = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width) < 165
    for j in np.flatnonzero(mask.sum(1) >= 0.064 * col.width * 3):
        for x, u in np.flatnonzero(np.diff(np.r_[False, mask[j], False])).reshape(-1, 2):
            if u - x >= 0.064 * col.width * 3 and x < 34:
                yield (pix.x + x) / 3, (pix.y + j) / 3, (pix.x + u) / 3, 1 / 3
