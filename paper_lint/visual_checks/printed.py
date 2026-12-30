"""Additional printed comparisons, independent of the original visual reference."""

import re
from collections import defaultdict
from colorsys import rgb_to_hsv
from itertools import combinations, groupby, pairwise
from statistics import median

import numpy as np
import pymupdf as pm

from ..layout import prose_end_page, prefix
from ..pdf_parser import is_bold_span, is_mono_span
from .axes import cx, cy, native, supported
from .figures import palette
from .geometry import _MATH_FONT, bands, columns, inside, painted, rules, text
from .proof import collisions, isolate, links, signatures


def envelope(boxes):
    result = pm.Rect()
    for b in boxes:
        result |= pm.Rect(b)
    return result


def band_fill(page, box, left, right):
    clip = pm.Rect(left, round(box.y0, 2) + 2, right, round(box.y1, 2) - 2) & page.rect
    if clip.height < 4 or clip.width < 10:
        return
    pix = page.get_pixmap(matrix=pm.Matrix(1.5, 1.5), clip=clip, colorspace=pm.csGRAY, annots=False)
    gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    # Broad pale bands should not define the outermost ink of narrow tables.
    threshold = np.where((gray < 225).mean(axis=1) > .8, 200, 225)
    x = np.flatnonzero((gray < threshold[:, None]).any(axis=0))
    if len(x):
        return round(float(x[-1] - x[0] + 1) / (1.5 * round(right - left, 2)), 4)


def wide(box, cap, cols):
    if len(cols) != 2:
        return False
    a, b = cols
    if cap.width > a.width + 12 or cap.x0 < a.x1 - 4 and cap.x1 > b.x0 + 4:
        return True
    if not (box.x0 < a.x1 - 4 and box.x1 > b.x0 + 4):
        return False
    return box.width >= 1.18 * a.width or abs(cx(box) - (a.x0 + b.x1) / 2) < min(
        abs(cx(box) - cx(c)) for c in cols
    )


def steps(sw):
    lab, rgb = sw
    hue = [360 * rgb_to_hsv(*c)[0] for c in rgb]
    best = 0
    for center in hue:
        chosen = []
        for light, h in sorted(zip(lab[:, 0], hue)):
            if abs((h - center + 180) % 360 - 180) <= 15 and (not chosen or light - chosen[-1] >= 8):
                chosen.append(light)
        best = max(best, len(chosen))
    return best


def projection(mask, x, y, b):
    l, t, r, u = [round(v * 6) for v in b]
    l = max(0, l - x)
    t = max(0, t - y)
    crop = mask[t : max(t, u - y), l : max(l, r - x)]
    a = np.flatnonzero(crop.sum(axis=0) >= 3)
    c = np.flatnonzero(crop.sum(axis=1) >= 3)
    if len(a) and len(c):
        return pm.Rect(
            (x + l + a[0]) / 6, (y + t + c[0]) / 6, (x + l + a[-1] + 1) / 6, (y + t + c[-1] + 1) / 6
        )


def rails(page, frames, scales, ss):
    rotated = {tuple(s["line"]) for s in ss if abs(s["direction"][1]) > 0.995}
    for frame in frames:
        ticks = scales[tuple(frame)]["L"]
        if len(ticks) < 2:
            continue
        em = median(pm.Rect(t).height for t in ticks)
        group = envelope(ticks)
        if (
            em < 1.5
            or group.x1 > frame.x0 + 0.23 * em
            or group.x0 < frame.x0 - 7 * em
            or group.height < 1.5 * em
        ):
            continue
        labels = [
            b
            for v in rotated
            if -0.32 * em <= group.x0 - (b := pm.Rect(v)).x1 <= 1.35 * em
            and abs(cy(b) - cy(frame)) <= 0.18 * frame.height
            and 0.38 * em <= b.width <= 2.35 * em
            and b.height >= 1.6 * em
            and min(b.y1, frame.y1) - max(b.y0, frame.y0) >= 0.75 * min(b.height, frame.height)
        ]
        if len(labels) != 1:
            continue
        label = labels[0]
        left = [
            b
            for b in frames
            if b.x1 <= label.x0 + 0.32 * em
            and min(b.y1, frame.y1) - max(b.y0, frame.y0) >= 0.60 * min(b.height, frame.height)
            and min(b.y1, label.y1) - max(b.y0, label.y0) >= 0.8 * label.height
        ]
        if not left:
            continue
        prev = max(left, key=lambda b: b.x1)
        # A second scale on the previous frame is allowed only when
        # the candidate cannot be its right-hand title.
        right = scales[tuple(prev)]["R"]
        if right and label.x0 - envelope(right).x1 <= 1.35 * em:
            continue
        clip = group | label
        clip.x0 = cx(prev)
        layers = isolate(page, clip + (-1, -1, 1, 1), 6)
        if layers is None:
            continue
        raw, delta, _, x, y = layers
        title = projection(delta > 35, x, y, label)
        scale = projection(delta > 35, x, y, group)
        if (
            not title
            or not scale
            or title.height < 0.45 * label.height
            or title.width > 0.99 * label.width + 0.45
        ):
            continue
        other = projection(raw < 220, x, y, (cx(prev), title.y0, min(label.x0, title.x0), title.y1))
        if not other or scale.x0 < title.x1 or other.x1 > title.x0:
            continue
        yield (
            title.x0 - other.x1,
            scale.x0 - title.x1,
            1 + sum(cx(b) < cx(frame) and b.y0 <= cy(frame) <= b.y1 for b in frames),
        )


def optical(page, b, ss, lines):
    if not ss:
        return
    em = median(s["em"] for s in ss)
    rows = bands([s for s in ss if 0.55 * em <= s["em"] <= 1.28 * em], 0.24 * em)
    full = sorted(
        (y, l, r, t)
        for l, y, r, t in lines
        if min(r, b.x1) - max(l, b.x0) >= 0.88 * b.width
        and abs((l + r) / 2 - cx(b)) <= 0.065 * b.width
        and b.y0 - 4 < y < b.y1 + 4
    )
    full = list(dict.fromkeys(full))
    if len(full) < 3 or len(rows) < 3:
        return
    y, l, r, t = full[1]
    n = sum(row[0]["y"] < y for row in rows)
    if not 0 < n <= min(3, len(rows) / 2):
        return
    a, c = rows[n - 1 : n + 1]
    top, bot = a[0]["y"], c[0]["y"]
    if (
        bot - top < 0.8 * em
        or not full[0][0] < top < y < bot < full[2][0]
        or any(abs(median(s["em"] for s in row) - em) > 0.03 * em for row in (a, c))
    ):
        return
    pix = page.get_pixmap(
        matrix=pm.Matrix(8, 8), colorspace=pm.csGRAY, clip=pm.Rect(l, top - 0.6 * em, r, bot), annots=False
    )
    if not pix.width or not pix.height:
        return
    mat = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    if np.any(
        ((mat < 245).mean(axis=1) > 0.8) & (abs((np.arange(pix.height) + pix.y + 0.5) / 8 - y) > t / 2 + 0.2)
    ):
        return
    mask = mat < 172
    mask[:, mask.all(axis=0)] = False
    pos = (np.flatnonzero((mask.sum(axis=1) > 1) & (mask.mean(axis=1) < 0.8)) + pix.y + 0.5) / 8
    above = pos[pos < y - t / 2 - 0.2]
    below = pos[pos > y + t / 2 + 0.2]
    if len(above) and len(below):
        return t / (below.min() - above.max() - 0.125)


def style(s):
    if (
        _MATH_FONT.search(s["font"])
        or (re.search("cmbx", s["font"], re.I) and not re.search("[a-z]", s.get("text", "")))
        or re.search("cmbsy|cmssbx|cmti|symbol|stix|msbm", s["font"], re.IGNORECASE)
        or s["flags"] & 1
    ):
        return 0
    return (
        int(is_bold_span(s) or "cmbx" in s["font"].lower())
        | (s["flags"] & 2)
        | (4 if is_mono_span(s) else 0)
        | (8 if "smallcap" in s["font"].lower() else 0)
    )


def emphasis(ss, col, em, body, links0):
    for row in bands([s for s in ss if inside(s, col) and 0.67 * em <= s["em"] <= 1.29 * em], 0.13 * em):
        if not 0.82 * em <= median(s["em"] for s in row) <= 1.18 * em:
            continue
        ordered = sorted(row, key=lambda s: s["bbox"][0])
        line = "".join(s["text"] for s in ordered)
        norm = re.sub(r"\W", "", line)
        if len(norm) < 6 or "@" in line:
            continue
        # A trailing math symbol does not turn a numbered heading into prose.
        if re.match(r"^\d", line) and all(is_bold_span(s) or _MATH_FONT.search(s["font"]) for s in row):
            continue
        last = 0
        end = 0.0
        for j, s in enumerate(ordered):
            a, _, b, _ = s["bbox"]
            kind = style(s)
            if not kind or any(inside(s, l["from"]) for l in links0):
                last = 0
                continue
            if last != kind or a > end + 0.73 * em:
                start = a
                phrase = []
                skip = j == 0 and bool(kind & 1) and abs(a - col.x0) < 1.5 * em
            last, end = kind, b
            phrase.append(s["text"].strip())
            words = " ".join(phrase)
            # A math subscript can be on a separate baseline. Match the
            # actual emphasized words instead of requiring the whole line.
            token = re.sub(r"\W", "", words)
            if (
                not skip
                and re.search("[A-Za-z]{2,}", words)
                and (norm in body or (len(token) >= 5 and token in body))
            ):
                yield (end - start) / col.width, words


def mixed(items, spans, em):
    for (a, kind), (b, k) in combinations(sorted(items, key=lambda v: v[0].y0), 2):
        if kind == k or not -1 <= b.y0 - a.y1 <= 3 * 1.23 * em:
            continue
        l, r = max(a.x0, b.x0), min(a.x1, b.x1)
        if r - l <= 0.5 * min(a.width, b.width):
            continue
        if not any(a.y1 < s["y"] < b.y0 and l < cx(s["bbox"]) < r for s in spans):
            return True
    return False


def caption_rows(ss, cap, em, others, slot=None):
    """Follow the caption baseline across split math blocks, even at body size."""
    seed = [s for s in ss if inside(s, cap) and 0.6 * em <= s["em"] <= 1.25 * em and s["direction"][0] > 0.98]
    if not seed:
        return []
    size = median(s["em"] for s in seed for _ in range(min(len(s["text"]), 150)))
    # A seed may be only the prefix of the first line. Use the physical
    # column for the remaining words, never a neighboring caption.
    left = cap.x0 - 0.5 * em
    right = max(cap.x1, slot.x1 if slot else cap.x1) + 0.65 * em
    pool = [
        s
        for s in ss
        if left <= s["bbox"][0]
        and s["bbox"][2] <= right
        and cap.y0 <= cy(s["bbox"]) <= cap.y1 + 20 * em
        and 0.8 * size <= s["em"] <= 1.22 * size
        and s["direction"][0] > 0.98
    ]
    rows = []
    steps = []
    for row in bands(pool, 0.22 * size):
        if not rows and not any(inside(s, cap) and re.search("[A-Za-z]{2}", s["text"]) for s in row):
            continue
        box = envelope(s["bbox"] for s in row)
        # Isolated superscripts, radicals and matrix elements are not lines.
        if not any(re.search("[a-zA-Z]{2}", s["text"]) for s in row) and box.width < 4 * size:
            continue
        if rows:
            prev = envelope(s["bbox"] for s in rows[-1])
            dy = median(s["y"] for s in row) - median(s["y"] for s in rows[-1])
            if dy < 0.72 * size:
                continue
            if dy > 1.55 * size:
                math_gap = any(_MATH_FONT.search(s["font"]) and prev.y0 < s["y"] < box.y1 for s in pool)
                if not math_gap or dy > 2.05 * size or prev.width < 0.9 * cap.width:
                    break
            # Small caps split a word into many alternating sizes. A normal
            # prose span inside the seed confirms that this is still its line.
            anchored = any(
                inside(s, cap) and abs(s["em"] - size) <= 0.085 * size and re.search("[A-Za-z]{2}", s["text"])
                for s in row
            )
            if not anchored and abs(median(s["em"] for s in row) - size) > 0.085 * size:
                break
            if abs(box.x0 - cap.x0) > 1.22 * em or prev.width < 0.61 * cap.width:
                break
            if any(box.intersects(c.bbox) for c in others):
                break
            # Inline scripts can bridge a gap between two main-baseline fragments.
            if any(
                v["bbox"][0] - u["bbox"][2] > 2.1 * size
                and not any(
                    u["bbox"][2] <= cx(t["bbox"]) <= v["bbox"][0] and abs(t["y"] - u["y"]) < 0.7 * size
                    for t in ss
                )
                for u, v in pairwise(row)
            ):
                break
            if (
                steps
                and dy > median(steps) + 0.18 * size
                and (prev.x1 < right - 2 * size or is_bold_span(row[0]))
            ):
                break
            if dy <= 1.5 * size:
                steps.append(dy)
        elif abs(box.y0 - cap.y0) > 0.8 * size:
            return []
        rows.append(row)
    if rows:
        # Tall delimiters may have their own baseline above the caption.
        first = envelope(s["bbox"] for s in rows[0])
        for s in pool:
            if (
                _MATH_FONT.search(s["font"])
                and s not in rows[0]
                and s["bbox"][3] - s["bbox"][1] > 1.6 * size
                and inside(s, first)
            ):
                # Computer Modern extensible delimiters hang below the
                # origin. The font ascender is empty above that point.
                if "cmex" in s["font"].lower() and s["y"] < first.y0:
                    r = pm.Rect(s["bbox"])
                    r.y0 = max(r.y0, s["y"])
                    s = dict(s, bbox=tuple(r))
                rows[0].append(s)
    return rows


def beside(box, cap):
    return (box.x1 <= cap.x0 or cap.x1 <= box.x0) and box.y0 < cap.y1 and box.y1 > cap.y0


def above_caption(cap, graphics, em):
    """Find a substantial graphic ending just above this caption's start."""
    candidates = (
        r
        for r in graphics
        if r is not None
        and min(r.width, r.height) >= 3 * em
        and 0 <= cap.y0 - r.y1 <= 2 * em
        and (r.x0 - em <= cap.x0 <= r.x1 - em or r.x0 <= cx(cap) <= r.x1)
    )
    return max(candidates, key=lambda r: r.get_area(), default=None)


def figure_box(b, cap, cols, full, others=(), spans=(), em=10, peers=(), graphics=()):
    """Limit the caption and the graphic to their own horizontal space."""
    b = pm.Rect(b)
    outer = cols[0] | cols[-1]
    slot = pm.Rect(outer)
    if len(cols) == 2 and not full:
        slot = pm.Rect(cols[int(cx(cap) > cx(slot))])
    # Prefer the caption gap: individual panels may be much narrower
    # than their figure. For staggered captions also check the drawings.
    shared = len(cols) == 1 or full
    frame = above_caption(cap, graphics, em) if shared and others else None
    for other in others:
        r = pm.Rect(other.bbox)
        neighbor = above_caption(r, graphics, em) if frame is not None else None
        if not beside(r, cap) and neighbor is not None and beside(neighbor, frame):
            if neighbor.x0 >= frame.x1:
                slot.x1 = min(slot.x1, (frame.x1 + neighbor.x0) / 2)
            else:
                slot.x0 = max(slot.x0, (neighbor.x1 + frame.x0) / 2)
        elif beside(r, cap) or (
            shared
            and (r.x0 >= cap.x1 or cap.x0 >= r.x1)
            and b.y1 <= cap.y0
            and any(
                other.kind == "figure"
                and other.num == peer.caption_num
                and peer.bbox[3] <= r.y0
                and min(peer.bbox[3], b.y1) - max(peer.bbox[1], b.y0) >= 3 * em
                for peer in peers
            )
        ):
            if r.x0 >= cap.x1:
                slot.x1 = min(slot.x1, (cap.x1 + r.x0) / 2)
            else:
                slot.x0 = max(slot.x0, (r.x1 + cap.x0) / 2)
    # A parser-confirmed side figure already has an independent region.
    if beside(b, cap):
        if slot.x0 <= cx(b) <= slot.x1:
            return b, slot
        # A neighboring plot's tick stack can be mistaken for this
        # figure. Recover the paired top only for aligned captions.
        tops = [
            o.bbox[1]
            for c in others
            for o in peers
            if c.kind == "figure"
            and c.num == o.caption_num
            and abs(c.bbox[1] - cap.y0) < em
            and o.bbox[3] <= cap.y0
            and o.bbox[1] < cap.y0 - em
        ]
        if len(tops) != 1:
            return pm.Rect(), slot
        b = pm.Rect(slot.x0, tops[0], slot.x1, cap.y0 - 1)
    if len(cols) == 1:
        # Preserve wrapfigures with a paragraph beside the graphic. A short
        # caption alone is insufficient to infer a narrow float.
        for t in spans:
            x, _, u, _ = t["bbox"]
            if (
                not b.y0 < t["y"] < cap.y1
                or len(t["text"].split()) < 5
                or t["direction"][0] < 0.98
                or t["em"] < 0.8 * em
            ):
                continue
            if u <= cap.x0 and x <= slot.x0 + 5 and u > b.x0 - 16:
                slot.x0 = max(slot.x0, (u + cap.x0) / 2)
            elif x >= cap.x1 and u >= slot.x1 - 5 and x < b.x1 + 16:
                slot.x1 = min(slot.x1, (x + cap.x1) / 2)
    if len(cols) == 2 and not full:
        b.x0 = max(b.x0, slot.x0 - 4)
        b.x1 = min(b.x1, slot.x1 + 4)
    else:
        # Keep the original outer margins for plots extending beyond
        # the text frame. Only trim an edge shared with another float or prose.
        b.x0 = min(b.x0, slot.x0 - 4) if slot.x0 == outer.x0 else slot.x0
        b.x1 = max(b.x1, slot.x1 + 4) if slot.x1 == outer.x1 else slot.x1
    return b, slot


def side_graphic(cap, slot, graphics, em):
    """Look for a drawing beside, rather than above, a multiline caption."""
    if cap.height < 2 * em:
        return
    # A clip or a painted object must span the middle of the caption and
    # lie entirely on one side. Ignore unbounded source images and page fills.
    matches = [
        r
        for r in graphics
        if r is not None
        and r.width >= 3 * em
        and r.height >= max(3 * em, 0.5 * cap.height)
        and slot.x0 - em <= r.x0
        and r.x1 <= slot.x1 + em
        and r.y0 < cy(cap) < r.y1
        and beside(r, cap)
    ]
    if not matches:
        return
    region = envelope(matches)
    if not beside(region, cap):
        return pm.Rect()
    # Include tick labels immediately outside a vector frame.
    extent = region + (-1.5 * em, -1.5 * em, 1.5 * em, 1.5 * em)
    if region.x1 <= cap.x0:
        extent.x1 = min(extent.x1, cap.x0 - 1)
    else:
        extent.x0 = max(extent.x0, cap.x1 + 1)
    extent.y1 = min(extent.y1, max(region.y1, cap.y1))
    return extent


def ink_height(rgb, pix, cols, ss, box, em):
    # A parser region can start at a preceding paragraph or equation.
    # Separate that material at a blank band only with matching text evidence.
    x0 = max(0, int(4 * cols[0].x0) - pix.x)
    x1 = int(4 * cols[-1].x1) - pix.x
    ink = np.flatnonzero((rgb[:, x0:x1].min(axis=2) < 225).sum(axis=1) >= 2)
    if not len(ink):
        return
    start = ink[0]
    for i in np.flatnonzero(np.diff(ink) > 4 * 1.45 * em):
        cutoff = (ink[i] + pix.y + 1) / 4
        if ink[-1] - ink[i + 1] < 4 * em:
            continue
        above = [s for s in ss if inside(s, box) and (start + pix.y) / 4 <= cy(s["bbox"]) <= cutoff]
        math = sum(bool(_MATH_FONT.search(s["font"])) for s in above)
        prose = sum(
            len(s["text"]) for s in above if 0.95 * em < s["em"] < 1.15 * em and s["direction"][0] > 0.98
        )
        if math >= 3 or prose > 50 or cutoff < cols[0].y0:
            start = ink[i + 1]
    if ink[-1] - start > 4 * em:
        return (ink[-1] - start + 1) / 4


def measure(p):
    samples = defaultdict(list)
    caps = [c for c in p.captions if c.zone == "main_core" and c.kind in ("figure", "table")]
    app_caps = [c for c in p.captions if c.zone == "appendix" and c.kind in ("figure", "table")]
    page_ids = defaultdict(list)
    for kind, objects in (("figure", p.figure_regions), ("table", p.tables)):
        for obj in objects:
            if obj.zone in ("main_core", "appendix"):
                page_ids[obj.page].append((obj, kind))
    reach = []
    wide_pages = set()
    extra = []
    runs = {}
    missing = set()
    mix = []
    with pm.open(p.path) as doc:
        cols = columns(p, doc)
        if not cols:
            return {}, {}, []
        width = median(c.width for c in cols)
        em = p.body_size
        for i in range(1, len(doc) + 1):
            if getattr(p, "ref_start_page", None) and p.ref_start_page < i < (p.app_start_page or len(doc)+1):
                continue
            page = doc[i - 1]
            ss = list(text(page, directions=True))
            raw = page.get_links()
            items = []
            paths = list(painted(page.get_drawings(extended=True))) if page_ids[i] else []
            lines = list(rules(paths))
            graphics = [d.get("scissor") if d["type"] == "clip" else d.get("rect") for d in paths]
            if page_ids[i]:
                graphics.extend(pm.Rect(im["bbox"]) for im in page.get_image_info())
            here = [c for c in caps if c.page == i]
            app = [c for c in app_caps if c.page == i]
            if {(c.num, c.kind) for c in here} != {(o.caption_num, k) for o, k in page_ids[i] if o.zone == "main_core"}:
                missing.add(i)
            for obj, kind in page_ids[i]:
                main = obj.zone == "main_core"
                choices = [c for c in (here if main else app) if c.num == obj.caption_num and c.kind == kind]
                b = pm.Rect(obj.bbox) & page.rect
                if len(choices) > 1:
                    choices = [min(choices, key=lambda c: max(0, c.bbox[1] - b.y1, b.y0 - c.bbox[3]))]
                if b.is_empty or not choices:
                    if main:
                        missing.add(i)
                    continue
                cap = pm.Rect(choices[0].bbox)
                spans = [s for s in ss if inside(s, b)]
                loc = prefix(obj) + f"{kind.title()} {obj.caption_num} p.{i}"
                if main:
                    items.append((b | cap, kind))
                full = wide(b, cap, cols)
                if main and full and 2 <= i <= 7:
                    wide_pages.add(i)
                if kind == "table":
                    if full and spans:
                        fill = band_fill(page, b, cols[0].x0, cols[-1].x1)
                        if fill is not None:
                            samples["TB.narrow_fill"].append((fill, loc))
                    seam = optical(page, b, spans, lines) if main else None
                    if seam is not None:
                        samples["seam.optical"].append((seam, loc))
                    continue
                others = [c for c in (here if main else app) if c not in choices]
                b, slot = figure_box(
                    b, cap, cols, full, others, ss, em, [v for v, k in page_ids[i] if k == "figure" and v.zone == obj.zone], graphics
                )
                for other in others:
                    if b.intersects(other.bbox) and other.bbox[3] < cy(b):
                        b.y0 = max(b.y0, other.bbox[3])
                # Neighboring tick labels can inflate the seed rectangle.
                if slot.x1 < cols[-1].x1 - 1 and cap.x1 > slot.x1 + em:
                    cap.x1 = slot.x1
                rows = caption_rows(ss, cap, em, others, slot)
                if rows:
                    length = sum(envelope(s["bbox"] for s in row).width for row in rows)
                    if main:
                        reach.append((length / width, loc, obj.caption_num))
                    cap = envelope(s["bbox"] for row in rows for s in row)
                    if not beside(b, cap):
                        side = None
                        if above_caption(cap, graphics, em) is None:
                            side = side_graphic(cap, slot, graphics, em)
                        if side is not None:
                            b = side
                        else:
                            b.y1 = min(b.y1, cap.y0 - 1)
                b &= page.rect
                if b.is_empty:
                    continue
                spans = [s for s in ss if inside(s, b)]
                if main:
                    items[-1] = (b | cap, kind)
                elif not any(abs(s["direction"][1]) > .995 for s in spans):
                    continue
                pix = page.get_pixmap(matrix=pm.Matrix(4, 4), clip=b, annots=False)
                rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
                # Measure the actual ink height inside the column, excluding
                # blank parser padding above and below the figure.
                height = ink_height(rgb, pix, cols, spans, b, em)
                if main and rows and height:
                    samples["cap.figure_height"].append((cap.height / height, loc))
                sw = palette(rgb, 4, with_rgb=True)
                if main and sw:
                    samples["sw.pale_steps"].append((steps(sw), loc))
                if any(abs(s["direction"][1]) > 0.995 for s in spans):
                    scales = {}
                    selected = [
                        d
                        for d in paths
                        if (r := d.get("scissor") if d["type"] == "clip" else d.get("rect")) is not None
                        and b.x0 <= cx(r) <= b.x1
                        and b.y0 <= cy(r) <= b.y1
                    ]
                    frames = [
                        r
                        for r, _, _ in native(b, selected, spans, scales_out=scales)
                        if supported(rgb, (pix.x, pix.y), 4, r)
                    ]
                    for gap, own, j in rails(page, frames, scales, spans):
                        samples["rail.foreign"].append(
                            (
                                gap,
                                f"{loc} · panel {j} from left · {gap:.2f} pt to neighbor vs {own:.2f} pt to ticks",
                            )
                        )
            masks = [b for b, _ in items] + [pm.Rect(c.bbox) for c in here]
            spot_masks = masks + [pm.Rect(b) for b in getattr(p, "reference_boxes", {}).get(i, [])]
            spot_masks.extend(pm.Rect(o.bbox) for o, _ in page_ids[i] if o.zone == "appendix")
            spot_masks.extend(pm.Rect(c.bbox) for c in app)
            runs[i] = signatures(ss, cols, spot_masks)
            extra.extend(links(page, ss, cols, spot_masks, em, raw))
            if i > prose_end_page(p):
                continue
            visible = [s for s in ss if not any(inside(s, m) for m in masks)]
            if i <= 8:
                mix.append(mixed(items, visible, em))
            body = " ".join(
                re.sub(r"\W", "", q.text)
                for q in p.paragraphs
                if q.zone == "main_core" and q.page_start <= i <= q.page_end
            )
            for col in cols:
                for share, phrase in emphasis(visible, col, em, body, raw):
                    samples["inline.weight"].append((share, f"p.{i} · {phrase}"))
        result = collisions(doc, runs)
        if result:
            samples["review.collision"].append(result)
    if extra:
        bad = [s for s in extra if s]
        samples["route.third"].append(
            (len(bad), f"{len(bad)}/{len(extra)} wraps · " + (", ".join(bad) or "No extra regions"))
        )
    if (
        len(reach) >= 2
        and len(reach) == sum(c.kind == "figure" for c in caps)
        and {str(t[2]) for t in reach} == set(map(str, range(1, len(reach) + 1)))
    ):
        widths = [v for v, _, _ in reach]
        if min(widths) > 0:
            samples["fit.f_scatter"].append(
                (np.std(widths) / np.mean(widths), ", ".join(f"{loc} {v:.2f} columns" for v, loc, _ in reach))
            )
            samples["fit.f_short"].extend((v, loc) for v, loc, _ in reach)
    if len(cols) == 2 and prose_end_page(p) >= 7 and not missing.intersection(range(2, 8)):
        samples["seq.wide"].append(
            (len(wide_pages), ", ".join(f"p.{i}" for i in sorted(wide_pages)) or "No wide floats on pp.2–7")
        )
    if mix and not missing.intersection(range(1, 9)) and {c.kind for c in caps} == {"figure", "table"}:
        longest = max((len(list(g)) for hit, g in groupby(mix) if hit), default=0)
        samples["place.mix_run"].append(
            (
                longest,
                ", ".join(f"p.{i}" for i, hit in enumerate(mix, 1) if hit) or "No adjacent figure and table",
            )
        )
    values, where = {}, {}
    for k, obs in samples.items():
        val, site = (min if k in {"TB.narrow_fill", "rail.foreign", "fit.f_short"} else max)(obs)
        if k in ("TB.narrow_fill", "rail.foreign"):
            site = ", ".join(s + (f" {v:.2%}" if k == "TB.narrow_fill" else "") for v, s in sorted(obs))
        values[k] = round(float(val), 7)
        where[k] = site
    return values, where, []


LOW = {"TB.narrow_fill", "rail.foreign", "inline.weight", "fit.f_scatter", "cap.figure_height", "fit.f_short"}
