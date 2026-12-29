"""Local, optional editing pointers from native PDF paint and text evidence."""

import re
from collections import Counter, defaultdict
from itertools import combinations, pairwise

import numpy as np
import pymupdf as pm
from skimage.color import deltaE_ciede2000, rgb2lab

from .visual_checks.axes import cx, cy
from .visual_checks.geometry import bands, painted
from .visual_checks.proof import Replay, pixels


def _spans(page, box):
    for block in page.get_text("dict", flags=0, clip=box)["blocks"]:
        for line in block.get("lines", []):
            if line["dir"][0] < 0.999:
                continue
            for span in line["spans"]:
                if span["size"] >= 1 and span.get("alpha", 255) and span["text"].strip():
                    yield dict(span, text=span["text"].strip(), y=span["origin"][1])


def _shape(d):
    kinds = "".join(i[0] for i in d["items"])
    if kinds == "re":
        return "box"
    if kinds and set(kinds) == {"c"}:
        return "round"
    if kinds == "lll":
        ys = sorted(v[1].y for v in d["items"])
        return "up" if ys[1] == ys[2] else "down" if ys[0] == ys[1] else ""
    if kinds == "llll":
        return "diamond" if len({v[1].y for v in d["items"]}) == 3 else "box"
    return ""


def _legend(paths, spans, *, grayscale=False):
    # Pair a horizontal label with its immediate left swatch or short line.
    samples = []
    for d in paths:
        r = d["rect"]
        line = r.height < 0.1 and d["color"]
        color = d["color"] if line else d["fill"]
        if not color or (max(color) == min(color)) != grayscale:
            continue
        if grayscale and (line or max(color) == 1 or not _shape(d) or d["fill_opacity"] != 1):
            continue
        if 0 < r.width <= 60 and r.height <= 18:
            samples.append((d, color, d["stroke_opacity"] if line else d["fill_opacity"]))
    entries = []
    for s in spans:
        name, em = s["text"], s["size"]
        if not re.search("[A-Za-z]{2}", name) or "�" in name:
            continue
        matches = []
        for d, color, alpha in samples:
            r = d["rect"]
            gap = (s["bbox"][0] - r.x1) / em
            if not (0.02 <= gap <= 1.6 and 0.2 <= r.width / em <= 4.25 and r.height <= 1.38 * em):
                continue
            if abs(cy(r) - s["y"] + 0.31 * em) < 0.22 * em:
                matches.append((gap, d, color, alpha))
        if matches:
            _, d, color, alpha = min(matches, key=lambda item: item[0])
            shape = {
                _shape(o)
                for _, o, c, _ in matches
                if c == color and abs(cx(d["rect"]) - cx(o["rect"])) < 0.15 * em
            } - {""}
            entries.append((s, d, color, alpha, next(iter(shape)) if len(shape) == 1 else ""))
    return entries


def _canonical(label, tables):
    """A short alias needs one unambiguous table row as a witness."""
    raw = label.lower().replace("−", "-").replace("–", "-")
    if len(raw) >= 4:
        pattern = re.compile(r"(?:^|[ -])" + re.escape(raw) + r"(?:$|[ -])")
        hits = {s for s in tables if pattern.search(s)}
        if len(hits) == 1:
            raw = hits.pop()
    return "".join(raw.split())


def _series(keys, tables):
    names = defaultdict(set)
    for s, _, rgb, alpha, shape in keys:
        names[_canonical(s["text"], tables)].add((s["text"], rgb, alpha, shape))
    return {k: next(iter(v)) for k, v in names.items() if len(v) == 1}


def _swaps(a, b, *, shapes_only=False):
    """Compare both raw and white-backed colours in Lab and CIEDE2000."""
    for x, y in combinations(sorted(a.keys() & b.keys()), 2):
        old, new = (a[x], a[y]), (b[x], b[y])
        original, changed = [tuple(v[3] for v in pair) for pair in (old, new)]
        swapped = all(original) and original[0] != original[1] and original == changed[::-1]
        if shapes_only or any(p[1] == q[1] for p, q in (old, new)):
            if swapped:
                yield f"{old[0][0]} → {new[0][0]}, {old[1][0]} → {new[1][0]} (marker shapes exchanged)"
            continue
        rgb = np.array([v[1] for v in old + new])
        if np.array_equal(rgb[:2], rgb[2:]) and not swapped:
            continue
        opacity = np.array([v[2] for v in old + new])[:, None]
        lab = rgb2lab(np.stack([rgb, 1 - (1 - rgb) * opacity]))
        left, right = lab[:, :2, None], lab[:, None, 2:]

        def gain(dist):
            return (dist[:, 0, 0] + dist[:, 1, 1] - dist[:, 0, 1] - dist[:, 1, 0]) / 2

        de = gain(deltaE_ciede2000(left, right))
        if np.all(de > 1e-8) and np.all(gain(np.linalg.norm(left - right, axis=-1)) > 1e-8):
            reason = f"crossed colours closer by {de[0]:.2f} ΔE00"
        elif swapped:
            reason = "marker shapes exchanged"
        else:
            continue
        yield f"{old[0][0]} → {new[0][0]}, {old[1][0]} → {new[1][0]} ({reason})"


class _Proof(Replay):
    """Suppress paint operations by index, preserving all clip and group events."""

    def __init__(self, box, scale, skip):
        super().__init__(box, scale, False, [])
        # Replay the whole sequence to retain page-wide indices even for a tight crop.
        self.clip = pm.JM_rect_from_py(pm.INFINITE_RECT())
        self.log = []
        self.skip = skip

    def event(self, name, *args):
        if name.startswith(("fill_", "stroke_")) or name == "ignore_text":
            self.log.append(name.replace("_", "-"))
            if len(self.log) - 1 in self.skip:
                return
        return super().event(name, *args)


def _proof(dl, box, log, masks, scale=4, *, require_hidden=False):
    if not box.is_valid or box.is_empty or max(box.width, box.height) * scale > 4096:
        return
    original = dl.get_pixmap(matrix=pm.Matrix(scale, scale), clip=box)
    views = []
    for skip in [set(), *masks]:
        try:
            replay = _Proof(box, scale, skip)
            view = replay.render(dl)
        except (AttributeError, TypeError, RuntimeError):
            return
        if replay.log != log or (not views and not np.array_equal(view, pixels(original))):
            return
        if require_hidden and len(views) == 1 and not np.array_equal(views[0], view):
            return
        views.append(view)
    return views, original.x, original.y


def _borders(page, paths, spans, log):
    # Restrict to framed, opaque, coloured boxes and annular sectors. Compare
    # actual glyph ink and the painted border separately against a textless page.
    frames = []
    for d in paths:
        r = d["rect"]
        if d["type"] != "fs" or d["fill_opacity"] != 1 or min(r.width, r.height) < 6:
            continue
        kinds = "".join(v[0] for v in d["items"])
        if max(d["fill"]) == min(d["fill"]) or not re.fullmatch("re|c+lc+l", kinds):
            continue
        if log[d["seqno"] : d["seqno"] + 2] == ["fill-path", "stroke-path"]:
            frames.append(d)
    if not frames or len(frames) > 150:
        return
    # Bars underneath translucent legend panels do not frame the legend text.
    overlays = [d["rect"] for d in paths if d["fill"] and d["fill_opacity"] < 1]
    labels = [
        s
        for s in spans
        if re.search(r"[a-zA-Z]{2}|\d%", s["text"])
        and any((cx(s["bbox"]), cy(s["bbox"])) in d["rect"] for d in frames)
        and not any((cx(s["bbox"]), cy(s["bbox"])) in r for r in overlays)
    ]
    if not labels:
        return
    scale = 6
    clip = pm.Rect(labels[0]["bbox"])
    for s in labels:
        clip |= pm.Rect(s["bbox"])
    text = {i for i, kind in enumerate(log) if kind in ("fill-text", "stroke-text")}
    strokes = {d["seqno"] + 1 for d in frames}
    result = _proof(page.get_displaylist(annots=False), clip, log, [text, text | strokes], scale)
    if not result:
        return
    (a, b, c), x, y = result
    for s in labels:
        r = pm.Rect(s["bbox"])
        r.y0 = max(r.y0, s["y"] - 0.8 * s["size"])
        r.y1 = min(r.y1, s["y"] + 0.2 * s["size"])
        if any(
            r.intersects(other["bbox"]) and abs(other["y"] - s["y"]) < s["size"]
            for other in spans
            if other is not s
        ):
            continue
        l, t, right, bottom = (r * pm.Matrix(scale, scale)).irect
        sl = np.s_[t - y : bottom - y, l - x : right - x]
        ink = np.any(a[sl] != b[sl], axis=2)
        border = np.any(c[sl] != b[sl], axis=2)
        if (ink & border).any() and (ink & ~border).any():
            yield s["text"]


def _events(d):
    return set(range(d["seqno"], d["seqno"] + len(d["type"])))


def _hidden(dl, box, log, item, cover):
    result = _proof(dl, box + (-2, -2, 2, 2), log, [item, cover, item | cover], require_hidden=True)
    if result:
        (_, _, lifted, neither), _, _ = result
        return not np.array_equal(lifted, neither)


def _covered(page, paths, keys, log, events, region):
    # Require a repeated series glyph with a matching legend colour. Never
    # treat arbitrary intersections between nearby diagram nodes as lost data.
    plates, markers = [], []
    colors = {key[2] for key in keys}
    for d in paths:
        r = d["rect"]
        if not d["fill"] or not d["fill_opacity"] or d["type"] not in ("f", "fs"):
            continue
        if d["fill_opacity"] == 1 and min(d["fill"]) == 1 and r.get_area() < region.get_area() / 2:
            if (
                sum(
                    0 < sym["seqno"] - d["seqno"] <= 40
                    and (cx(s["bbox"]), cy(s["bbox"])) in r
                    and sym["rect"] in r
                    for s, sym, *_ in keys
                )
                >= 2
            ):
                plates.append(d)
        elif (
            d["fill_opacity"] == 1
            and d["fill"] in colors
            and 0.4 <= min(r.width, r.height)
            and max(r.width, r.height) <= min(16, 2 * min(r.width, r.height))
        ):
            markers.append(d)
    if len(markers) > 300 or (not plates and len(markers) < 4):
        return
    candidates = []
    for s in page.get_texttrace() if plates else []:
        r = pm.Rect(s["bbox"])
        if r not in region or not 1 <= len(s["chars"]) <= 12 or s["type"] != 0:
            continue
        name = "".join(chr(c[0]) for c in s["chars"] if 0 <= c[0] <= 0x10FFFF)
        if s["seqno"] >= len(events) or not r.intersects(events[s["seqno"]][1]):
            continue
        if re.fullmatch(r"[−+-]?\d+(?:\.\d+)?%?", name) and log[s["seqno"] : s["seqno"] + 1] == ["fill-text"]:
            candidates.append((r, {s["seqno"]}, name, []))
    counts = Counter(d["fill"] for d in markers)
    for d in markers:
        if counts[d["fill"]] >= 2 and not any(
            d["seqno"] > p["seqno"] and d["rect"] in p["rect"] for p in plates
        ):
            names = {s["text"] for s, _, color, *_ in keys if color == d["fill"]}
            name = (
                names.pop() if len(names) == 1 else "#" + "".join(f"{round(c * 255):02x}" for c in d["fill"])
            )
            covers = [
                p
                for p in markers
                if p["fill"] != d["fill"]
                and p["seqno"] > d["seqno"]
                and (cx(d["rect"]), cy(d["rect"])) in p["rect"]
            ]
            candidates.append((d["rect"], _events(d), f"{name} marker", covers))
    # A cluster can hide a marker jointly. Remove all later markers covering
    # its centre together. Give legend tests precedence on crowded plots.
    trials = []
    for r, item, label, covers in candidates:
        for p in plates:
            if p["seqno"] > max(item) and r.intersects(p["rect"]):
                trials.append((r, item, label, _events(p), "legend"))
        if covers:
            trials.append((r, item, label, set.union(*map(_events, covers)), "later markers"))
    if not trials:
        return
    dl = page.get_displaylist(annots=False)
    trials.sort(key=lambda entry: entry[-1] != "legend")
    for r, item, label, cover, by in trials[:16]:
        if _hidden(dl, r, log, item, cover):
            yield f"{label} at ({cx(r):.1f}, {cy(r):.1f}) pt under {by}"


def _reflow(page, box):
    """Suggest an alternative break only for a lone word on a second line."""
    rows = bands(list(_spans(page, box)), 1.5)
    for i, row in enumerate(rows[1:], 1):
        if len(row) != 1 or len(rows[i - 1]) < 2 or (i + 1 < len(rows) and len(rows[i + 1]) == 1):
            continue
        a, b = rows[i - 1][-1], row[0]
        em = a["size"]
        if (
            abs(a["bbox"][0] - b["bbox"][0]) > em * 0.18
            or a["font"] != b["font"]
            or abs(b["size"] / em - 1) > 0.06
            or not 0.8 < (b["y"] - a["y"]) / em < 1.6
        ):
            continue
        words = a["text"].split()
        if len(words) < 3 or a["text"].endswith("-") or not re.fullmatch(r"[a-z]+[.,]?", b["text"]):
            continue
        native = page.get_text("words", clip=a["bbox"])
        if [w[4] for w in native] != words:
            continue
        # Use measured word advances, preserving the font and line count.
        gap = np.median([v[0] - u[2] for u, v in pairwise(native)])
        first, last = pm.Rect(a["bbox"]).width, pm.Rect(b["bbox"]).width
        choices = []
        for k in range(2, len(words)):
            left = native[k - 1][2] - native[0][0]
            right = native[-1][2] - native[k][0] + gap + last
            if max(left, right) <= first and abs(right - left) < first - last:
                choices.append((abs(right - left), k))
        if choices:
            _, k = min(choices)
            yield f"{' '.join(words[:k])} / {' '.join(words[k:])} {b['text']}"


def craft_checks(parsed):
    from .checks import IMPROVE, check

    hits = defaultdict(list)
    figures = []
    monochrome = []
    labels = {
        s.lower().replace("−", "-").replace("–", "-")
        for t in parsed.tables
        if t.zone == "main_core"
        for s in t.row_labels
    }
    with pm.open(parsed.path) as doc:
        for fig in parsed.figure_regions:
            page, box = doc[fig.page - 1], pm.Rect(fig.bbox)
            loc = f"Fig. {fig.caption_num}, p.{fig.page}"
            spans = list(_spans(page, box))
            if not spans or len(spans) > 500:
                continue
            events = page.get_bboxlog()
            if len(events) > 10000:
                continue
            # Empty paths are dropped by the renderer and drawing iterator.
            events = [(kind, rect) for kind, rect in events if pm.Rect(rect).is_valid]
            log = [kind for kind, _ in events]
            paths = []
            for d in painted(page.get_drawings()):
                if d["rect"] not in box:
                    continue
                # Sequence numbers can drift in PDFs with unpainted paths.
                # Use fills only when the actual operation and bounds agree.
                i = d["seqno"]
                if d["fill"] and (i >= len(events) or events[i] != ("fill-path", tuple(d["rect"]))):
                    continue
                paths.append(d)
            # Keep neutral symbols separate from colour matching and occlusion.
            neutral = _legend(paths, spans, grayscale=True)
            if 2 <= len(neutral) <= 80:
                monochrome.append((loc, _series(neutral, labels)))
            keys = _legend(paths, spans)
            if 2 <= len(keys) <= 80:
                figures.append((loc, _series(keys, labels)))
                for item in _covered(page, paths, keys, log, events, box):
                    hits["FG.covered"].append(f"{loc} {item}")
            for item in _borders(page, paths, spans, log):
                hits["FG.border"].append(f"{loc} “{item}”")
        for group in (figures, monochrome):
            for (loc, left), (other, right) in combinations(group, 2):
                for item in _swaps(left, right, shapes_only=group is monochrome):
                    hits["FG.legend_swap"].append(f"{loc} → {other} {item}")
        for t in parsed.tables:
            for item in _reflow(doc[t.page - 1], t.bbox):
                hits["TB.reflow"].append(f"Table {t.caption_num}, p.{t.page} try “{item}”")
    rules = {
        "FG.legend_swap": (
            "Series identities across figures",
            "Following a symbol can lead to a different series.",
            "Two names exchange markers or cross-match more closely in both colour spaces.",
            "If the series are the same, keep each colour and marker attached to its name.",
        ),
        "FG.covered": (
            "Hidden data in plots",
            "A plotted value may disappear in print.",
            "At 288 dpi removing the item changes no pixels until the covering paint is lifted.",
            (
                "Check the indicated page coordinates. Move the legend or offset coincident points "
                "perpendicular to the value axis and recheck the other series."
            ),
        ),
        "FG.border": (
            "Labels on shaded borders",
            "A border runs through the printed label.",
            "Pixels affected by label ink also change when the frame stroke is removed.",
            "Move the label inside its region or reflow it at the same size.",
        ),
        "TB.reflow": (
            "Table cell line breaks",
            "One word occupies a second line in the last column.",
            "One aligned word follows a multi-word cell in the same font.",
            "Try an earlier break within the existing two lines and column width.",
        ),
    }
    results = []
    for key, items in hits.items():
        items = list(dict.fromkeys(items))
        title, why, criterion, advice = rules[key]
        result = check(key, title, IMPROVE, str(len(items)), why, " · ".join(items), criterion)
        results.append(dict(result, suggestion=advice))
    return results
