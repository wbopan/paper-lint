"""Physical PDF proof checks. Never follow a link or rewrite the input PDF."""

import math
import re
from collections import defaultdict
from itertools import pairwise

import numpy as np
import pymupdf as pm

from .axes import cx, cy

mu = pm.mupdf


class Replay(mu.FzDevice2):
    """Forward display list events, optionally suppressing selected text paints."""

    events = (
        "fill_path",
        "stroke_path",
        "clip_path",
        "clip_stroke_path",
        "fill_text",
        "stroke_text",
        "clip_text",
        "clip_stroke_text",
        "ignore_text",
        "fill_shade",
        "fill_image",
        "fill_image_mask",
        "clip_image_mask",
        "pop_clip",
        "begin_mask",
        "end_mask",
        "begin_group",
        "end_group",
        "begin_tile",
        "end_tile",
        "render_flags",
        "set_default_colorspaces",
        "begin_layer",
        "end_layer",
    )

    def __init__(self, box, zoom, gray, omit):
        super().__init__()
        self.omit = omit
        self.dropped = set()
        for name in self.events:
            getattr(self, "use_virtual_" + name)()
        self.clip = pm.JM_rect_from_py(box)
        mat = pm.JM_matrix_from_py(pm.Matrix(zoom, zoom))
        rect = mu.fz_round_rect(mu.fz_transform_rect(self.clip, mat))
        cs = mu.fz_device_gray() if gray else mu.fz_device_rgb()
        self.pix = mu.fz_new_pixmap_with_bbox(cs, rect, mu.FzSeparations(), 0)
        mu.fz_clear_pixmap_with_value(self.pix, 255)
        self.draw = mu.fz_new_draw_device_with_bbox(mat, self.pix, rect)

    def matches(self, name, args):
        if self.omit is None:
            return True
        if not self.omit:
            return False
        run = args[0]
        if not run.head or run.head.next or run.head.len > 4:
            return False
        matrix = args[1 if name == "fill_text" else 2]
        span = mu.FzTextSpan(run.head)
        q = mu.fz_concat(span.trm(), mu.FzMatrix(matrix))
        box = mu.ll_fz_bound_text(run, None, matrix)
        for j, s in enumerate(self.omit):
            if (
                j in self.dropped
                or len(s["text"]) != run.head.len
                or s["font"] != pm.JM_font_name(span.font())
            ):
                continue
            if abs(math.hypot(q.a, q.b) - s["size"]) > 0.03 or abs(q.b) > 0.1:
                continue
            if (
                abs(cx(s["bbox"]) - (box.x0 + box.x1) / 2) < 1.4
                and abs(cy(s["bbox"]) - (box.y0 + box.y1) / 2) < 1.6
            ):
                self.dropped.add(j)
                return True
        return False

    def event(self, name, *args):
        if name in ("fill_text", "stroke_text") and self.matches(name, args):
            return
        if name == "fill_text":
            return mu._mupdf.ll_fz_fill_text(self.draw.m_internal, *args)
        if name == "begin_tile":
            name = "begin_tile_tid"
        if name == "end_mask":
            name = "end_mask_tr"
        return getattr(mu, "ll_fz_" + name)(self.draw.m_internal, *args)

    def render(self, dl):
        mu.fz_run_display_list(dl.this, self, mu.FzMatrix(), self.clip, mu.FzCookie())
        mu.fz_close_device(self)
        mu.fz_close_device(self.draw)
        return pixels(pm.Pixmap("raw", self.pix))


def handler(name):
    return lambda self, ctx, *args: self.event(name, *args)


for event in Replay.events:
    setattr(Replay, event, handler(event))


def pixels(pix):
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)


def isolate(page, b, z, omit=None):
    """Return only a verified replay. None omits all text, a list only matching digits."""
    gray = omit is None
    dl = page.get_displaylist(annots=False)
    pix = dl.get_pixmap(matrix=pm.Matrix(z, z), clip=b, colorspace=pm.csGRAY if gray else pm.csRGB)
    orig = pixels(pix)
    try:
        if not np.array_equal(orig, Replay(b, z, gray, []).render(dl)):
            return
        device = Replay(b, z, gray, omit)
        under = device.render(dl)
    except (AttributeError, TypeError, RuntimeError):
        return
    if omit and len(device.dropped) != len(omit):
        return
    diff = (np.maximum(orig, under) - np.minimum(orig, under)).max(axis=2)
    return orig[:, :, 0], diff, under.min(axis=2), pix.x, pix.y


def signatures(spans, cols, masks):
    runs = defaultdict(list)
    for s in spans:
        if not re.fullmatch("[0-9]{2,4}", s["text"]):
            continue
        rgb = s["color"].to_bytes(3, "big")
        if max(rgb) - min(rgb) > 14 or not 136 <= min(rgb) < 230:
            continue
        b = pm.Rect(s["bbox"])
        side = -1 if b.x1 < cols[0].x0 else 1 if b.x0 > cols[-1].x1 else 0
        if not side and (any(b.intersects(m) for m in masks) or not any(c.intersects(b) for c in cols)):
            continue
        runs[s["font"], round(s["size"], 1), s["color"]].append((side, s))
    return runs


def sequence(rows):
    # Require consecutive numbers at one margin in reading order.
    for side in (-1, 1):
        col = sorted((s for k, s in rows if k == side), key=lambda s: s["y"])
        run = 1
        for a, b in pairwise(col):
            run = (
                run + 1
                if int(b["text"]) == int(a["text"]) + 1
                and abs(cx(b["bbox"]) - cx(a["bbox"])) < a["size"]
                and b["y"] > a["y"]
                else 1
            )
            if run >= 10:
                return True
    return False


def collisions(doc, pages):
    hits = []
    available = 0
    for key in {k for runs in pages.values() for k in runs}:
        if sum(sequence(runs.get(key, [])) for runs in pages.values()) < 2:
            continue
        outside = {int(s["text"]) for runs in pages.values() for side, s in runs.get(key, []) if side}
        available += len(outside)
        for i, runs in pages.items():
            for side, s in runs.get(key, []):
                n = int(s["text"])
                if side or n in outside or not {n - 1, n + 1}.intersection(outside):
                    continue
                b = pm.Rect(s["bbox"]) + (-1, -1, 1, 1)
                result = isolate(doc[i - 1], b, 5, [s])
                if result is None:
                    return
                _, delta, under, _, _ = result
                if ((delta >= 6) & (under < 160)).any():
                    hits.append(f"p.{i} line {s['text']}")
    if available:
        return len(hits), ", ".join(sorted(hits)) or f"{available} margin numbers"


def destination(page, link):
    x = link.get("xref")
    if not x:
        return
    for name in ("A/D", "Dest", "A/URI"):
        kind, value = page.parent.xref_get_key(x, name)
        if kind not in ("null", "") and value:
            return name == "A/URI", kind, value


def wraps(items, cols, em, step):
    # PDF annotation order is arbitrary. Pair visible end/start fragments
    # geometrically and look for a spurious link at the first line's origin
    # or over the adjacent line-number margin.
    groups = defaultdict(list)
    for item in sorted(items, key=lambda r: (tuple(r[0]), str(r[1]), str(r[2]))):
        if item[1] and not item[0].is_empty:
            groups[item[1]].append(item)
    for group in groups.values():
        for a, _, k in group:
            if k is None or min(a.width, a.height) < 0.55 * em or a.x1 < cols[k].x1 - 0.75 * em:
                continue
            col = cols[k]
            ends = [
                b
                for b, _, j in group
                if j == k
                and min(b.width, b.height) >= 0.55 * em
                and 0.7 * step < cy(b) - cy(a) < 1.4 * step
                and abs(b.x0 - col.x0) < 0.65 * em
            ]
            if len(ends) != 1:
                continue
            b = ends[0]
            middle = []
            for item in group:
                m = item[0]
                if m == a or m == b:
                    continue
                corner = (
                    abs(cx(m) - col.x0) < 0.2 * em and abs(m.y1 - a.y1) < 0.2 * em and m.width < 0.55 * em
                )
                margin = (m.x1 <= cols[0].x0 if k == 0 else m.x0 >= cols[-1].x1) and min(
                    abs(cy(m) - cy(r)) for r in (a, b)
                ) < 0.5 * step
                if corner or margin:
                    middle.append(item)
            yield middle


def links(page, spans, cols, masks, em, raw):
    items = []
    for link in raw:
        b = link["from"]
        k = None
        if not any(b.intersects(m) for m in masks) and any(
            b.intersects(s["bbox"]) and abs(s["em"] - em) < 0.18 * em for s in spans
        ):
            k = next(
                (j for j, c in enumerate(cols) if c.x0 <= cx(b) <= c.x1 and c.y0 - em < cy(b) < c.y1 + em),
                None,
            )
        items.append((b, destination(page, link), k))
    for middle in wraps(items, cols, em, 1.23 * em):
        if not middle:
            yield ""
            continue
        r, target, _ = middle[0]
        if r.is_empty:
            continue
        covered = any(t and t != target and (r & v).get_area() >= 0.999 * r.get_area() for v, t, _ in items)
        margin = any(
            s["text"].isdigit()
            and (s["bbox"][2] < cols[0].x0 or s["bbox"][0] > cols[-1].x1)
            and (r & pm.Rect(s["bbox"])).get_area() >= 0.9 * r.get_area()
            for s in spans
        )
        detail = " over another target" if covered else " over margin digits" if margin else ""
        yield f"p.{page.number + 1} ({r.x0:.1f}, {r.y0:.1f}) pt{detail}"
