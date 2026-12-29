"""Printed panels, vector arrows and solid swatches. Keep native content even over full-image backgrounds."""

import math
import re
from itertools import combinations, pairwise
from statistics import median

import numpy as np
import pymupdf as pm
from skimage.color import rgb2lab

from ..figure_lint.extract import chroma, is_bold, path_len, rgb_of_int
from .axes import native, raster_frames, supported


def flatmask(mat):
    k = mat.astype(np.uint32)
    colors = (k[:, :, 0] << 16) | (k[:, :, 1] << 8) | k[:, :, 2]
    same = colors[:, 1:] == colors[:, :-1]
    full = same[1:] & same[:-1] & (colors[1:, :-1] == colors[:-1, :-1])
    flat = np.zeros(colors.shape, bool)
    for h0 in [0, 1]:
        for w0 in [0, 1]:
            flat[h0 : h0 + full.shape[0], w0 : w0 + full.shape[1]] |= full
    return colors, flat


def decode(a):
    return np.stack([a >> 16, (a >> 8) & 255, a & 255], axis=1).astype(np.int16)


def palette(rgb, z, *, with_rgb=False):
    colors, flat = flatmask(rgb)
    ids, n = np.unique(
        colors[
            flat
            & (
                (
                    np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
                    - np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
                )
                >= 8
            )
        ],
        return_counts=True,
    )
    keep = n >= max(z * z, n.sum() * 0.01)
    if n.sum() < 5 * z * z or n[keep].sum() < n.sum() / 2:
        return None
    selected = decode(ids[keep]) / 255.0
    lab = rgb2lab(selected)
    if with_rgb:
        return lab, selected
    return lab, n[keep] / n[keep].sum()


def drift(palettes):
    distances = []
    for (a, x), (b, y) in combinations(palettes, 2):
        d = np.linalg.norm(a[:, None] - b, axis=2)
        distances.append((x @ d.min(1) + y @ d.min(0)) / 2)
    return median(distances) if distances else None


def heads(d):
    items = d["items"]
    if len(items) not in (2, 3) or not all(t[0] == "l" for t in items):
        return
    if abs(items[0][2] - items[1][1]) > 0.09:
        return
    closed = (
        d.get("closePath") or d.get("fill") or (len(items) == 3 and abs(items[-1][2] - items[0][1]) < 0.09)
    )
    pts = [items[0][1], items[0][2], items[1][2]]
    for j, tip in enumerate(pts):
        if not closed and j != 1:
            continue
        a, b = pts[j - 2], pts[j - 1]
        c = (a + b) * 0.5
        arm = abs(tip - c)
        base = abs(a - b)
        if (
            arm > 0.55
            and 0.3 <= base / arm <= 2.4
            and 0.82 <= abs(tip - a) / max(0.005, abs(tip - b)) <= 1.22
        ):
            yield c, (tip - c) * (1 / arm), arm, base, closed


def double_arrows(paths):
    """Match two distinct symmetric heads to opposing terminals on one continuous shaft."""
    from scipy.spatial import cKDTree

    tips = []
    for i, d in enumerate(paths):
        color = d.get("fill") or d.get("color")
        if not color or max(d["rect"].width, d["rect"].height) > 16:
            continue
        for tip in heads(d):
            tips.append((i, color, *tip))
    if len(tips) < 2:
        return 0
    tree = cKDTree([tuple(v[2]) for v in tips])
    used = set()
    for i, d in enumerate(paths):
        cmds = d["items"]
        col = d.get("color")
        if (
            not col
            or d.get("closePath")
            or not 1 <= len(cmds) <= 96
            or not all(t[0] in ("l", "c") for t in cmds)
        ):
            continue
        if abs(cmds[0][1] - cmds[-1][-1]) < 1.5 or any(abs(u[-1] - v[1]) > 0.14 for u, v in pairwise(cmds)):
            continue
        matches = []
        for p, q in [(cmds[0][1], cmds[0][2]), (cmds[-1][-1], cmds[-1][-2])]:
            direction = (p - q) * (1 / max(0.001, abs(p - q)))
            for j in tree.query_ball_point(tuple(p), 17):
                k, c, base, u, length, width, closed = tips[j]
                if (
                    k == i
                    or k in used
                    or k in matches
                    or math.dist(c, col) > 0.086
                    or d["width"] >= width * 0.97
                ):
                    continue
                v = p - base
                along = v.x * u.x + v.y * u.y
                if direction.x * u.x + direction.y * u.y < 0.91 or abs(u.x * v.y - u.y * v.x) > max(
                    0.29, width * 0.13
                ):
                    continue
                if -0.37 * length - 0.15 <= along <= length + 0.2 and (
                    closed or abs(along - length) < 0.24 * length + 0.16
                ):
                    matches.append(k)
                    break
        if len(matches) == 2:
            used.update(matches)
    return len(used) // 2


def inward_ticks(paths, frame):
    """Find repeated short horizontal strokes that start at a vertical spine."""
    sides = {"left": [], "right": []}
    for path in paths:
        if not path.get("color") or not 0 < (path.get("width") or 0) <= 1.35:
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            p, q = item[1:3]
            if abs(p.y - q.y) >= 0.08 or not frame.y0 <= p.y <= frame.y1:
                continue
            left, right = sorted((p.x, q.x))
            if not 0.5 <= right - left < min(10, frame.width / 2):
                continue
            if abs(left - frame.x0) <= 0.55:
                side = "left"
            elif abs(right - frame.x1) <= 0.55:
                side = "right"
            else:
                continue
            radius = path["width"] / 2
            cap = radius if any(path.get("lineCap") or ()) else 0
            sides[side].append(pm.Rect(left - cap, p.y - radius, right + cap, p.y + radius))
    for marks in sides.values():
        if len({mark.y0 for mark in marks}) >= 2:
            yield from marks


def vertical_ramp(pixels, paths, frame, origin, zoom):
    """Require a filled vertical scale, not a plot with horizontal grid lines."""
    if not pixels.size:
        return False
    # Compare the full inset width against the center color of each row.
    colors = pixels[:, pixels.shape[1] // 2]
    # Sparse rules leave most rows in the same background color.
    _, counts = np.unique(colors, axis=0, return_counts=True)
    if 2 * counts.max() >= len(pixels):
        return False
    different = np.any(pixels != colors[:, None], axis=2)
    if different.any():
        # Ignore only the printed footprints of inward ticks, keeping data
        # points near the spine and on the same rows as the ticks visible.
        x, y = origin
        for mark in inward_ticks(paths, frame):
            left, top, right, bottom = mark.transform(pm.Matrix(zoom, zoom)).irect
            different[max(0, top - y) : max(0, bottom - y), max(0, left - x) : max(0, right - x)] = False
    return not different.any()


def figure(page, b, paths, spans, cap_em, images, add):
    z = 4
    pix = page.get_pixmap(matrix=pm.Matrix(z, z), clip=b, alpha=False, annots=False)
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    vertical_only = set()
    candidates = native(b, paths, spans, vertical_only=vertical_only)
    frames = [f for f in candidates if supported(rgb, (pix.x, pix.y), z, f[0])]
    if any(r.intersects(b) and r.width > 23 and r.height > 16 for r in images):
        raster_frames(rgb, (pix.x, pix.y), z, images, frames)
    ink = []
    areas = []
    for j, (r, style, tick) in enumerate(frames, 1):
        x, y, u, v = (r + (0.8, 0.8, -0.8, -0.8)).transform(pm.Matrix(z, z)).irect
        pixels = rgb[max(0, y - pix.y) : v - pix.y, max(0, x - pix.x) : u - pix.x]
        if pixels.size:
            gray = (
                54 * pixels[:, :, 0].astype(np.uint16)
                + 183 * pixels[:, :, 1].astype(np.uint16)
                + 19 * pixels[:, :, 2].astype(np.uint16)
            ) >> 8
            ink.append(1 - gray.mean() / 255)
            areas.append(r.get_area())
        origin = max(x, pix.x), max(y, pix.y)
        if tuple(r) not in vertical_only or not vertical_ramp(pixels, paths, r, origin, z):
            ratio = r.width / r.height
            add(
                "FG.tall_subplot",
                ratio,
                f"frame {j} at ({r.x0:.1f}, {r.y0:.1f}) pt, {r.width:.1f} × {r.height:.1f} pt, w/h = {ratio:.3f}",
            )
        if tick:
            add("FG.squashed_subplot", r.height / tick, f"frame {j}, {r.height:.2f} pt / {tick:.2f} pt ticks")
    if len(areas) > 1:
        add("pxplot.panel_size", max(areas) / min(areas), f"{len(areas)} frames")
        add("pxplot.panel_spread", max(ink) - min(ink), f"{min(ink):.1%} to {max(ink):.1%} ink")
    paths = [d for d in paths if d["type"] != "clip"]
    if not frames and paths and len(spans) >= 2:
        add("node.two_ends", double_arrows(paths))
    total = gray = 0
    for d in paths:
        col = d.get("color")
        if col and chroma(col) < 0.15 and max(col) < 0.85:
            length = path_len(d)
            total += length
            if max(col) > 0.08:
                gray += length
    if total > 10:
        add("FG.nonblack_strokes", gray / total)
    labels = {}
    chars = muted = 0
    for s in spans:
        m = re.match(r"^\s*\(([a-z])\)", s["text"], re.I)
        if m:
            labels[m[1].lower()] = s
        col = rgb_of_int(s["color"])
        if chroma(col) < 0.15 and max(col) < 0.78:
            chars += len(s["text"])
            if max(col) > 0.08:
                muted += len(s["text"])
    if chars >= 15:
        add("FG.nonblack_text", muted / chars)
    if spans:
        paired = "a" in labels and "b" in labels
        add("FG.multipanel_share", int(paired))
        add(
            "FG.bold_sans_subpanel",
            int(
                paired
                and all(
                    is_bold(labels[k]) and re.search("sans|helv|arial|cmss|nimbuss", labels[k]["font"], re.I)
                    for k in "ab"
                )
            ),
        )
        if paired and cap_em and sorted(labels) == list("abcdefghijklmnopqrstuvwxyz"[: len(labels)]):
            k = min(labels, key=lambda key: labels[key]["em"])
            add(
                "face.heading_gap",
                labels[k]["em"] / cap_em,
                f"({k}) {labels[k]['em']:.2f} pt / {cap_em:.2f} pt caption",
            )
    sw = palette(rgb, z)
    if sw:
        lab, weight = sw
        var = weight @ ((lab - weight @ lab) ** 2)
        if var.sum() > 0:
            add("sw.chroma_balance", var[1:].sum() / var.sum())
    return sw, [style for _, style, _ in frames]
