"""Exploratory comparisons on main PDF crops, distinct from source-art gates."""

import json
import re
from pathlib import Path

import numpy as np
import pymupdf as pm
from scipy.ndimage import label
from skimage.color import rgb2hsv, rgb2lab

from ..layout import prefix
from .checker import _infer_figure_type_from_geometry
from .extract import is_rect, is_rounded


def pixels(page, clip, scale):
    pix = page.get_pixmap(clip=clip, matrix=pm.Matrix(scale, scale), colorspace=pm.csRGB)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def colors(page, clip, kind):
    rgb = pixels(page, clip, 3)
    ink = rgb.min(2) <= 244
    if not ink.any():
        return {}
    z = rgb[ink]
    lab = rgb2lab(z[:, None, :])[:, 0]
    c = np.hypot(lab[:, 1], lab[:, 2])
    result = dict(lab40_area=float((c >= 40).sum() / ink.size), lab99=float(np.percentile(c, 99)))
    colored = z[np.ptp(z, axis=1) >= 31]
    if len(colored):
        hue = rgb2hsv(colored[:, None, :])[:, 0, 0] * 360
        result["blue165"] = float(((165 <= hue) & (hue < 255)).mean())
    if kind == "diagram":
        rgb = pixels(page, clip, 2)
        minimum = rgb.min(2)
        pale = (minimum >= 205) & (minimum <= 244) & (np.ptp(rgb, axis=2) >= 7)
        blocks, _ = label(pale)
        result.update(
            tint=float(pale.mean()),
            tint_max=float(np.bincount(blocks.ravel())[1:].max(initial=0) / pale.size),
        )
    return result


def text_boxes(page, clip, paths):
    candidates = {}
    for path in paths:
        b = path["rect"]
        if b not in clip or b.width < 9 or b.height < 5 or b.get_area() > 0.95 * clip.get_area():
            continue
        radius = 0.0
        if is_rounded(path):
            margins = []
            for item in path["items"]:
                if item[0] != "l":
                    continue
                a, z = item[1:]
                if (
                    abs(a.y - z.y) < 0.25
                    and min(abs(a.y - b.y0), abs(a.y - b.y1)) < 0.45
                    and abs(a.x - z.x) > 0.25 * b.width
                ):
                    margins.extend([min(a.x, z.x) - b.x0, b.x1 - max(a.x, z.x)])
            if not margins:
                continue
            radius = float(np.clip(np.median(margins) / min(b.width, b.height), 0, 0.5))
        elif not is_rect(path):
            continue
        candidates[tuple(b)] = dict(bbox=list(b), radius=radius, labels=[])
    ordered = sorted(candidates.values(), key=lambda x: pm.Rect(x["bbox"]).get_area())
    for x, y, u, v, word, *_ in page.get_text("words", clip=clip):
        for box in ordered:
            if pm.Rect(
                x + 0.12 * (u - x), y + 0.3 * (v - y), u - 0.12 * (u - x), v - 0.3 * (v - y)
            ) in pm.Rect(box["bbox"]) + (-0.8, -0.8, 0.8, 0.8):
                box["labels"].append(word)
                break
    return sorted([b for b in ordered if b["labels"]], key=lambda b: -b["radius"])


def profiles(paper, refs, emit):
    style = json.loads((Path(__file__).parents[1] / "data/ref_style.json").read_text())
    captions = {(c.page, c.num): c.text for c in paper.captions if c.kind == "figure"}
    with pm.open(paper.path) as doc:
        for f in paper.figure_regions:
            if f.zone not in ("main_core", "appendix"):
                continue
            page = doc[f.page - 1]
            clip = pm.Rect(f.bbox) & page.rect
            loc = prefix(f) + f"Figure {f.caption_num}, p.{f.page}, crop {tuple(round(x, 1) for x in clip)}"
            metrics = dict(words=f.n_words, numbers=f.n_numbers, dot_abbrevs=len(f.dot_abbrs))
            overloaded = sum(v > np.percentile(refs[k], 95) for k, v in metrics.items()) >= 2
            emit(
                "FG.text_overload",
                "WARN" if overloaded else "INFO",
                metrics,
                refs,
                "single figure",
                "Two or more counts above P95",
                "Labels and numbers compete for attention before readers can see the comparison.",
                loc,
            )
            if clip.is_empty:
                continue
            paths = [d for d in page.get_drawings() if d["rect"].intersects(clip)]
            effect = effects(page, clip, paths)
            emit(
                "FG.shadow_gradient",
                "WARN" if effect else "INFO",
                {},
                {},
                "single figure",
                ", ".join(effect) or "No shading or offset shadow detected",
                "Shading and shadows can imply depth or importance unrelated to the data.",
                loc,
            )
            kind = _infer_figure_type_from_geometry(
                dict(
                    n_num_labels_total=f.n_numbers,
                    words=f.n_words,
                    num_share_pct=100 * f.n_numbers / max(1, f.n_words),
                    n_rounded=sum(map(is_rounded, paths)),
                ),
                captions.get((f.page, f.caption_num), ""),
            )
            if f.n_words < 5:
                coverage = max(
                    (
                        (pm.Rect(img["bbox"]) & clip).get_area() / clip.get_area()
                        for img in page.get_image_info()
                    ),
                    default=0,
                )
                if coverage >= 0.70 and (
                    kind == "plot" or (pixels(page, clip, 1).min(2) > 244).mean() >= 0.35
                ):
                    emit(
                        "FG.raster_wrapped",
                        "FAIL",
                        {},
                        {},
                        "single figure",
                        f"Raster image covers {coverage:.0%} of a chart crop with fewer than five words",
                        "Bitmap labels and traces can lose detail at print size.",
                        loc,
                    )
            if f.zone != "main_core":
                continue
            color = colors(page, clip, kind)
            if color:
                emit(
                    "FG.color_profile",
                    "INFO",
                    color,
                    style[kind],
                    "Oral " + kind,
                    "Descriptive only, shares of crop except blue165 (colored ink)",
                    "Chroma and hue determine which marks stand out. A large continuous pale fill reads as a backdrop, while scattered fills can split attention.",
                    loc,
                )
            if kind == "diagram":
                boxes = text_boxes(page, clip, paths)
                if boxes:
                    radius = float(np.percentile([b["radius"] for b in boxes], 90))
                    emit(
                        "FG.pill_radius",
                        "INFO",
                        dict(radius90=radius),
                        style[kind],
                        "Oral diagram",
                        "Relative corner radius P90, descriptive only",
                        "Repeated rounded labels can look like controls. Check whether the shape identifies a meaningful group.",
                        loc,
                        boxes=boxes[:5],
                    )


def effects(page, clip, paths):
    """Limit shade paints and offset translucent backgrounds to this crop."""
    found = []
    for kind, bbox in page.get_bboxlog():
        if kind != "fill-shade":
            continue
        if pm.Rect(bbox).is_infinite or max(map(abs, bbox)) > 1e7:
            # Unbounded axial shades inherit clipping paths. MuPDF's SVG
            # renderer emits their clipped extents as positioned images.
            svg = page.get_svg_image(text_as_path=False)
            boxes = re.findall(
                r'<image x="([-.0-9]+)" y="([-.0-9]+)" width="([.0-9]+)" height="([.0-9]+)"', svg
            )
            if not any(
                pm.Rect(x, y, x + w, y + h).intersects(clip) for x, y, w, h in (map(float, b) for b in boxes)
            ):
                continue
        elif not pm.Rect(bbox).intersects(clip):
            continue
        found.append("gradient")
        break
    boxes = [
        p for p in paths if p["rect"] in clip and p.get("fill") is not None and (is_rect(p) or is_rounded(p))
    ]
    for i, back in enumerate(boxes):
        if not 0 < back["fill_opacity"] < 1:
            continue
        b = back["rect"]
        for front in boxes[i + 1 :]:
            a = front["rect"]
            if (
                abs(a.width - b.width) <= 1
                and abs(a.height - b.height) <= 1
                and 0.25 < max(abs(a.x0 - b.x0), abs(a.y0 - b.y0)) <= 8
                and a.intersects(b)
                and front["fill_opacity"] > back["fill_opacity"]
            ):
                found.append("offset shadow")
                return found
    return found
