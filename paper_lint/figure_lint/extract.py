"""Vector and pixel style feature extraction for academic figure PDFs at printed physical scale.

Self-contained library (no import-time directory creation or external path dependencies).
Computes the 25 figlint style metrics plus internal numeric data-label annotation density.
"""
from __future__ import annotations

import collections
import re
from typing import Any

import numpy as np
import pymupdf
from PIL import Image
from skimage import color as skcolor, feature as skfeature

DPI = 200
_NUM_LABEL_RE = re.compile(r"^[+\-−~≈$<>≤≥]?\d+(?:\.\d+)?[%×xXKkMm]?$")
_ALL_NUM_RE = re.compile(r"(?:[+\-−±~≈<>≤≥$])?\b\d+(?:,\d{3})*(?:\.\d+)?[%×xXKkMm]?")

from ..pdf_parser import find_truncated_dot_abbrs


def font_family(name: str) -> str:
    n = name.split("+")[-1]
    n = re.sub(
        r"[-,](Bold|Italic|Oblique|Regular|Medium|SemiBold|Semibold|Light|BoldItalic|It|Bd|BdIt|Roman|Book|Black|Heavy|Mono).*$",
        "",
        n,
    )
    n = re.sub(r"(MT|PS|PSMT)$", "", n)
    return n.lower()


def is_bold(span: dict[str, Any]) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower() or "semibold" in span["font"].lower()


def rgb_of_int(c: int) -> tuple[float, float, float]:
    return ((c >> 16) & 255) / 255.0, ((c >> 8) & 255) / 255.0, (c & 255) / 255.0


def chroma(rgb: tuple[float, ...] | list[float] | None) -> float:
    if rgb is None:
        return 0.0
    return float(max(rgb) - min(rgb))


def path_len(d: dict[str, Any]) -> float:
    L = 0.0
    for it in d["items"]:
        if it[0] == "l":
            L += abs(it[2] - it[1])
        elif it[0] == "c":
            L += abs(it[4] - it[1]) * 1.1
        elif it[0] == "re":
            r = it[1]
            L += 2 * (r.width + r.height)
        elif it[0] == "qu":
            q = it[1]
            L += 2 * (abs(q.ul - q.ur) + abs(q.ul - q.ll))
    return L


def is_rounded(d: dict[str, Any]) -> bool:
    ops = [it[0] for it in d["items"]]
    nc = ops.count("c")
    r = d["rect"]
    return 4 <= nc <= 8 and 2 <= ops.count("l") <= 4 and r.width > 6 and r.height > 6


def is_rect(d: dict[str, Any]) -> bool:
    ops = [it[0] for it in d["items"]]
    if ops == ["re"] or ops == ["qu"]:
        return True
    return ops.count("l") in (3, 4) and len(ops) <= 4 and d["rect"].width > 6 and d["rect"].height > 6


def vector_features(page: pymupdf.Page, clip: pymupdf.Rect, scale: float) -> dict[str, Any]:
    f: dict[str, Any] = {}
    draws = [d for d in page.get_drawings() if d["rect"].intersects(clip)]
    imgs = [pymupdf.Rect(i["bbox"]) & clip for i in page.get_image_info() if pymupdf.Rect(i["bbox"]).intersects(clip)]
    area = clip.get_area()
    f["raster_frac"] = min(1.0, sum(r.get_area() for r in imgs) / area) if area else 0.0
    strokes = [(d["width"] or 0) * scale for d in draws if d["type"] in ("s", "fs") and d.get("color") is not None]
    lens = [path_len(d) * scale for d in draws if d["type"] in ("s", "fs") and d.get("color") is not None]
    f["n_paths"] = len(draws)
    if strokes:
        w = np.array(strokes)
        L = np.array(lens) + 1e-3
        o = np.argsort(w)
        cw = np.cumsum(L[o]) / L.sum()
        f["stroke_w_med"] = float(w[o][np.searchsorted(cw, 0.5)])
        f["stroke_w_p90"] = float(w[o][min(len(w) - 1, np.searchsorted(cw, 0.9))])
        f["n_stroke_widths"] = len(set(np.round(w[w > 0.05], 1)))
        f["frac_len_thick"] = float(L[w > 1.0].sum() / L.sum())
    else:
        f.update(stroke_w_med=np.nan, stroke_w_p90=np.nan, n_stroke_widths=0, frac_len_thick=np.nan)
    dashed = [
        d for d in draws
        if d.get("dashes") and d["dashes"] not in ("[] 0", "[] 0.0", None) and not d["dashes"].startswith("[]")
    ]
    f["frac_dashed"] = len(dashed) / max(1, len(strokes))

    # Colours
    fillc = set()
    strokec = set()
    for d in draws:
        if d.get("fill") is not None and d["type"] in ("f", "fs"):
            c = d["fill"]
            if chroma(c) > 0.08:
                fillc.add(tuple(np.round(np.array(c) * 8) / 8))
        if d.get("color") is not None and d["type"] in ("s", "fs") and chroma(d["color"]) > 0.08:
            strokec.add(tuple(np.round(np.array(d["color"]) * 8) / 8))
    f["n_chrom_fill_colors"] = len(fillc)
    f["n_chrom_stroke_colors"] = len(strokec)
    f["n_chrom_colors_vec"] = len(fillc | strokec)
    f["fill_alpha_lt1"] = sum(1 for d in draws if d.get("fill_opacity") not in (None, 1, 1.0)) / max(1, len(draws))

    # Boxes & dashboard-style vertical left-accent bars (calibrated on 469 pre-2022 figs: P90=0, P95=1)
    rounded = [d for d in draws if is_rounded(d)]
    rects = [
        d for d in draws
        if is_rect(d) and d["rect"].width * d["rect"].height * scale * scale < 0.9 * area * scale * scale
    ]
    n_card_accent_bars = 0
    for d in draws:
        if d.get("fill") is not None and d["type"] in ("f", "fs") and chroma(d["fill"]) > 0.08:
            w_pt = d["rect"].width * scale
            h_pt = d["rect"].height * scale
            if h_pt >= 18.0 and 1.2 <= w_pt <= 5.5 and (h_pt / max(w_pt, 0.1)) >= 5.5:
                n_card_accent_bars += 1
    f["n_rounded"] = len(rounded)
    f["n_rects"] = len(rects)
    f["n_card_accent_bars"] = n_card_accent_bars
    f["frac_rounded_of_boxes"] = len(rounded) / max(1, len(rounded) + len(rects)) if (rounded or rects) else np.nan

    # Text & internal numeric data labels (excluding invisible render_mode==3 / opacity==0 / image-occluded text)
    invis_rects: list[pymupdf.Rect] = []
    n_invisible_chars = 0
    try:
        for tr in page.get_texttrace():
            is_invis = (tr.get("type") == 3) or (tr.get("opacity", 1.0) <= 0.01)
            if is_invis:
                invis_rects.append(pymupdf.Rect(tr["bbox"]))
                n_invisible_chars += len(tr.get("chars", []))
    except Exception:
        pass

    # Detect Z-order underprinting: text painted BEFORE a covering raster image (closes underprint exploit!)
    occluded_text_rects: list[pymupdf.Rect] = []
    try:
        bboxlog = page.get_bboxlog()
        img_entries = [(idx, pymupdf.Rect(r)) for idx, (kind, r) in enumerate(bboxlog) if kind == "fill-image"]
        if img_entries:
            for idx, (kind, r) in enumerate(bboxlog):
                if kind in ("fill-text", "stroke-text"):
                    tr_rect = pymupdf.Rect(r)
                    tr_area = max(tr_rect.get_area(), 1e-4)
                    if any(i_idx > idx and (tr_rect & i_rect).get_area() >= 0.70 * tr_area for i_idx, i_rect in img_entries):
                        occluded_text_rects.append(tr_rect)
    except Exception:
        pass

    td = page.get_text("rawdict", clip=clip)
    sizes: list[float] = []
    fams: collections.Counter[str] = collections.Counter()
    bold = 0
    nch = 0
    colored = 0
    words = 0
    lines_words: list[int] = []
    n_num_labels_total = 0
    n_interior_num_labels = 0
    n_text_boxes = 0
    visible_txt_parts: list[str] = []
    contrast_spans: list[dict[str, Any]] = []

    cx0, cy0, cx1, cy1 = clip.x0, clip.y0, clip.x1, clip.y1
    cw_clip = max(1e-3, cx1 - cx0)
    ch_clip = max(1e-3, cy1 - cy0)

    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        b_words = 0
        for l in b.get("lines", []):
            lw = 0
            line_txt_parts = []
            for s in l["spans"]:
                t = "".join(ch["c"] for ch in s["chars"]).strip()
                if not t:
                    continue
                sr = pymupdf.Rect(s["bbox"])
                if invis_rects and any((sr & ir).get_area() > 0.5 * max(sr.get_area(), 1e-4) for ir in invis_rects):
                    continue
                if occluded_text_rects and any((sr & orr).get_area() > 0.5 * max(sr.get_area(), 1e-4) for orr in occluded_text_rects):
                    n_invisible_chars += len(t)
                    continue
                if s["size"] * scale < 1.2:
                    n_invisible_chars += len(t)
                    continue
                n = len(t)
                nch += n
                visible_txt_parts.append(t)
                # Include individual glyphs and rotated labels in visibility checks.
                contrast_spans.append({
                    "text": t,
                    "bbox": tuple(sr),
                    "glyphs": [(c["c"], c["bbox"]) for c in s["chars"] if c["c"].strip()],
                })
                sizes += [s["size"] * scale] * n
                fams[font_family(s["font"])] += n
                if is_bold(s):
                    bold += n
                rgb = rgb_of_int(s["color"])
                if chroma(rgb) > 0.15:
                    colored += n
                lw += len(t.split())
                line_txt_parts.append(t)
                if _NUM_LABEL_RE.fullmatch(t):
                    n_num_labels_total += 1
                    sx = (s["bbox"][0] + s["bbox"][2]) / 2.0
                    sy = (s["bbox"][1] + s["bbox"][3]) / 2.0
                    # Interior data annotations (not sitting strictly on left/bottom axis tick gutter)
                    if (sx - cx0) > 0.11 * cw_clip and (cy1 - sy) > 0.12 * ch_clip:
                        n_interior_num_labels += 1
            words += lw
            b_words += lw
            if lw:
                lines_words.append(lw)
        if b_words >= 5:
            n_text_boxes += 1

    if sizes:
        sz = np.array(sizes)
        f["font_min"] = float(np.percentile(sz, 2))
        f["font_med"] = float(np.median(sz))
        f["font_max"] = float(np.percentile(sz, 98))
        f["n_font_sizes"] = len([k for k, v in collections.Counter(np.round(sz * 2) / 2).items() if v / len(sz) > 0.02])
        f["frac_text_lt6pt"] = float((sz < 6).mean())
        f["n_font_families"] = len([k for k, v in fams.items() if v / nch > 0.03])
        f["main_font"] = fams.most_common(1)[0][0]
        f["frac_bold"] = bold / nch
        f["frac_colored_text"] = colored / nch
        f["frac_lines_ge6words"] = float(np.mean(np.array(lines_words) >= 6)) if lines_words else 0.0
    else:
        for k in ["font_min", "font_med", "font_max", "frac_text_lt6pt", "frac_bold", "frac_colored_text", "frac_lines_ge6words"]:
            f[k] = np.nan
        f["n_font_sizes"] = 0
        f["n_font_families"] = 0
        f["main_font"] = ""

    phys_in2 = max(1e-3, area * scale * scale / 72.0 / 72.0)
    full_fig_txt = " ".join(visible_txt_parts)
    fig_all_nums = _ALL_NUM_RE.findall(full_fig_txt)
    fig_dot_abbrs = find_truncated_dot_abbrs(full_fig_txt)

    f["words"] = words
    f["words_per_in2"] = words / phys_in2
    f["text_chars"] = sum(len(s["glyphs"]) for s in contrast_spans)
    f["n_invisible_chars"] = n_invisible_chars
    f["n_numbers_total"] = len(fig_all_nums)
    f["numbers_per_in2"] = round(len(fig_all_nums) / phys_in2, 2)
    f["num_share_pct"] = round(len(fig_all_nums) / max(1, words) * 100.0, 1)
    f["dot_abbrs"] = fig_dot_abbrs
    f["n_dot_abbrs"] = len(fig_dot_abbrs)
    f["n_num_labels_total"] = n_num_labels_total
    f["n_interior_num_labels"] = n_interior_num_labels
    f["interior_num_labels_per_in2"] = round(n_interior_num_labels / phys_in2, 2)
    f["n_annotation_blocks"] = n_text_boxes
    f["width_in"] = clip.width * scale / 72.0
    f["height_in"] = clip.height * scale / 72.0
    f["_contrast_spans"] = contrast_spans
    return f


def _srgb_rel_lum(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722]) + 0.05


def check_rendered_text_contrast(
    page: pymupdf.Page,
    img: Image.Image,
    spans: list[dict[str, Any]],
    scale: float,
    min_ratio: float = 3.0,
) -> dict[str, Any]:
    """Measure the effect of text on the final rendered pixels.

    Render the same page without text in a disposable in-memory document.
    This preserves tight background fills, later overpainting and opacity.
    """
    if not spans:
        return {"n_low_chars": 0, "n_measurable": 0, "n_low_contrast": 0, "low_contrast_labels": []}
    zoom = DPI / 72.0 * scale
    im = np.asarray(img.convert("RGB"))
    height, width = im.shape[:2]
    with pymupdf.open() as scratch:
        scratch.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
        probe = scratch[0]
        probe.add_redact_annot(probe.rect * probe.derotation_matrix, fill=False, cross_out=False)
        probe.apply_redactions(images=0, graphics=0)
        pix = probe.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=probe.rect, alpha=False)
        background = np.frombuffer(pix.samples, dtype=np.uint8).reshape(height, width, 3)

    measurable = low_chars = 0
    flagged = []
    for sp in spans:
        rect = pymupdf.Rect(sp["bbox"]) * page.rotation_matrix
        x0, y0 = max(0, round(rect.x0 * zoom)), max(0, round(rect.y0 * zoom))
        x1, y1 = min(width, round(rect.x1 * zoom)), min(height, round(rect.y1 * zoom))
        if x1 <= x0 or y1 <= y0:
            low_chars += sum(not c.isspace() for c in sp["text"])
            continue
        actual = im[y0:y1, x0:x1].reshape(-1, 3)
        under = background[y0:y1, x0:x1].reshape(-1, 3)
        ink = np.any(actual != under, axis=1)
        measurable += 1
        if ink.any():
            # Use the strong interior pixels of the strokes, not antialiased edges.
            colors, bases = actual[ink], under[ink]
            a, b = _srgb_rel_lum(colors), _srgb_rel_lum(bases)
            ratios = np.maximum(a, b) / np.minimum(a, b)
            rank = int(0.95 * (len(ratios) - 1))
            idx = np.argpartition(ratios, rank)[rank]
            ratio = float(ratios[idx])
            fg, bg = colors[idx], bases[idx]
        else:
            # Fully occluded or exactly background-matched. Neither contributes
            # any visible glyphs, even when the PDF declares black text.
            ratio = 1.0
            fg = bg = under[len(under) // 2]
        hidden = sum(not c.isspace() for c in sp["text"]) if ratio < min_ratio else 0
        if not hidden and sp.get("glyphs"):
            # Restrict the test to each glyph's advance. Whitespace cannot
            # contribute to the minimum number of visible characters.
            hidden = 0
            for _, box in sp["glyphs"]:
                g = pymupdf.Rect(box) * page.rotation_matrix
                left, right = max(x0, round(g.x0 * zoom)), min(x1, round(g.x1 * zoom))
                top, bottom = max(y0, round(g.y0 * zoom)), min(y1, round(g.y1 * zoom))
                a, b = im[top:bottom, left:right], background[top:bottom, left:right]
                changed = np.any(a != b, axis=-1)
                if not changed.any():
                    hidden += 1
                    continue
                l1, l2 = _srgb_rel_lum(a[changed]), _srgb_rel_lum(b[changed])
                if not np.any(np.maximum(l1, l2) >= min_ratio * np.minimum(l1, l2)):
                    hidden += 1
        low_chars += hidden
        if ratio < min_ratio:
            flagged.append({
                "text": sp["text"],
                "pos_pt": (round(rect.x0, 1), round(rect.y0, 1)),
                "fg": "#" + bytes(fg).hex(),
                "bg": "#" + bytes(bg).hex(),
                "contrast": round(ratio, 2),
            })

    flagged.sort(key=lambda d: (d["contrast"], d["text"]))
    return {
        "n_low_chars": low_chars,
        "n_measurable": measurable,
        "n_low_contrast": len(flagged),
        "low_contrast_labels": flagged[:12],
    }


def pixel_features(img: Image.Image) -> dict[str, Any]:
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    H, W, _ = a.shape
    mx = a.max(2)
    mn = a.min(2)
    C = mx - mn
    V = mx
    white_bg_frac = float(((V > 0.96) & (C < 0.04)).mean())
    S = np.where(mx > 0, C / np.maximum(mx, 1e-6), 0.0)
    white = mn > 0.96
    ink = ~white
    f: dict[str, Any] = {}
    f["white_bg_frac"] = white_bg_frac
    f["ink_cov"] = float(ink.mean())
    chrom = (C > 0.12) & ink
    f["chrom_frac_all"] = float(chrom.mean())
    f["chrom_frac_ink"] = float(chrom.sum() / max(1, ink.sum()))
    f["sat_chrom_mean"] = float(S[chrom].mean()) if chrom.any() else 0.0
    vivid = (S > 0.55) & (V > 0.35) & ink
    f["vivid_frac_ink"] = float(vivid.sum() / max(1, ink.sum()))
    tint = (mn > 0.80) & (C > 0.025) & ink
    f["tint_fill_frac"] = float(tint.mean())
    gray_fill = (mn > 0.80) & (C <= 0.025) & ink
    f["gray_fill_frac"] = float(gray_fill.mean())
    hsv = skcolor.rgb2hsv(a)
    hues = hsv[..., 0][chrom & (C > 0.2)]
    if hues.size > 200:
        h, _ = np.histogram(hues, bins=18, range=(0, 1))
        h = h / h.sum()
        f["n_hues"] = int((h > 0.03).sum())
    else:
        f["n_hues"] = 0
    R, G, B = a[..., 0] * 255, a[..., 1] * 255, a[..., 2] * 255
    rg = R - G
    yb = 0.5 * (R + G) - B
    f["colorfulness"] = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    lum = a.mean(2)
    dark = lum < 0.35
    f["dark_ink_chroma"] = float(C[dark].mean()) if dark.sum() > 50 else np.nan
    cell = int(DPI * 0.1)
    gh, gw = H // cell, W // cell
    if gh and gw:
        wc = white[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).all(axis=(1, 3))
        f["white_cells"] = float(wc.mean())
    edges = skfeature.canny(lum, sigma=1.0)
    f["edge_per_in2"] = float(edges.sum() / (H * W / DPI / DPI))
    return f


def render(page: pymupdf.Page, clip: pymupdf.Rect, scale: float, out: str) -> Image.Image:
    zoom = DPI / 72.0 * scale
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
    pix.save(out)
    return Image.open(out)
