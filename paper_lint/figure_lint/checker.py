"""Pillar 1: Self-contained Figure Lint checker (v0.4.0).

Combines:
  1. Single-figure style evaluation against the bundled 312-figure Oral benchmark
     (`data/figlint_features.csv`, 25 directional vector + pixel metrics calibrated via LOO).
  2. Geometry-based plot vs diagram inference (resistant to filename spoofing).
  3. Anti-bypass checks: PNG-wrapped-in-PDF detection, outlined/curved-text warning,
     multi-file \\input + \\graphicspath + \\includegraphics* + wrapfigure + page=N +
     scale/height/resizebox width resolution, and reconciliation against compiled PDF figures.
  4. Deterministic zlab Figure Guide rules & cross-figure consistency.
  5. Appendix figures are reported for reference (INFO) and never block the main pass gate.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymupdf

from .analyze import METRICS, wquantile
from .extract import check_ring_text_contrast, pixel_features, render, vector_features

PKG_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPO_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DEFAULT_REF_CSV = (PKG_DATA_DIR / "figlint_features.csv") if (PKG_DATA_DIR / "figlint_features.csv").exists() else (REPO_DATA_DIR / "figlint_features.csv")

ACL_TEXTWIDTH_IN = 6.30
ACL_COLWIDTH_IN = 3.03
NEURIPS_TEXTWIDTH_IN = 5.50

PLOT_HINT_RE = re.compile(
    r"\b(plot|curve|scaling|accuracy|pass\s*rate|latency|throughput|distribution|histogram|scatter|bar\s*chart|heatmap|ablation|sweep|trajectory|trajectories|breakdown|validation|agreement|correlation|pareto|utility|benchmark|tokens|density|densities|matrix|telemetry)\b",
    re.I,
)
DIAGRAM_HINT_RE = re.compile(
    r"\b(overview|pipeline|architecture|framework|paradigm|workflow|diagram|system|schematic|hero|society|network|graph|topology|walkthrough|teaser)\b",
    re.I,
)
SERIF_FONTS = {
    "times", "nimbusromno9l", "cmr", "lmr", "palatino", "garamond",
    "georgia", "cambria", "libertine", "stix", "utopia", "charter",
}


def _infer_figure_type_from_geometry(f: dict[str, Any], caption: str) -> str:
    """Infer plot vs diagram from rendered PDF geometry + caption (NOT filename keywords)."""
    n_num_lbl = int(f.get("n_num_labels_total", 0))
    num_share = float(f.get("num_share_pct", 0.0))
    n_rounded = int(f.get("n_rounded", 0))
    n_words = int(f.get("words", 0))

    # Strong geometric plot signature: dense numeric axis ticks/values & few flowchart rounded boxes
    if n_num_lbl >= 8 and num_share >= 16.0 and n_rounded <= 6:
        return "plot"
    # Strong geometric diagram signature: many rounded flow boxes & sparse numbers
    if n_rounded >= 5 and num_share < 12.0:
        return "diagram"
    d_hits = len(DIAGRAM_HINT_RE.findall(caption))
    p_hits = len(PLOT_HINT_RE.findall(caption))
    if p_hits > d_hits:
        return "plot"
    if d_hits > p_hits:
        return "diagram"
    return "plot" if (n_num_lbl >= 6 and n_words > 0 and num_share >= 12.0) else "diagram"


def _parse_len_in(val_str: str, unit: str, base_in: float, textwidth_in: float, colwidth_in: float) -> float:
    v = float(val_str) if val_str else 1.0
    if unit == "textwidth":
        return round(v * textwidth_in, 2)
    if unit in ("linewidth", "columnwidth"):
        return round(v * base_in, 2)
    if unit == "in":
        return round(v, 2)
    if unit == "cm":
        return round(v / 2.54, 2)
    if unit == "mm":
        return round(v / 25.4, 2)
    if unit == "pt":
        return round(v / 72.0, 2)
    return base_in


def _parse_graphics_opts(
    opt_str: str,
    is_star: bool,
    textwidth_in: float,
    colwidth_in: float,
    outer_box_in: float | None = None,
) -> dict[str, Any]:
    """Parse width/height/scale/page options from \\includegraphics[...]{...}."""
    base = outer_box_in if outer_box_in else (textwidth_in if is_star else colwidth_in)
    out: dict[str, Any] = {
        "width_in": base,
        "height_in": None,
        "scale": None,
        "page": 1,
        "has_explicit_size": outer_box_in is not None,
        "keepaspectratio": False,
        "has_width_opt": False,
    }
    if not opt_str:
        return out
    out["keepaspectratio"] = bool(re.search(r"\bkeepaspectratio\b", opt_str))
    m_pg = re.search(r"\bpage\s*=\s*(\d+)", opt_str)
    if m_pg:
        out["page"] = max(1, int(m_pg.group(1)))
    m_w = re.search(r"\bwidth\s*=\s*([0-9.]+)?\s*\\?(textwidth|linewidth|columnwidth|in|cm|mm|pt)\b", opt_str)
    if m_w:
        out["width_in"] = _parse_len_in(m_w.group(1) or "1.0", m_w.group(2), base, textwidth_in, colwidth_in)
        out["has_explicit_size"] = True
        out["has_width_opt"] = True
    m_h = re.search(r"\bheight\s*=\s*([0-9.]+)?\s*\\?(textheight|in|cm|mm|pt)\b", opt_str)
    if m_h:
        unit = m_h.group(2)
        val = float(m_h.group(1) or "1.0")
        out["height_in"] = round(val * 9.0, 2) if unit == "textheight" else _parse_len_in(str(val), unit, base, textwidth_in, colwidth_in)
        out["has_explicit_size"] = True
    m_sc = re.search(r"\bscale\s*=\s*([0-9.]+)", opt_str)
    if m_sc:
        out["scale"] = float(m_sc.group(1))
        out["has_explicit_size"] = True
    return out


def _extract_braced(s: str, start_idx: int) -> str:
    if start_idx < 0:
        return ""
    i = s.find("{", start_idx)
    if i < 0:
        return ""
    depth = 0
    out = []
    for ch in s[i + 1:]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _resolve_graphic_path(search_dirs: list[Path], rel: str) -> Path | None:
    rel_clean = rel.strip().strip('"').strip("'")
    for d in search_dirs:
        p = d / rel_clean
        if p.is_file():
            return p
        for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps"):
            cand = d / (rel_clean + ext)
            if cand.is_file():
                return cand
    return None


def extract_tex_figures(
    tex_path: Path,
    is_two_col: bool = True,
    tex_proj: Any = None,
) -> list[dict[str, Any]]:
    """Extract all \\includegraphics[*] entries from figure/figure*/wrapfigure/captionof blocks across expanded TeX."""
    if tex_proj is not None:
        text_nc = tex_proj.expanded_raw
        search_dirs = list(tex_proj.graphics_paths)
        app_pos = tex_proj.appendix_offset
    else:
        raw = tex_path.read_text(encoding="utf-8", errors="ignore")
        text_nc = re.sub(r"(?<!\\)%.*$", "", raw, flags=re.M)
        search_dirs = [tex_path.parent]
        app_pos = text_nc.find(r"\appendix")

    textwidth = ACL_TEXTWIDTH_IN if is_two_col else NEURIPS_TEXTWIDTH_IN
    colwidth = ACL_COLWIDTH_IN if is_two_col else NEURIPS_TEXTWIDTH_IN

    # Mask inactive \iffalse ... \else branches (keeping any active \else ... \fi branch!)
    from ..tex_utils import _mask_iffalse_preserve_lines, parse_xparse_argspec
    text_scan = _mask_iffalse_preserve_lines(text_nc)
    str_macros: dict[str, str] = dict(getattr(tex_proj, "str_macros", {}) or {}) if tex_proj is not None else {}

    # Map graphics command aliases & nested wrapper macros (fixed-point up to 5 levels deep!) ->
    # full argument signature + (opts_tpl, path_tpl) specs.
    # Supports \let, \newcommand\chart[1] (with/without outer braces), [2][3in] defaults, assets/#1.pdf, \def, and nested wrappers.
    gfx_cmd_meta: dict[str, dict[str, Any]] = {
        "includegraphics": {"n_args": 1, "has_opt1": False, "opt1_default": "", "direct": True, "specs": [("", "#1")]}
    }
    macro_def_spans: list[tuple[int, int]] = []
    raw_macros: list[tuple[str, int, bool, str, str]] = []  # (name, n_args, has_opt1, opt1_default, body)

    def _read_n_braced(src: str, start_pos: int, n_count: int) -> tuple[list[str], int, bool]:
        pos = start_pos
        vals: list[str] = []
        for _ in range(n_count):
            while pos < len(src) and src[pos] in " \t\n":
                pos += 1
            if pos >= len(src) or src[pos] != "{":
                return vals, pos, False
            val = _extract_braced(src, pos)
            vals.append(val)
            pos = pos + len(val) + 2
        return vals, pos, True

    def _expand_gfx_call(src: str, gm: re.Match) -> tuple[list[tuple[str, str]], int]:
        cmd_name = gm.group(1)
        meta = gfx_cmd_meta[cmd_name]
        n_mand = max(0, meta["n_args"] - (1 if meta["has_opt1"] else 0))
        mand_vals, end_pos, ok = _read_n_braced(src, gm.end(), n_mand)
        if not ok:
            return [], gm.end()
        if meta["direct"]:
            return [(gm.group(2) or "", mand_vals[0].strip())], end_pos
        arg_map: dict[int, str] = {}
        if meta["has_opt1"]:
            arg_map[1] = gm.group(2) if gm.group(2) is not None else meta["opt1_default"]
            for idx_m, mv in enumerate(mand_vals, start=2):
                arg_map[idx_m] = mv
        else:
            for idx_m, mv in enumerate(mand_vals, start=1):
                arg_map[idx_m] = mv

        def _subst(tpl: str) -> str:
            return re.sub(r"#(\d)", lambda m: arg_map.get(int(m.group(1)), m.group(0)), tpl)

        expanded = [(_subst(opts_tpl), _subst(path_tpl).strip()) for opts_tpl, path_tpl in meta["specs"]]
        return expanded, end_pos

    def _harvest_macros_from(src: str, record_spans: bool) -> None:
        for lm in re.finditer(r"\\let\s*\\([A-Za-z@]+)\s*=?\\([A-Za-z@]+)\b", src):
            if record_spans:
                macro_def_spans.append((lm.start(), lm.end()))
            if lm.group(2) == "includegraphics":
                gfx_cmd_meta[lm.group(1)] = {"n_args": 1, "has_opt1": False, "opt1_default": "", "direct": True, "specs": [("", "#1")]}
        for nm in re.finditer(
            r"\\(?:re|provide)?newcommand\*?\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))(?:\s*\[(\d+)\](?:\s*\[([^\]]*)\])?)?\s*\{",
            src,
        ):
            cmd_nm = nm.group(1) or nm.group(2)
            mbody = _extract_braced(src, nm.end() - 1)
            if record_spans:
                macro_def_spans.append((nm.start(), nm.end() + len(mbody) + 1))
            n_args = int(nm.group(3)) if nm.group(3) else 0
            has_opt1 = nm.group(4) is not None
            opt1_default = nm.group(4) or ""
            raw_macros.append((cmd_nm, n_args, has_opt1, opt1_default, mbody))
        for dm in re.finditer(r"\\def\s*\\([A-Za-z@]+)([^{]*)\{", src):
            mbody = _extract_braced(src, dm.end() - 1)
            if record_spans:
                macro_def_spans.append((dm.start(), dm.end() + len(mbody) + 1))
            p_nums = [int(x) for x in re.findall(r"#(\d)", dm.group(2))]
            raw_macros.append((dm.group(1), max(p_nums) if p_nums else 0, False, "", mbody))
        for xm in re.finditer(
            r"\\(?:New|Renew|Provide|Declare)DocumentCommand\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))\s*\{([^{}]*)\}\s*\{",
            src,
        ):
            cmd_nm = xm.group(1) or xm.group(2)
            mbody = _extract_braced(src, xm.end() - 1)
            if record_spans:
                macro_def_spans.append((xm.start(), xm.end() + len(mbody) + 1))
            n_args, has_opt1, opt1_def = parse_xparse_argspec(xm.group(3))
            raw_macros.append((cmd_nm, n_args, has_opt1, opt1_def, mbody))

    local_sty_defs = getattr(tex_proj, "local_sty_defs", "") if tex_proj is not None else ""
    if local_sty_defs:
        _harvest_macros_from(local_sty_defs, record_spans=False)
    _harvest_macros_from(text_scan, record_spans=True)

    # Fixed-point resolution: expands 2+ level nested wrappers (\newcommand\myfig[1]{\img{#1}})
    for _pass in range(5):
        added_any = False
        cur_re = re.compile(
            r"\\(" + "|".join(re.escape(c) for c in sorted(gfx_cmd_meta.keys(), key=len, reverse=True)) + r")(?![A-Za-z@])\*?\s*(?:\[([^\]]*)\])?"
        )
        for cmd_nm, n_args, has_opt1, opt1_default, mbody in raw_macros:
            if cmd_nm in gfx_cmd_meta:
                continue
            resolved_specs: list[tuple[str, str]] = []
            for gm_in in cur_re.finditer(mbody):
                exp_list, _ = _expand_gfx_call(mbody, gm_in)
                resolved_specs.extend(exp_list)
            if resolved_specs:
                gfx_cmd_meta[cmd_nm] = {
                    "n_args": n_args, "has_opt1": has_opt1, "opt1_default": opt1_default, "direct": False, "specs": resolved_specs
                }
                added_any = True
        if not added_any:
            break

    def _in_macro_def(abs_pos: int) -> bool:
        return any(s <= abs_pos < e for s, e in macro_def_spans)

    gfx_cmd_re = re.compile(
        r"\\(" + "|".join(re.escape(c) for c in sorted(gfx_cmd_meta.keys(), key=len, reverse=True)) + r")(?![A-Za-z@])\*?\s*(?:\[([^\]]*)\])?"
    )

    figs: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    fig_idx = 0

    def _scan_body(body: str, base_offset: int, env: str, is_star: bool, zone: str, caption: str, label: str) -> None:
        # Detect enclosing \resizebox{width}{...}, \scalebox{factor}{...}, or minipage width hints
        outer_w: float | None = None
        outer_scale: float = 1.0
        m_rb = re.search(r"\\resizebox\s*\{\s*([0-9.]+)?\s*\\?(textwidth|linewidth|columnwidth|in|cm|mm|pt)\s*\}", body)
        if m_rb:
            outer_w = _parse_len_in(m_rb.group(1) or "1.0", m_rb.group(2), textwidth if is_star else colwidth, textwidth, colwidth)
        m_sb = re.search(r"\\scalebox\s*\{\s*([0-9.]+)\s*\}", body)
        if m_sb:
            try:
                outer_scale = float(m_sb.group(1))
            except ValueError:
                outer_scale = 1.0
        m_mp = re.search(r"\\begin\{(?:minipage|subfigure)\}(?:\[[^\]]*\])?\{\s*([0-9.]+)?\s*\\?(textwidth|linewidth|columnwidth)\s*\}", body)
        if m_mp and outer_w is None:
            outer_w = _parse_len_in(m_mp.group(1) or "1.0", m_mp.group(2), textwidth if is_star else colwidth, textwidth, colwidth)

        for gm in gfx_cmd_re.finditer(body):
            abs_start = base_offset + gm.start()
            if _in_macro_def(abs_start):
                continue
            expanded, end_pos = _expand_gfx_call(body, gm)
            if not expanded:
                continue
            abs_span = (abs_start, base_offset + end_pos)
            if abs_span in seen_spans:
                continue
            seen_spans.add(abs_span)
            for opt, rel in expanded:
                if not rel or "#" in rel:
                    continue
                if "\\" in rel and str_macros:
                    rel = re.sub(r"\\([A-Za-z@]+)(?:\{\})?", lambda mm: str_macros.get(mm.group(1), mm.group(0)), rel)
                resolved = _resolve_graphic_path(search_dirs, rel)
                gopts = _parse_graphics_opts(opt, is_star, textwidth, colwidth, outer_box_in=outer_w)
                loc = tex_proj.locate_offset(abs_start) if tex_proj is not None else ""
                figs.append({
                    "index": fig_idx,
                    "label": label,
                    "zone": zone,
                    "env": env,
                    "rel_path": rel,
                    "resolved_path": str(resolved) if resolved else None,
                    "ext": resolved.suffix.lower() if resolved else Path(rel).suffix.lower(),
                    "width_in": gopts["width_in"],
                    "height_opt_in": gopts["height_in"],
                    "scale_opt": gopts["scale"],
                    "outer_scale": outer_scale,
                    "has_explicit_size": gopts["has_explicit_size"],
                    "has_width_opt": gopts["has_width_opt"],
                    "keepaspectratio": gopts["keepaspectratio"],
                    "pdf_page": gopts["page"],
                    "source_loc": loc,
                    "caption_preview": re.sub(r"\s+", " ", caption).strip()[:160],
                })

    # 1. Standard figure / figure* / wrapfigure / SCfigure environments
    for m in re.finditer(r"\\begin\{(figure\*?|wrapfigure|SCfigure\*?)\}(.*?)\\end\{\1\}", text_scan, re.S):
        fig_idx += 1
        env, body = m.group(1), m.group(2)
        is_star = env.endswith("*")
        zone = "appendix" if (app_pos != -1 and m.start() > app_pos) else "main"
        caption = _extract_braced(body, body.find(r"\caption")) if r"\caption" in body else ""
        lab_m = re.search(r"\\label\{([^}]+)\}", body)
        label = lab_m.group(1) if lab_m else f"fig_{fig_idx}"
        _scan_body(body, m.start(2), env, is_star, zone, caption, label)

    # 2. Catch stray \includegraphics (or alias) outside figure envs (e.g. inside \captionof{figure})
    doc_start = text_scan.find(r"\begin{document}")
    for gm in gfx_cmd_re.finditer(text_scan):
        if _in_macro_def(gm.start()):
            continue
        if doc_start != -1 and gm.start() < doc_start:
            continue
        expanded, end_pos = _expand_gfx_call(text_scan, gm)
        if not expanded:
            continue
        span = (gm.start(), end_pos)
        if span in seen_spans:
            continue
        fig_idx += 1
        zone = "appendix" if (app_pos != -1 and gm.start() > app_pos) else "main"
        ctx_win = text_scan[max(0, gm.start() - 250):min(len(text_scan), end_pos + 450)]
        cap = _extract_braced(ctx_win, ctx_win.find(r"\caption")) if r"\caption" in ctx_win else ""
        _scan_body(text_scan[max(0, gm.start() - 40):end_pos + 2], max(0, gm.start() - 40), "inline_graphics", False, zone, cap, f"inline_{fig_idx}")

    return figs


def lint_one_figure_pdf(
    pdf_path: Path,
    width_in: float,
    caption: str,
    ref_df: pd.DataFrame,
    pdf_page: int = 1,
    height_opt_in: float | None = None,
    scale_opt: float | None = None,
    has_explicit_size: bool = True,
    outer_scale: float = 1.0,
    has_width_opt: bool = False,
    keepaspectratio: bool = False,
) -> dict[str, Any]:
    """Run directional 25 figlint metrics + anti-bypass + zlab Figure Guide checks on one figure PDF."""
    doc = pymupdf.open(pdf_path)
    p_idx = min(max(0, pdf_page - 1), len(doc) - 1)
    page = doc[p_idx]

    # Resolve physical scale accurately from scale= / height= / width= / keepaspectratio / outer \scalebox
    if scale_opt is not None and scale_opt > 0:
        scale = float(scale_opt)
    elif has_width_opt and height_opt_in is not None and height_opt_in > 0 and keepaspectratio:
        sw = width_in * 72.0 / max(1e-3, page.rect.width)
        sh = height_opt_in * 72.0 / max(1e-3, page.rect.height)
        scale = min(sw, sh)
    elif height_opt_in is not None and height_opt_in > 0 and not has_width_opt:
        scale = height_opt_in * 72.0 / max(1e-3, page.rect.height)
    elif not has_explicit_size:
        scale = 1.0
    else:
        scale = width_in * 72.0 / max(1e-3, page.rect.width)

    if outer_scale > 0 and outer_scale != 1.0:
        scale *= outer_scale
    eff_width_in = round(page.rect.width * scale / 72.0, 2)

    f = vector_features(page, page.rect, scale)
    contrast_spans = f.pop("_contrast_spans", [])
    clip_origin = f.pop("_clip_origin", (0.0, 0.0))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = tf.name
    try:
        img = render(page, page.rect, scale, tmp_png)
        f.update(pixel_features(img))
        contrast_res = check_ring_text_contrast(img, contrast_spans, clip_origin, scale, min_ratio=3.0)
        # Count all low-contrast characters before truncating diagnostic examples.
        f["text_chars"] -= contrast_res["n_low_chars"]
    finally:
        if os.path.exists(tmp_png):
            os.unlink(tmp_png)
    doc.close()

    ftype = _infer_figure_type_from_geometry(f, caption)
    is_target_vec = (float(f.get("raster_frac", 0.0)) < 0.30) and (int(f.get("text_chars", 0)) >= 20)

    r = ref_df[(ref_df.group == "ref") & (ref_df.ftype.isin(["plot"] if ftype == "plot" else ["diagram", "mixed"]))]
    vec_ok = (r.raster_frac < 0.3) & (r.text_chars >= 20)

    metric_rows = []
    outside = []
    n_compared = 0
    for col, label, dim, vec, bad_dir in METRICS:
        if vec and not is_target_vec:
            continue
        s = r[vec_ok] if vec else r
        s = s[s[col].notna()]
        v = float(f.get(col, np.nan))
        if np.isnan(v) or len(s) < 10:
            continue
        w = 1.0 / s.groupby("paper")[col].transform("size").values
        q10, q50, q90 = (float(wquantile(s[col].values, w, q)) for q in (0.1, 0.5, 0.9))
        pct = float((w * (s[col].values < v)).sum() / w.sum() * 100.0)
        is_out = (
            (bad_dir == "high" and v > q90)
            or (bad_dir == "low" and v < q10)
            or (bad_dir == "both" and (v < q10 or v > q90))
        )
        side = "high" if (v > q90 and bad_dir in ("high", "both")) else ("low" if (v < q10 and bad_dir in ("low", "both")) else "ok")
        n_compared += 1
        row = {
            "col": col, "label": label, "dim": dim, "direction": bad_dir,
            "value": round(v, 3),
            "p10": round(q10, 3), "p50": round(q50, 3), "p90": round(q90, 3),
            "pct": round(pct, 1),
            "outside": is_out,
            "side": side,
        }
        metric_rows.append(row)
        if is_out:
            outside.append(row)

    # Extra zlab Figure Guide, annotation overload, & anti-bypass checks
    zlab_fig_flags = []
    raster_frac = float(f.get("raster_frac", 0.0))
    text_chars = int(f.get("text_chars", 0))
    n_invis = int(f.get("n_invisible_chars", 0))
    white_bg = float(f.get("white_bg_frac", 0.0))
    n_paths = int(f.get("n_paths", 0))

    if float(f.get("ink_cov", 1.0)) < 0.005 and text_chars == 0 and n_paths == 0 and raster_frac < 0.01:
        zlab_fig_flags.append({
            "rule": "FG.blank_figure",
            "severity": "FAIL",
            "message": "Figure PDF appears completely blank (ink_cov < 0.5%, 0 text, 0 paths, 0 images; 312 reference figures have min ink_cov=6.1%).",
        })
    if n_invis >= 10:
        zlab_fig_flags.append({
            "rule": "FG.invisible_text",
            "severity": "FAIL",
            "message": f"Figure PDF contains {n_invis} invisible text character(s) (render mode Tr=3 / opacity=0); invisible text layers are excluded from vector audits.",
        })
    if raster_frac >= 0.70 and text_chars < 20:
        # Chart/plot PNGs wrapped in PDF have white chart backgrounds (>=35% near-white) or plot classification -> FAIL;
        # genuine photographic/qualitative CV images (low white bg, diagram) -> WARN instead of false-FAIL.
        is_wrapped_chart = (ftype == "plot") or (white_bg >= 0.35)
        zlab_fig_flags.append({
            "rule": "FG.raster_wrapped",
            "severity": "FAIL" if is_wrapped_chart else "WARN",
            "message": (
                f"PDF figure is {raster_frac*100:.0f}% embedded raster image with <20 visible text chars "
                + ("(export true vector PDF instead of wrapping a chart PNG in PDF)." if is_wrapped_chart else "(photographic/raster diagram; verify resolution and legibility).")
            ),
        })
    elif ftype == "plot" and raster_frac < 0.30 and text_chars < 20 and n_paths >= 30:
        zlab_fig_flags.append({
            "rule": "FG.outlined_text",
            "severity": "WARN",
            "message": f"Vector plot has <20 visible text chars ({n_paths} paths; 97.5% of 312 oral plots have >=84 text chars); text may be converted to outlines, preventing font/word/abbr audit.",
        })
    if not is_target_vec and n_compared < 15 and not any(zf["rule"] in ("FG.raster_wrapped", "FG.invisible_text") for zf in zlab_fig_flags):
        zlab_fig_flags.append({
            "rule": "FG.low_vector_coverage",
            "severity": "WARN",
            "message": f"Only {n_compared}/25 visual metrics auditable (raster={raster_frac*100:.0f}%, visible_chars={text_chars}); vector typography/line checks skipped.",
        })

    main_font = str(f.get("main_font", "") or "").lower()
    if any(sf in main_font for sf in SERIF_FONTS):
        zlab_fig_flags.append({
            "rule": "FG.font",
            "severity": "WARN",
            "message": f"Figure dominant font '{main_font}' looks serif; zlab Figure Guide recommends sans-serif (Arial/Helvetica).",
        })
    font_min = f.get("font_min", np.nan)
    if not np.isnan(font_min) and font_min < 5.0:
        zlab_fig_flags.append({
            "rule": "FG.font_size",
            "severity": "WARN",
            "message": f"Smallest figure text (p2) is {font_min:.1f}pt at {eff_width_in}in printed width (hard to read at 100% zoom; target >=6pt).",
        })
    aspect = float(f.get("width_in", 1.0)) / max(1e-3, float(f.get("height_in", 1.0)))
    if ftype == "plot" and aspect < 1.05:
        zlab_fig_flags.append({
            "rule": "FG.aspect",
            "severity": "INFO",
            "message": f"Plot aspect ratio is {aspect:.2f} (w/h); zlab Figure Guide recommends landscape (wider than tall).",
        })
    n_int_nums = int(f.get("n_interior_num_labels", 0))
    int_num_dens = float(f.get("interior_num_labels_per_in2", 0.0))
    if ftype == "plot" and (n_int_nums >= 24 or int_num_dens >= 2.2):
        zlab_fig_flags.append({
            "rule": "FG.num_labels",
            "severity": "WARN",
            "message": f"Dense interior numeric labels ({n_int_nums} numbers inside plot area, {int_num_dens:.1f}/in^2); avoid stamping numbers on every bar/point (let trends speak).",
        })
    n_words_fig = int(f.get("words", 0))
    n_nums_fig = int(f.get("n_numbers_total", 0))
    dot_abbrs = list(f.get("dot_abbrs", []))
    # Calibrated on 101 pre-2022 papers (paper-mean P50=52w/11 nums, P90=105w/38 nums)
    if n_words_fig > 110:
        zlab_fig_flags.append({
            "rule": "FG.fig_words",
            "severity": "WARN",
            "message": f"High text count inside figure ({n_words_fig} words > 110w; pre-2022 paper-mean median=52w, P90=105w); let layout speak and move prose to text.",
        })
    if ftype == "plot" and n_nums_fig > 42:
        zlab_fig_flags.append({
            "rule": "FG.fig_nums",
            "severity": "WARN",
            "message": f"High total number count inside plot ({n_nums_fig} numbers > 42; pre-2022 paper-mean median=11, P90=38); trim redundant tick/bar annotations.",
        })
    if len(dot_abbrs) >= 2:
        uniq_dots = sorted(set(dot_abbrs))
        zlab_fig_flags.append({
            "rule": "FG.fig_abbr",
            "severity": "WARN",
            "message": f"Truncated dot-abbreviations inside figure ({len(dot_abbrs)}x: {', '.join(uniq_dots[:10])}; pre-2022 median=0.0, P90=1.5); use plain short words instead of chopped stems.",
        })
    # Calibrated on 513 pre-2022 figures (19,107 spans): P90=0 low-contrast rate (WCAG sRGB luminance < 3.0)
    if contrast_res["n_low_contrast"] >= 1:
        top_lc = contrast_res["low_contrast_labels"][:4]
        lc_str = ", ".join(
            f"'{x['text']}' at ({x['pos_pt'][0]:.0f},{x['pos_pt'][1]:.0f}) {x['fg']} on {x['bg']} ({x['contrast']:.2f}:1)"
            for x in top_lc
        )
        zlab_fig_flags.append({
            "rule": "FG.contrast",
            "severity": "WARN",
            "message": f"Low-contrast figure text (<3.0:1 WCAG luminance on outer ring; {contrast_res['n_low_contrast']}/{contrast_res['n_measurable']} measurable spans): {lc_str}. Darken text or background for legibility.",
        })
    # Calibrated on 469 pre-2022 figures (P90=0, P95=1): dashboard/Notion-style colored left accent bars in diagrams
    n_card_bars = int(f.get("n_card_accent_bars", 0))
    if ftype == "diagram" and n_card_bars >= 3:
        zlab_fig_flags.append({
            "rule": "FG.card_style",
            "severity": "WARN",
            "message": f"Diagram contains {n_card_bars} vertical colored left-accent card bars (pre-2022 P90=0, P95=1); prefer clean classic academic schematic layout over web/Notion card styling.",
        })

    return {
        "ftype": ftype,
        "width_in": round(float(f.get("width_in", eff_width_in)), 2),
        "height_in": round(float(f.get("height_in", 0.0)), 2),
        "aspect": round(aspect, 2),
        "main_font": main_font,
        "font_med": round(float(f.get("font_med", np.nan)), 2) if not np.isnan(f.get("font_med", np.nan)) else None,
        "font_min": round(float(font_min), 2) if not np.isnan(font_min) else None,
        "n_chrom_colors_vec": int(f.get("n_chrom_colors_vec", 0)),
        "vivid_frac_ink": round(float(f.get("vivid_frac_ink", 0.0)), 3),
        "n_words": n_words_fig,
        "n_numbers_total": n_nums_fig,
        "num_share_pct": float(f.get("num_share_pct", 0.0)),
        "dot_abbrs": dot_abbrs,
        "n_interior_num_labels": n_int_nums,
        "interior_num_labels_per_in2": int_num_dens,
        "n_low_contrast_labels": contrast_res["n_low_contrast"],
        "low_contrast_labels": contrast_res["low_contrast_labels"],
        "n_card_accent_bars": n_card_bars,
        "raster_frac": round(raster_frac, 3),
        "text_chars": text_chars,
        "low_contrast_chars": contrast_res["n_low_chars"],
        "n_outside": len(outside),
        "n_total": n_compared,
        "outside_metrics": outside,
        "all_metrics": metric_rows,
        "zlab_fig_flags": zlab_fig_flags,
    }


def check_cross_figure_consistency(figures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect visual style fragmentation across a paper's main-body figures."""
    flags: list[dict[str, Any]] = []
    valid = [fg for fg in figures if fg.get("zone") == "main" and fg.get("main_font") and fg.get("font_med") is not None]
    if len(valid) < 2:
        return flags

    def _norm_font(fn: str) -> str:
        fn = fn.lower()
        if any(k in fn for k in ("helvet", "arial", "nimbus", "inter", "dejavusans", "liberation")):
            return fn.split("-")[0]
        return fn

    fonts = {_norm_font(fg["main_font"]) for fg in valid if fg.get("main_font")}
    if len(fonts) >= 2:
        detail = ", ".join(f"{Path(fg['rel_path']).name}:{fg['main_font']}" for fg in valid)
        flags.append({
            "rule": "FG.cons.font",
            "severity": "WARN",
            "message": f"Inconsistent font families across main-body figures ({len(fonts)} distinct: {sorted(fonts)}; {detail}). Standardize on one sans-serif font.",
        })

    fmeds = [(Path(fg["rel_path"]).name, fg["font_med"]) for fg in valid if fg.get("font_med")]
    if len(fmeds) >= 2:
        lo_n, lo_v = min(fmeds, key=lambda x: x[1])
        hi_n, hi_v = max(fmeds, key=lambda x: x[1])
        if (hi_v - lo_v) >= 2.5 or (lo_v > 0 and hi_v / lo_v >= 1.45):
            flags.append({
                "rule": "FG.cons.size",
                "severity": "WARN",
                "message": f"Large printed median font-size mismatch across main-body figures: {lo_n} ({lo_v:.1f}pt) vs {hi_n} ({hi_v:.1f}pt). Unify typography scale.",
            })

    # Palette consistency across plots (INFO/observational per LOO calibration)
    plots = [fg for fg in valid if fg.get("ftype") == "plot"]
    if len(plots) >= 2:
        vivs = [(Path(fg["rel_path"]).name, fg.get("vivid_frac_ink", 0.0)) for fg in plots]
        v_lo = min(vivs, key=lambda x: x[1])
        v_hi = max(vivs, key=lambda x: x[1])
        cols = [(Path(fg["rel_path"]).name, fg.get("n_chrom_colors_vec", 0)) for fg in plots]
        c_lo = min(cols, key=lambda x: x[1])
        c_hi = max(cols, key=lambda x: x[1])
        if (v_hi[1] - v_lo[1]) >= 0.30 or (c_hi[1] - c_lo[1]) >= 12:
            flags.append({
                "rule": "FG.cons.color",
                "severity": "INFO",
                "message": (
                    f"Palette vividness/color spread across main plots: {v_lo[0]} ({v_lo[1]*100:.0f}% vivid, {c_lo[1]} colors) "
                    f"vs {v_hi[0]} ({v_hi[1]*100:.0f}% vivid, {c_hi[1]} colors)."
                ),
            })

    return flags


def run_figlint_on_paper(
    tex_path: Path | None,
    pdf_path: Path | None,
    is_two_col: bool = True,
    ref_csv: Path | None = None,
    tex_proj: Any = None,
    parsed: Any = None,
) -> dict[str, Any]:
    """Run Pillar 1 (Figure Lint + cross-figure consistency + PDF reconciliation)."""
    feat_csv = ref_csv or DEFAULT_REF_CSV
    if not feat_csv.exists():
        return {
            "status": "ERROR",
            "error": f"Reference features CSV not found at {feat_csv}",
            "n_figures_checked": 0,
            "counts": {"total": 0, "main_fail": 0, "main_warn": 0, "main_pass": 0, "missing": 0, "error": 0, "appendix": 0},
            "figures": [],
            "consistency_flags": [],
            "pdf_reconciliation_warnings": [],
        }
    ref_df = pd.read_csv(feat_csv)

    has_tex = (tex_proj is not None) or (tex_path is not None and tex_path.exists())
    tex_figs = extract_tex_figures(tex_path, is_two_col=is_two_col, tex_proj=tex_proj) if has_tex else []

    results = []
    for fg in tex_figs:
        item = dict(fg)
        item["blocks_gate"] = (fg["zone"] == "main")
        rp = Path(fg["resolved_path"]) if fg["resolved_path"] else None
        if rp is None or not rp.exists():
            item["status"] = "MISSING"
            item["error"] = f"Graphic file not found: {fg['rel_path']}"
            results.append(item)
            continue
        if rp.suffix.lower() != ".pdf":
            item["status"] = "RASTER_ONLY" if fg["zone"] == "main" else "INFO"
            item["zlab_fig_flags"] = [{
                "rule": "FG.vector",
                "severity": "FAIL" if fg["zone"] == "main" else "INFO",
                "message": f"Included figure '{fg['rel_path']}' is raster ({rp.suffix}); zlab Figure Guide requires vector PDF for plots/diagrams.",
            }]
            results.append(item)
            continue
        try:
            lint_res = lint_one_figure_pdf(
                rp,
                fg["width_in"],
                fg["caption_preview"],
                ref_df,
                pdf_page=fg.get("pdf_page", 1),
                height_opt_in=fg.get("height_opt_in"),
                scale_opt=fg.get("scale_opt"),
                has_explicit_size=fg.get("has_explicit_size", True),
                outer_scale=fg.get("outer_scale", 1.0),
                has_width_opt=fg.get("has_width_opt", False),
                keepaspectratio=fg.get("keepaspectratio", False),
            )
            item.update(lint_res)
            has_hard_flag = any(zf["severity"] == "FAIL" for zf in lint_res["zlab_fig_flags"])
            has_warn_flag = any(zf["severity"] == "WARN" for zf in lint_res["zlab_fig_flags"])
            if fg["zone"] == "appendix":
                # Per policy: Appendix figures are informational only and never block main pass gate
                item["status"] = "INFO" if (lint_res["n_outside"] >= 7 or has_hard_flag or has_warn_flag) else "PASS"
            else:
                item["status"] = (
                    "FAIL" if (lint_res["n_outside"] >= 7 or has_hard_flag)
                    else ("WARN" if (lint_res["n_outside"] >= 5 or has_warn_flag) else "PASS")
                )
        except Exception as e:
            item["status"] = "ERROR"
            item["error"] = str(e)
        results.append(item)

    consistency_flags = check_cross_figure_consistency(results)

    # Reconcile TeX \includegraphics count against compiled PDF main figure captions (catches TikZ/macro/PDF-only blind spots!)
    pdf_recon_warns: list[str] = []
    pdf_main_fig_caps = [c for c in (parsed.captions if parsed else []) if c.zone == "main_core" and c.kind == "figure"]
    tex_main_figs = [r for r in results if r.get("zone") == "main"]
    if not has_tex and pdf_main_fig_caps:
        pdf_recon_warns.append(
            f"PDF-only mode: compiled PDF contains {len(pdf_main_fig_caps)} main-body figure caption(s), "
            "but single-figure vector/style auditing requires LaTeX source (\\includegraphics); checking rendered PDF figure text stats only."
        )
    elif has_tex and len(pdf_main_fig_caps) > len(tex_main_figs):
        pdf_recon_warns.append(
            f"Compiled PDF has {len(pdf_main_fig_caps)} main-body figure caption(s) vs {len(tex_main_figs)} \\includegraphics in LaTeX "
            "(remaining figure(s) may be TikZ/pgfplots or inside unexpanded macros)."
        )

    counts = {
        "total": len(results),
        "main_total": len(tex_main_figs),
        "main_fail": sum(1 for r in tex_main_figs if r.get("status") in ("FAIL", "RASTER_ONLY", "MISSING", "ERROR")),
        "main_warn": sum(1 for r in tex_main_figs if r.get("status") == "WARN"),
        "main_pass": sum(1 for r in tex_main_figs if r.get("status") == "PASS"),
        "missing": sum(1 for r in results if r.get("status") == "MISSING"),
        "error": sum(1 for r in results if r.get("status") == "ERROR"),
        "appendix": sum(1 for r in results if r.get("zone") == "appendix"),
        "pdf_main_captions": len(pdf_main_fig_caps),
    }
    return {
        "status": "OK" if has_tex else "PDF_ONLY_PARTIAL",
        "reference": "312 top-tier ML Oral benchmark figures (LOO one-sided calibrated; 3.8% false-FAIL on liked Oral figs)",
        "n_figures_checked": sum(1 for r in results if r.get("status") not in ("MISSING", "ERROR")),
        "counts": counts,
        "figures": results,
        "consistency_flags": consistency_flags,
        "pdf_reconciliation_warnings": pdf_recon_warns,
    }
