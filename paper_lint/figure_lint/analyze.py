"""Reference metric definitions and weighted quantile helper for Figure Lint."""
from __future__ import annotations

import numpy as np

METRICS = [
    # (column, label, dimension, vector-only, bad_direction: 'high'|'low'|'both')
    # One-sided vs two-sided directions calibrated via LOO on 312 liked Oral figures
    # (drops false-FAIL rate on liked Oral figures from 26.3% to 3.8% at >=7 outside).
    ("n_chrom_colors_vec", "distinct chromatic colours (vector)", "colour", True, "high"),
    ("n_hues", "hue families (>3% of coloured px)", "colour", False, "high"),
    ("vivid_frac_ink", "share of ink that is vivid (S>0.55)", "colour", False, "high"),
    ("tint_fill_frac", "area of tinted light fills", "colour", False, "high"),
    ("frac_colored_text", "share of text in colour", "colour", True, "high"),
    ("dark_ink_chroma", "chroma of darkest ink (0 = pure black)", "colour", False, "high"),
    ("fill_alpha_lt1", "share of shapes with transparency", "colour", True, "high"),
    ("font_med", "median font size (pt, printed)", "type", True, "both"),
    ("font_min", "smallest font size p2 (pt)", "type", True, "low"),
    ("font_max", "largest font size p98 (pt)", "type", True, "high"),
    ("n_font_sizes", "distinct font sizes (>2% of chars)", "type", True, "high"),
    ("n_font_families", "font families", "type", True, "high"),
    ("frac_bold", "share of text in bold", "type", True, "high"),
    ("stroke_w_med", "median stroke width (pt, length-weighted)", "line", True, "both"),
    ("stroke_w_p90", "p90 stroke width (pt)", "line", True, "high"),
    ("n_stroke_widths", "distinct stroke widths", "line", True, "high"),
    ("frac_len_thick", "share of stroke length > 1 pt", "line", True, "high"),
    ("frac_dashed", "share of dashed strokes", "line", True, "high"),
    ("n_rounded", "rounded rectangles", "layout", True, "high"),
    ("frac_rounded_of_boxes", "rounded share of all boxes", "layout", True, "high"),
    ("ink_cov", "ink coverage", "layout", False, "both"),
    ("white_cells", "empty 0.1in cells (whitespace)", "layout", False, "both"),
    ("edge_per_in2", "edge pixels per in2 (visual detail)", "layout", False, "both"),
    ("words_per_in2", "words per in2", "content", True, "high"),
    ("frac_lines_ge6words", "share of text lines with >=6 words", "content", True, "high"),
]


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, x))
