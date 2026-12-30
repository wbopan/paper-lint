"""Unified PDF-to-PDF structured parser for academic papers (1-column and 2-column).

Designed for apples-to-apples statistical analysis between compiled target PDFs
(including ACL [review] drafts with margin line numbers) and pre-2022
NeurIPS / ICML / ACL / EMNLP / OSDI / NSDI conference proceedings PDFs.

Key guarantees:
1. Filters margin line numbers (ACL/ICLR/NeurIPS review drafts) and running headers/footers
   at the SPAN level before reconstructing lines and paragraphs.
2. Separates Abstract, Main Body (Core Sections 1..Conclusion), Post-Conclusion
   (Limitations/Ethics/Acknowledgments/Checklist), References, and Appendix cleanly.
3. Separates Body Prose Paragraphs from Captions, Tables, Figures, Display Equations,
   Footnotes, and Code Listings so table/figure numbers never pollute prose statistics.
4. Preserves per-span typography (monospace/code font, bold, italic, font size) and
   exact rendered line geometry (lines per paragraph, last-line words for widow checks).
"""
from __future__ import annotations

import collections
import dataclasses
import math
import re
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf

from .layout import BIBLIOGRAPHY

MONO_PAT = re.compile(
    r"(mono|nimbusmon|monl|courier|cmtt|txtt|lmtt|ectt|t1xtt|inconsolata|zi4|beramono|consolas|pcr[rb]|qcr|bvm[rb]|fvmr|tt\d|fixed|typewriter|luximono|sourcecode)",
    re.I,
)
MATH_FONT_PAT = re.compile(r"^(cmmi|cmsy|cmex|msam|msbm|eu|txmi|txsy|pxmi|pxsy|rtxmi|rtxr|zplm|newtxmath|stix.*math|symbol|mt2)", re.I)

CAPTION_START_RE = re.compile(
    r"^\s*(Figure|Fig\.|Table|Tab\.|Algorithm|Listing)\s*([A-Z]?\d+[a-z]?)\s*[:.\-—–]?",
    re.I,
)
SECTION_HEAD_RE = re.compile(r"^(\d+(?:\.\d+)*|[IVX]+\.?|[A-Z](?:\.\d+)*)\.?\s+([A-Z0-9].{1,120})$")
INTRO_UNNUM_RE = re.compile(r"^(?:(?:1|I)\.?\s+)?Introduction\s*$", re.I)
REF_HEAD_RE = re.compile(r"^(?:(?:\d+\.?\s+)?)(References|Bibliography)\s*$", re.I)
# Complete prose such as "See [1, 2, 3]." can be shorter and more
# digit-heavy than the usual paragraph and equation filters expect.
CITATION_SENTENCE_RE = re.compile(r"^[A-Z][A-Za-z ,'-]+\s+\[\d+(?:\s*[,;–-]\s*\d+)*\][.!?]$")
NUMBERED_ENTRY_RE = re.compile(r"^\[(\d{1,3})\]\s+\S")
APP_EXPLICIT_RE = re.compile(
    r"^(?:(?:\d+\.?\s+)?(?:Appendix|Appendices|Supplementary\s+Materials?|Supplemental\s+Materials?))(?:\s+.*|\s*[:.\-].*)?$",
    re.I,
)
APP_HEAD_RE = re.compile(
    r"^(?:(?i:Appendix|Appendices|Supplementary\s+Materials?|Supplemental\s+Materials?)(?:\s+.*|\s*[:.\-].*)?|A(?:\.\d+)*\.\s+[A-Z][A-Za-z0-9\s\-:&,/]{2,70})$"
)
POST_CONCL_RE = re.compile(
    r"^(?:(?:\d+\.?\s+)?)(Limitations?|Ethics(?:\s+(?:Statement|Considerations?|and\s+Broader\s+Impact))?|Ethical\s+Considerations?|Broader\s+Impact|Impact\s+Statement|Societal\s+Impacts?|Reproducibility(?:\s+Statement)?|Acknowledg(?:e)?ments?(?:\s+(?:and|&)\s+.+)?|Funding Transparency Statement|Checklist|NeurIPS\s+Paper\s+Checklist)\s*$",
    re.I,
)
ABSTRACT_HEAD_RE = re.compile(r"^Abstract\s*$", re.I)
CONCL_HEAD_RE = re.compile(r"^(?:\d+\.?\s+)?(Conclusions?(?:\s+and\s+\w+(?:\s+\w+)?)?|Discussion(?:\s+and\s+Conclusions?)?|Summary)\s*$", re.I)


_LIGATURE_MAP = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
    "\ufb05": "ft", "\ufb06": "st", "\u00a0": " ",
})


def _norm_ligatures(s: str) -> str:
    return s.translate(_LIGATURE_MAP)


@dataclasses.dataclass
class CleanLine:
    page: int
    col: int  # 0 for single-col / full-width, 0=left / 1=right for 2-col
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    dom_size: float
    max_size: float
    dom_font: str
    is_bold_all: bool
    is_italic_all: bool
    is_mono_all: bool
    total_chars: int
    mono_chars: int
    bold_chars: int
    italic_chars: int
    # Spans detail for precise inline bold / mono extraction
    spans: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    in_footnote: bool = False


_DOT_ABBR_IGNORE = {
    "fig.", "figs.", "tab.", "tabs.", "eq.", "eqs.", "sec.", "secs.", "app.", "no.", "vol.",
    "dr.", "prof.", "mr.", "ms.", "vs.", "al.", "etc.", "cf.", "st.", "inc.", "ltd.", "corp.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
}
_DOT_ABBR_COMMON_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "not", "all", "one", "two", "use", "used",
    "our", "are", "was", "has", "had", "can", "may", "more", "most", "than", "also", "only", "each",
    "both", "into", "over", "time", "rate", "pass", "mean", "base", "full", "main", "best", "test",
    "task", "code", "data", "cost", "size", "type", "name", "mode", "step", "rank", "loss", "gain",
    "drop", "sets", "runs", "rows", "cols", "seed", "pool", "tree", "wiki", "solo", "hub", "flat",
    "peer", "arm", "arms", "cap", "log", "logs", "file", "text", "word", "line", "page", "item",
    "case", "work", "plan", "true", "none", "zero", "high", "low", "top", "bot", "raw", "new",
    "old", "yes", "out", "off", "end", "sum", "gap", "cut", "hit", "run", "set", "map", "key",
    "grader", "limits", "waves", "bands", "failed", "verify", "memory", "model", "score", "scores",
    "valid", "total", "error", "errors", "table", "figure", "value", "values", "graph", "layer",
    "state", "nodes", "edges", "input", "output", "train", "check", "world", "agent", "agents",
    "tasks", "steps", "terms", "rules", "files", "posts", "turns", "times", "hours", "mins",
}
_DOT_ABBR_RE = re.compile(r"\b([A-Za-z]{2,6}\.)(?!\d)")
_FIG_NUM_RE = re.compile(r"(?:[+\-−±~≈<>≤≥$])?\b\d+(?:,\d{3})*(?:\.\d+)?[%×xXKkMm]?")


def find_truncated_dot_abbrs(text: str) -> list[str]:
    """Detect truncated word-stem dot abbreviations like Usab., Real., Diff., Fin., Mfg., Tech., Abst., Tok."""
    out = []
    for m in _DOT_ABBR_RE.finditer(text):
        tok = m.group(1)
        tl = tok.lower()
        if tl in _DOT_ABBR_IGNORE or tl[:-1] in _DOT_ABBR_COMMON_WORDS:
            continue
        # Skip plain lowercase words at the very end of a multi-word sentence unless known abbreviation pattern
        out.append(tok)
    return out


def _rgb_chroma_int(c: int) -> float:
    r, g, b = ((c >> 16) & 255) / 255.0, ((c >> 8) & 255) / 255.0, (c & 255) / 255.0
    return max(r, g, b) - min(r, g, b)


@dataclasses.dataclass
class Paragraph:
    zone: str  # abstract, main_core, post_conclusion, appendix
    section: str
    page_start: int
    page_end: int
    col: int
    text: str
    n_lines: int
    last_line_words: int
    last_line_text: str
    is_widow_line: bool
    is_widow_para: bool
    has_leadin_bold: bool
    leadin_text: str
    total_chars: int
    mono_chars: int
    inline_bold_chars: int  # excluding paragraph lead-in
    inline_bold_phrases: list[str]
    mono_tokens: list[str]
    italic_chars: int
    italic_phrases: list[str]
    is_list_item: bool
    broken_tail_quote: str = ""
    end_col: int = 0
    line_pages: list[int] = dataclasses.field(default_factory=list)
    line_texts: list[str] = dataclasses.field(default_factory=list)
    line_widths: list[float] = dataclasses.field(default_factory=list)
    non_prose_tail: bool = False


@dataclasses.dataclass
class NoteLines:
    page: int
    zone: str
    label: str
    texts: list[str]
    widths: list[float]
    mono_tail: bool


@dataclasses.dataclass
class CaptionItem:
    kind: str  # figure, table, algorithm, listing
    num: str
    zone: str  # main_core, appendix
    page: int
    text: str
    bbox: tuple[float, float, float, float]
    semantic_text: str = ""
    lines: NoteLines | None = None
    spans_columns: bool = False  # Physical figure extent for the page budget only.


@dataclasses.dataclass
class FigureRegion:
    page: int
    zone: str
    caption_num: str
    n_words: int
    n_numbers: int
    dot_abbrs: list[str]
    bbox: tuple[float, float, float, float]


@dataclasses.dataclass
class TableItem:
    page: int
    zone: str
    n_rows: int
    n_cols: int
    n_cells: int
    n_numeric_cells: int
    bbox: tuple[float, float, float, float]
    caption_num: str = ""
    min_font_size: float = 0.0
    med_font_size: float = 0.0
    row_spacing_ratio: float = 0.0
    col_gap_p25_ratio: float = 0.0
    n_fill_colors: int = 0
    has_shading: bool = False
    accent_count: int = 0
    colored_text_pct: float = 0.0
    header_text: str = ""
    cell_text: str = ""
    header_cells: list[str] = dataclasses.field(default_factory=list)
    all_text_cells: list[str] = dataclasses.field(default_factory=list)
    row_labels: list[str] = dataclasses.field(default_factory=list)
    numeric_values: list[str] = dataclasses.field(default_factory=list)
    number_count: int = 0
    cell_rows: list[list[str]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ParsedPaper:
    path: str
    n_pages: int
    page_width: float
    page_height: float
    is_two_col: bool
    body_size: float
    body_font: str
    citation_style: str  # author_year or numbered
    main_body_pages: int
    main_core_end_page: int
    last_main_page_bottom_gap_lines: float
    ref_start_page: int | None
    app_start_page: int | None
    abstract_text: str
    abstract_lines: int
    sections: list[dict[str, Any]]
    paragraphs: list[Paragraph]
    captions: list[CaptionItem]
    tables: list[TableItem]
    figure_regions: list[FigureRegion]
    n_references: int
    ref_raw_text: str
    ref_entries: list[str]
    display_eq_count: int
    hyphen_broken_tails: list[dict[str, Any]]
    orphan_headings: list[dict[str, Any]]
    overfull_lines: list[dict[str, Any]]
    hyphen_ladders: list[dict[str, Any]]
    mid_page_floats: list[dict[str, Any]]
    page_figure_counts: dict[int, int]
    page_table_counts: dict[int, int]
    page_whitespace_frac: dict[int, float]
    parse_warnings: list[str] = dataclasses.field(default_factory=list)
    parse_integrity_ok: bool = True
    parse_integrity_errors: list[str] = dataclasses.field(default_factory=list)
    main_core_end_page_lines: int = 0
    ref_numbers: set[int] = dataclasses.field(default_factory=set)
    dropped_small_prose_words: int = 0
    text_frame: tuple[float, float] | None = None
    reference_boxes: dict = dataclasses.field(default_factory=dict)
    footnotes: list[NoteLines] = dataclasses.field(default_factory=list)
    supplementary_ref_numbers: set[int] = dataclasses.field(default_factory=set)
    last_main_column_fills: tuple[float, ...] = ()
    main_prose_end_page: int | None = None


def is_mono_span(span: dict) -> bool:
    font = span.get("font", "")
    flags = span.get("flags", 0)
    if MATH_FONT_PAT.search(font):
        return False
    if MONO_PAT.search(font):
        return True
    # PyMuPDF flag bit 3 (value 8) is monospaced
    if bool(flags & 8) and not MATH_FONT_PAT.search(font):
        return True
    return False


def is_bold_span(span: dict) -> bool:
    font = span.get("font", "").lower()
    flags = span.get("flags", 0)
    if MATH_FONT_PAT.search(font):
        return False
    return bool(flags & 16) or any(k in font for k in ("bold", "medi", "demi", "black", "heavy", "bx"))


def is_italic_span(span: dict) -> bool:
    font = span.get("font", "").lower()
    flags = span.get("flags", 0)
    if MATH_FONT_PAT.search(font):
        return False
    return bool(flags & 2) or any(k in font for k in ("ital", "obli", "slant", "ti10", "ti9", "ti11"))


def font_family(name: str) -> str:
    n = name.split("+")[-1]
    n = re.sub(r"[-,](Bold|Italic|Oblique|Regular|Medium|SemiBold|Semibold|Light|BoldItalic|It|Bd|BdIt|Roman|Book|Black|Heavy|Mono|Medi|Regu).*$", "", n)
    return n.lower()


def is_margin_line_number(span: dict, page_w: float, page_h: float) -> bool:
    """Detect ACL/ICLR/NeurIPS [review] gutter line numbers like 001..999."""
    t = span.get("text", "").strip()
    if not t:
        return False
    x0, y0, x1, y1 = span["bbox"]
    sz = span.get("size", 10.0)
    # 3-digit or 4-digit line numbers in left/right margin (ACL puts 001 at x~12..25 or x~570..585; ICLR/NeurIPS at x~40..85)
    if re.fullmatch(r"\d{1,4}", t) and sz <= 9.2:
        if x1 < 48 or x0 > page_w - 48:
            return True
        # NeurIPS/ICLR single-column line numbers sit in left margin x < 95 with narrow width
        if x1 < 90 and (x1 - x0) < 25 and re.fullmatch(r"\d{3,4}", t):
            return True
        # ACL [review] lineno sometimes misplaces light-gray (#bfbfbf) 8pt sans-serif bold line numbers near figure* breaks
        font_l = span.get("font", "").lower()
        c = span.get("color", 0)
        r, g, b = ((c >> 16) & 255) / 255.0, ((c >> 8) & 255) / 255.0, (c & 255) / 255.0
        is_light_gray = (0.55 <= r <= 0.88) and (max(r, g, b) - min(r, g, b) < 0.05)
        if is_light_gray and sz <= 8.6 and any(k in font_l for k in ("nimbussan", "helvet", "arial", "cmss", "sf")):
            return True
    return False


def is_header_or_footer_line(line_text: str, y0: float, y1: float, page_h: float, dom_size: float, body_size: float) -> bool:
    t = line_text.strip()
    if not t:
        return True
    # Pure page number at top or bottom
    if (y0 < 0.065 * page_h or y1 > 0.925 * page_h) and re.fullmatch(r"(?:Page\s+)?\d{1,3}|[ivxlcdm]+", t, re.I):
        return True
    # Running conference headers/footers at extreme top/bottom
    if y0 < 0.062 * page_h or y1 > 0.935 * page_h:
        if dom_size <= body_size + 0.2 and (
            re.search(r"(proceedings of|conference on|published as|preprint|under review|iclr|neurips|icml|acl|emnlp|naacl|usenix|osdi|nsdi|arXiv:\d|©|copyright)", t, re.I)
            or len(t) < 90
        ):
            return True
    return False


def detect_body_typography(doc: pymupdf.Document) -> tuple[float, str, bool]:
    """Detect dominant body font size, font family, and 1-col vs 2-col layout at LINE level."""
    sizes = collections.Counter()
    fams = collections.Counter()
    W = doc[0].rect.width
    H = doc[0].rect.height
    mid = W / 2.0
    left_lines = 0
    right_lines = 0
    wide_lines = 0

    for pno in range(min(6, len(doc))):
        pg = doc[pno]
        for b in pg.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for l in b.get("lines", []):
                ks = [s for s in l["spans"] if not is_margin_line_number(s, W, H) and s["text"].strip()]
                if not ks:
                    continue
                ly0 = min(s["bbox"][1] for s in ks)
                ly1 = max(s["bbox"][3] for s in ks)
                if ly0 < 0.07 * H or ly1 > 0.92 * H:
                    continue
                lx0 = min(s["bbox"][0] for s in ks)
                lx1 = max(s["bbox"][2] for s in ks)
                l_chars = 0
                for s in ks:
                    n = len(s["text"].strip())
                    l_chars += n
                    sizes[round(s["size"], 1)] += n
                    fams[font_family(s["font"])] += n
                if l_chars >= 18 and lx1 > lx0:
                    lw = lx1 - lx0
                    if lx1 < mid + 14 and lw < 0.48 * W:
                        left_lines += 1
                    elif lx0 > mid - 14 and lw < 0.48 * W:
                        right_lines += 1
                    elif lw > 0.56 * W:
                        wide_lines += 1

    body_sz = sizes.most_common(1)[0][0] if sizes else 10.0
    body_fam = fams.most_common(1)[0][0] if fams else "times"
    total_l = left_lines + right_lines + wide_lines
    is_two_col = (
        total_l > 0
        and (left_lines + right_lines) > wide_lines
        and left_lines >= 10
        and right_lines >= 10
    )
    return body_sz, body_fam, is_two_col


def join_hyphenated_lines(lines: list[CleanLine]) -> str:
    """Join lines cleanly, de-hyphenating soft line-break hyphens."""
    out = ""
    for i, ln in enumerate(lines):
        t = ln.text.strip()
        if not t:
            continue
        if not out:
            out = t
        elif out.endswith("-") and not out.endswith("--") and len(out) >= 2 and out[-2].isalpha() and t[0].islower():
            # Keep compound hyphens like "multi-\nagent" vs split words like "evalua-\ntion":
            # Heuristic: check common prefix; simpler: if out ends with known prefix keep hyphen, else drop
            m = re.search(r"([a-zA-Z]+)-$", out)
            prefix = m.group(1).lower() if m else ""
            if prefix in {"multi", "single", "self", "cross", "open", "real", "end", "long", "short", "two", "three", "four", "well", "fine", "large", "small", "auto", "zero", "one", "red", "white", "black", "full", "half", "raw", "log", "all", "mid", "semi", "meta", "micro", "macro"}:
                out = out + t
            else:
                out = out[:-1] + t
        else:
            out = out + " " + t
    return re.sub(r"\s+", " ", out).strip()


def _invisible_text(page, td):
    # Both extraction passes share the page dictionary and its trace lookup.
    if "_invisible_text" in td:
        return td["_invisible_text"]
    # Exclude invisible Tr=3 / opacity==0 spans ONLY when the page also contains normal visible text
    # (preserves OCR-layered pre-2022 PDFs while blocking invisible Tr=3 fake "References"/"Limitations" headings!)
    invis_rects: list[pymupdf.Rect] = []
    try:
        traces = page.get_texttrace()
        has_visible_trace = any(tr.get("type") != 3 and tr.get("opacity", 1.0) > 0.05 for tr in traces)
        if has_visible_trace:
            for tr in traces:
                if tr.get("type") == 3 or tr.get("opacity", 1.0) <= 0.05:
                    invis_rects.append(pymupdf.Rect(tr["bbox"]))
    except Exception:
        pass

    td["_invisible_text"] = invis_rects
    return invis_rects


def _visible_span(span, invisible):
    if span.get("size", 10) < 2 or span.get("alpha", 255) <= 12:
        return False
    color = span.get("color", 0)
    if all(((color >> shift) & 255) >= 252 for shift in (0, 8, 16)):
        return False
    rect = pymupdf.Rect(span["bbox"])
    return not any((rect & r).get_area() > 0.55 * max(rect.get_area(), 1e-4) for r in invisible)


def extract_clean_lines(
    page: pymupdf.Page,
    body_sz: float,
    is_two_col: bool,
    exclude_rects: list[pymupdf.Rect],
    page_td: dict[str, Any] | None = None,
) -> list[CleanLine]:
    """Extract clean span-filtered lines in proper column reading order."""
    W, H = page.rect.width, page.rect.height
    mid = W / 2.0
    raw_lines: list[CleanLine] = []

    td = page_td if page_td is not None else page.get_text("dict")

    invis_rects = _invisible_text(page, td)

    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        for l in b.get("lines", []):
            kept_spans = []
            for s in l["spans"]:
                if is_margin_line_number(s, W, H):
                    continue
                if not s["text"].strip():
                    continue
                if not _visible_span(s, invis_rects):
                    continue
                sr = pymupdf.Rect(s["bbox"])
                if any((sr & er).get_area() > 0.65 * max(sr.get_area(), 1e-3) for er in exclude_rects):
                    st_line_preview = " ".join(sp["text"].strip() for sp in l["spans"] if sp["text"].strip())
                    is_protected_head = (
                        len(st_line_preview) <= 85
                        and s["size"] >= body_sz - 0.4
                        and (
                            INTRO_UNNUM_RE.match(st_line_preview)
                            or REF_HEAD_RE.match(st_line_preview)
                            or ABSTRACT_HEAD_RE.match(st_line_preview)
                            or (is_bold_span(s) and s["size"] >= body_sz + 0.5)
                            or (
                                re.match(r"^(?:[1-9]\d*(?:\.\d+)*|[IVX]+)\.?\s+[A-Z]", st_line_preview)
                                and (is_bold_span(s) or s["size"] >= body_sz + 0.5 or st_line_preview.isupper())
                            )
                        )
                    )
                    if not is_protected_head:
                        continue
                kept_spans.append(s)
            if not kept_spans:
                continue

            # Split line if two columns accidentally merged onto one PyMuPDF line
            groups = [kept_spans]
            if is_two_col:
                left_s = [s for s in kept_spans if (s["bbox"][0] + s["bbox"][2]) / 2.0 < mid]
                right_s = [s for s in kept_spans if (s["bbox"][0] + s["bbox"][2]) / 2.0 >= mid]
                if left_s and right_s:
                    gap = min(s["bbox"][0] for s in right_s) - max(s["bbox"][2] for s in left_s)
                    if gap > 12.0:
                        groups = [left_s, right_s]

            for grp in groups:
                grp.sort(key=lambda s: s["bbox"][0])
                x0 = min(s["bbox"][0] for s in grp)
                y0 = min(s["bbox"][1] for s in grp)
                x1 = max(s["bbox"][2] for s in grp)
                y1 = max(s["bbox"][3] for s in grp)

                # Build text with proper spacing between spans
                parts = []
                prev_x1 = None
                for s in grp:
                    st = _norm_ligatures(s["text"])
                    if prev_x1 is not None and (s["bbox"][0] - prev_x1) > max(1.5, s["size"] * 0.14):
                        if parts and not parts[-1].endswith(" ") and not st.startswith(" "):
                            parts.append(" ")
                    parts.append(st)
                    prev_x1 = s["bbox"][2]
                text = re.sub(r"\s+", " ", "".join(parts)).strip()
                if not text:
                    continue

                sz_c = collections.Counter()
                fam_c = collections.Counter()
                max_sz = 0.0
                total_ch = 0
                mono_ch = 0
                bold_ch = 0
                ital_ch = 0
                for s in grp:
                    st_clean = _norm_ligatures(s["text"]).strip()
                    n = len(st_clean)
                    if n == 0:
                        continue
                    total_ch += n
                    rsz = round(s["size"], 1)
                    max_sz = max(max_sz, rsz)
                    sz_c[rsz] += n
                    fam_c[font_family(s["font"])] += n
                    if is_mono_span(s):
                        mono_ch += n
                    if is_bold_span(s):
                        bold_ch += n
                    if is_italic_span(s):
                        ital_ch += n
                if total_ch == 0:
                    continue
                dom_sz = sz_c.most_common(1)[0][0]
                dom_fam = fam_c.most_common(1)[0][0]

                if is_header_or_footer_line(text, y0, y1, H, dom_sz, body_sz):
                    continue

                if is_two_col:
                    if x1 <= mid + 14:
                        col = 0
                    elif x0 >= mid - 14:
                        col = 1
                    else:
                        col = -1  # full-width banner (title, full-width caption, etc.)
                else:
                    col = 0

                raw_lines.append(CleanLine(
                    page=page.number + 1,
                    col=col,
                    x0=x0, y0=y0, x1=x1, y1=y1,
                    text=text,
                    dom_size=dom_sz,
                    max_size=max_sz,
                    dom_font=dom_fam,
                    is_bold_all=(bold_ch / total_ch >= 0.85),
                    is_italic_all=(ital_ch / total_ch >= 0.85),
                    is_mono_all=(mono_ch / total_ch >= 0.85),
                    total_chars=total_ch,
                    mono_chars=mono_ch,
                    bold_chars=bold_ch,
                    italic_chars=ital_ch,
                    spans=grp,
                ))

    # On Page 1 of 2-column papers, find the vertical start of Abstract / Section 1 so right-column author
    # blocks above the body never sort after column-0 Introduction lines and leak into main_core.
    p1_banner_y_cut = 0.0
    if is_two_col and page.number == 0:
        cand_ys = [
            ln.y0 for ln in raw_lines
            if ln.y0 < 0.60 * H and (
                ABSTRACT_HEAD_RE.match(ln.text.strip())
                or re.match(r"^Abstract\s*[:.—–\-]\s*\S", ln.text.strip(), re.I)
                or INTRO_UNNUM_RE.match(ln.text.strip())
                or re.match(r"^(?:1|I)\.?\s+Introduction\b", ln.text.strip(), re.I)
            )
        ]
        if cand_ys:
            p1_banner_y_cut = min(cand_ys)

    # Sort lines: full-width top items (and Page-1 author blocks above Abstract/Intro), then col 0, col 1, bottom
    def sort_key(ln: CleanLine):
        if not is_two_col:
            return (0, round(ln.y0, 1), round(ln.x0, 1))
        if p1_banner_y_cut > 0 and ln.y1 <= p1_banner_y_cut - 2.0:
            return (-1, round(ln.y0, 1), round(ln.x0, 1))
        if ln.col == -1:
            return (-1 if ln.y0 < 0.45 * H else 2, round(ln.y0, 1), round(ln.x0, 1))
        return (ln.col, round(ln.y0, 1), round(ln.x0, 1))

    raw_lines.sort(key=sort_key)

    # Merge same-column, same-y fragments (e.g. LaTeX section number "1" + "Introduction" split by \quad)
    merged: list[CleanLine] = []
    for ln in raw_lines:
        if (
            merged
            and merged[-1].page == ln.page
            and merged[-1].col == ln.col
            and abs(((merged[-1].y0 + merged[-1].y1) / 2.0) - ((ln.y0 + ln.y1) / 2.0)) <= 3.0
            and ln.x0 >= merged[-1].x1 - 4.0
        ):
            prev = merged[-1]
            comb_spans = sorted(prev.spans + ln.spans, key=lambda s: s["bbox"][0])
            comb_text = re.sub(r"\s+", " ", f"{prev.text} {ln.text}").strip()
            tot = prev.total_chars + ln.total_chars
            mc = prev.mono_chars + ln.mono_chars
            bc = prev.bold_chars + ln.bold_chars
            ic = prev.italic_chars + ln.italic_chars
            dom_sz = prev.dom_size if prev.total_chars >= ln.total_chars else ln.dom_size
            dom_fam = prev.dom_font if prev.total_chars >= ln.total_chars else ln.dom_font
            merged[-1] = CleanLine(
                page=prev.page, col=prev.col,
                x0=min(prev.x0, ln.x0), y0=min(prev.y0, ln.y0),
                x1=max(prev.x1, ln.x1), y1=max(prev.y1, ln.y1),
                text=comb_text, dom_size=dom_sz, max_size=max(prev.max_size, ln.max_size), dom_font=dom_fam,
                is_bold_all=(bc / max(1, tot) >= 0.85),
                is_italic_all=(ic / max(1, tot) >= 0.85),
                is_mono_all=(mc / max(1, tot) >= 0.85),
                total_chars=tot, mono_chars=mc, bold_chars=bc, italic_chars=ic,
                spans=comb_spans,
            )
        else:
            merged.append(ln)
    return merged


def _caption_line(spans):
    """Keep contiguous small caps together without joining adjacent acronyms."""
    parts = []
    for i, span in enumerate(spans):
        text = span["text"]
        if i:
            prev = spans[i - 1]
            large, small = sorted((prev["size"], span["size"]), reverse=True)
            gap = span["bbox"][0] - prev["bbox"][2]
            if (0.65 * large <= small <= 0.92 * large and abs(gap) <= 0.12 * large
                    and re.search(r"[A-Z]$", prev["text"]) and re.match(r"[A-Z]", text)):
                parts[-1] += text.strip()
                continue
        parts.append(text.strip())
    return " ".join(parts)


def _caption_rows(lines):
    """Rejoin same-baseline fragments such as links and math within the caption."""
    rows = []
    for line in lines:
        y = max(line, key=lambda s: s["size"])["origin"][1]
        if rows and abs(rows[-1][0] - y) <= 0.45 * line[0]["size"]:
            rows[-1][1].extend(line)
        else:
            rows.append((y, list(line)))
    texts, widths = [], []
    for _, spans in rows:
        spans.sort(key=lambda s: s["bbox"][0])
        parts = []
        for i, span in enumerate(spans):
            if i and span["bbox"][0] - spans[i - 1]["bbox"][2] > 0.14 * span["size"]:
                parts.append(" ")
            parts.append(span["text"])
        texts.append(_norm_ligatures(" ".join("".join(parts).split())))
        widths.append(max(s["bbox"][2] for s in spans) - spans[0]["bbox"][0])
    return texts, widths, all(is_mono_span(s) for s in rows[-1][1])


def _figure_frames(page, body_sz, graphics):
    """Keep image and path extents, joining the separate rules of a TeX frame."""
    frames, edges = [], []
    max_height = 0.9 * page.rect.height
    for image, bounds in graphics:
        rect = pymupdf.Rect(bounds)
        if body_sz < rect.height < max_height and rect.width > body_sz:
            frames.append(rect)
        elif not image and max(rect.width, rect.height) > body_sz and rect.height < max_height:
            edges.append({"rect": rect})
    if edges:
        frames.extend(r for r in page.cluster_drawings(drawings=edges)
                      if body_sz < r.height < max_height and r.width > body_sz)
    return frames


def find_table_and_figure_regions(
    page: pymupdf.Page,
    body_sz: float,
    is_two_col: bool,
    page_td: dict[str, Any] | None = None,
    *,
    in_bibliography: bool = False,
) -> tuple[list[pymupdf.Rect], list[CaptionItem], list[TableItem], list[FigureRegion], int]:
    """Detect figure and table regions + captions + figure text profiles on a page.

    Returns (exclude_rects_for_prose, captions, tables, figure_regions, n_figures_on_page).
    """
    W, H = page.rect.width, page.rect.height
    mid = W / 2.0
    exclude_rects: list[pymupdf.Rect] = []
    captions: list[CaptionItem] = []
    tables: list[TableItem] = []

    # Step 1: get raw blocks (span-filtered for line numbers) to find caption blocks
    td = page_td if page_td is not None else page.get_text("dict")
    invisible = _invisible_text(page, td)
    # MuPDF may group two captions sharing a baseline into one block.
    text_blocks = []
    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        lines = [{**line, "spans": [s for s in line["spans"] if _visible_span(s, invisible)]}
                 for line in b.get("lines", [])]
        if len(lines) > 1 and all(CAPTION_START_RE.match("".join(s["text"] for s in line["spans"]).strip())
                                  for line in lines):
            text_blocks.extend({"lines": [line]} for line in lines)
        else:
            text_blocks.append({"lines": lines})

    blocks_info = []
    for b in text_blocks:
        lines_txt = []
        span_lines = []
        x0, y0, x1, y1 = 1e9, 1e9, -1e9, -1e9
        sz_c = collections.Counter()
        bold_ch = 0
        tot_ch = 0
        first_span_bold = False
        got_first = False
        for l in b.get("lines", []):
            ks = [s for s in l["spans"] if not is_margin_line_number(s, W, H) and s["text"].strip()]
            if not ks:
                continue
            lt = " ".join(s["text"].strip() for s in ks)
            lines_txt.append(lt)
            span_lines.append(ks)
            for s in ks:
                x0 = min(x0, s["bbox"][0]); y0 = min(y0, s["bbox"][1])
                x1 = max(x1, s["bbox"][2]); y1 = max(y1, s["bbox"][3])
                n_ch = len(s["text"].strip())
                sz_c[round(s["size"], 1)] += n_ch
                tot_ch += n_ch
                s_bold = bool((s.get("flags", 0) & 16) or ("bold" in s.get("font", "").lower()) or ("bx" in s.get("font", "").lower()) or ("medi" in s.get("font", "").lower()))
                if not got_first:
                    first_span_bold = s_bold
                    label_rect = pymupdf.Rect(s["bbox"])
                    got_first = True
                if s_bold:
                    bold_ch += n_ch
        if not lines_txt or x1 <= x0:
            continue
        txt = re.sub(r"\s+", " ", " ".join(lines_txt)).strip()
        dom_sz = sz_c.most_common(1)[0][0] if sz_c else body_sz
        blocks_info.append({
            "rect": pymupdf.Rect(x0, y0, x1, y1),
            "text": txt,
            "span_lines": span_lines,
            "first_line": lines_txt[0].strip(),
            "size": dom_sz,
            "bold": bold_ch >= 0.7 * max(1, tot_ch),
            "first_span_bold": first_span_bold, "label_rect": label_rect,
            "n_lines": len(lines_txt),
        })

    graphics = None

    def has_float_layout(block, kind):
        # Smaller captions have distinct typography. For body-sized labels,
        # require an adjacent graphic or a stack of labels beside the caption.
        nonlocal graphics
        if block["size"] <= body_sz - 0.5:
            return True
        if graphics is None:
            graphics = [pymupdf.Rect(box) for op, box in page.get_bboxlog()
                        if op in ("fill-image", "fill-shade")]
            for path in page.get_cdrawings():
                if any(c and min(c) < 0.97 for c in (path.get("color"), path.get("fill"))):
                    graphics.append(pymupdf.Rect(path["rect"]))
        rect = block["rect"]
        for graphic in graphics:
            if (kind == "table" and graphic.width >= 0.6 * rect.width
                    and graphic.x1 > rect.x0 and graphic.x0 < rect.x1
                    and -body_sz <= graphic.y0 - rect.y1 <= 3 * body_sz):
                return True
            if (graphic.width > W * 0.9 and graphic.height > H * 0.9) or graphic.height < body_sz:
                continue
            if (graphic.x1 > rect.x0 and graphic.x0 < rect.x1
                    and -body_sz <= rect.y0 - graphic.y1 <= 3 * body_sz):
                return True
            if (graphic.y1 > rect.y0 and graphic.y0 < rect.y1
                    and 0 <= max(rect.x0 - graphic.x1, graphic.x0 - rect.x1) <= 5 * body_sz):
                return True
        if not is_two_col and rect.width < W * 0.55:
            labels = [b["rect"] for b in blocks_info if b["n_lines"] <= 2
                      and len(b["text"].split()) <= 10 and not CAPTION_START_RE.match(b["text"])
                      and (b["rect"].x1 <= rect.x0 or b["rect"].x0 >= rect.x1)
                      and b["rect"].y1 > rect.y0 - 2 * body_sz and b["rect"].y0 < rect.y1 + 2 * body_sz]
            return len(labels) >= 2 and any(r.y1 > rect.y0 and r.y0 < rect.y1 for r in labels)
        return False

    # Find caption blocks
    fig_caps = []
    tab_caps = []
    alg_caps = []
    for bi in blocks_info:
        m = CAPTION_START_RE.match(bi["text"])
        if not m:
            continue
        # A later opaque rectangle can cover an otherwise valid black prefix.
        label = bi["label_rect"]
        clip = pymupdf.Rect(label.x0, label.y0, min(label.x1, label.x0 + 3 * body_sz), label.y1)
        pixels = page.get_pixmap(clip=clip, colorspace=pymupdf.csGRAY)
        if min(pixels.samples, default=255) >= 245:
            invisible.append(label)
            continue
        raw_start = bi["text"][:40]
        has_sep = bool(re.match(r"^(Figure|Fig\.|Table|Tab\.|Algorithm|Listing)\s*[A-Z]?\d+[a-z]?\s*[:.\-—–]", raw_start, re.I))
        after_raw = bi["text"][m.end():].strip()
        after = after_raw.lower()
        # Reject inline prose sentences like "Figure 1 shows that..." or "Table 4 reports..."
        if re.match(r"^(contrasts|shows|presents|summarizes|reports|compares|lists|illustrates|depicts|displays|demonstrates|gives|provides|contains|highlights|plots)\b", after):
            continue
        if not has_sep:
            # Allow modern colon-less captions ("Figure 1 A decision fork...", "Algorithm 1 A single round...")
            # ONLY when the caption label is bold or smaller than body font AND not followed by a prose verb/preposition/paren.
            if not (bi["first_span_bold"] or bi["size"] <= body_sz - 0.5):
                continue
            if not after_raw or re.match(r"^(\(|is\b|are\b|was\b|were\b|has\b|have\b|can\b|will\b|may\b|in\b|and\b|or\b|for\b|of\b|with\b|from\b|to\b|also\b|further\b|then\b|at\b|on\b|by\b)", after):
                continue
        kind_raw = m.group(1).lower()
        kind = (
            "figure" if kind_raw.startswith("fig")
            else ("table" if kind_raw.startswith("tab")
                  else ("listing" if kind_raw.startswith("list") else "algorithm"))
        )
        if kind in ("figure", "table") and not has_sep and not has_float_layout(bi, kind):
            continue
        num = m.group(2)
        cap = CaptionItem(
            kind=kind, num=num, zone="main_core", page=page.number + 1,
            semantic_text=" ".join(_caption_line(line) for line in bi["span_lines"]),
            text=bi["text"], bbox=(bi["rect"].x0, bi["rect"].y0, bi["rect"].x1, bi["rect"].y1),
        )
        if kind in ("figure", "table") and len(bi["span_lines"]) >= 3:
            cap.lines = NoteLines(cap.page, cap.zone, f"{kind.title()} {num} caption",
                                  *_caption_rows(bi["span_lines"]))
        captions.append(cap)
        exclude_rects.append(bi["rect"])
        if kind == "figure":
            fig_caps.append(cap)
        elif kind == "table":
            tab_caps.append(cap)
        else:
            alg_caps.append(cap)

    # Step 2: Detect tables & algorithm boxes using horizontal drawing rules (booktabs / hline / shline)
    # Only run get_cdrawings() when a float caption is present on this page AND PDF isn't a vector-bomb (>10MB)
    drawings = []
    if tab_caps or alg_caps:
        try:
            stream_bytes = len(page.read_contents())
            xobjs = page.get_xobjects()
            tot_xobj_bytes = sum(len(page.parent.xref_stream(x[0]) or b"") for x in xobjs) if page.parent else 0
            has_huge_xobj = len(xobjs) > 40 or tot_xobj_bytes > 500_000
        except Exception:
            stream_bytes, has_huge_xobj = 0, False
        if stream_bytes < 500_000 and not has_huge_xobj:
            drawings = page.get_cdrawings()
    h_rules = []
    min_rule_w = (0.22 * W) if is_two_col else (0.30 * W)
    min_table_w = 0.15 * W if tab_caps else min_rule_w
    for d in drawings:
        r = pymupdf.Rect(d["rect"])
        paint = d.get("fill") or d.get("color")
        opacity = d.get("fill_opacity") if d.get("fill") else d.get("stroke_opacity")
        if not paint or min(paint) >= 0.98 or opacity == 0:
            continue
        if r.height <= 3.0 and r.width >= min_table_w:
            h_rules.append(r)

    def body_block(b):
        # Numeric paragraphs can look like a row of cells. Look for connected prose.
        return (b["size"] >= body_sz - 0.6
                and len(re.findall(r"\b[A-Za-z]{2,}\b", b["first_line"])) >= 7
                and (b["n_lines"] >= 2 or b["text"].endswith((".", "!", "?"))))

    # Group h_rules that share similar x-span and are within vertical distance of a table caption
    used_table_rects: list[pymupdf.Rect] = []
    for tc in tab_caps:
        cx0, cy0, cx1, cy1 = tc.bbox
        full_w = (cx1 - cx0) > 0.52 * W or (not is_two_col)
        tx0 = 25 if full_w else (25 if cx1 < mid + 20 else mid - 5)
        tx1 = W - 25 if full_w else (mid + 5 if cx1 < mid + 20 else W - 25)
        # Split the available horizontal band between captions on the same row.
        for other in tab_caps:
            left, top, right, bottom = other.bbox
            if top < cy1 and bottom > cy0:
                if right <= cx0:
                    tx0 = max(tx0, (right + cx0) / 2)
                elif left >= cx1:
                    tx1 = min(tx1, (left + cx1) / 2)
        # Never cross above an earlier caption or into a section / References / Appendix heading!
        upper_cap_y = 35.0
        lower_cap_y = H - 35.0
        for oc in captions:
            if oc is tc:
                continue
            ox0, oy0, ox1, oy1 = oc.bbox
            if ox1 > cx0 and ox0 < cx1:
                if oy1 <= cy0 + 2:
                    upper_cap_y = max(upper_cap_y, oy1 + 2.0)
                elif oy0 >= cy1 - 2:
                    lower_cap_y = min(lower_cap_y, oy0 - 2.0)
        for bi in blocks_info:
            br = bi["rect"]
            if br.x1 <= tx0 + 10 or br.x0 >= tx1 - 10:
                continue
            first_ln = bi["first_line"]
            if not first_ln:
                continue
            is_head_blk = bool(
                REF_HEAD_RE.match(first_ln)
                or APP_EXPLICIT_RE.match(first_ln)
                or POST_CONCL_RE.match(first_ln)
                or (SECTION_HEAD_RE.match(first_ln) and (bi["size"] >= body_sz + 0.35 or bi["bold"]))
            )
            if is_head_blk or (body_block(bi) and br.x1 > cx0 and br.x0 < cx1):
                if br.y1 <= cy0 + 2:
                    upper_cap_y = max(upper_cap_y, br.y1 + 2.0)
                elif br.y0 >= cy1 - 2:
                    lower_cap_y = min(lower_cap_y, br.y0 - 2.0)
        avail_rules = [
            r for r in h_rules
            if r.width >= min(min_rule_w, 0.8 * (cx1 - cx0))
            and tx0 <= (r.x0 + r.x1) / 2 <= tx1
            and r.x0 < cx1 and r.x1 > cx0
            and not any(r.x1 > ut.x0 and r.x0 < ut.x1 and r.y1 >= ut.y0 and r.y0 <= ut.y1 for ut in used_table_rects)
        ]
        cand_above = [r for r in avail_rules if r.y1 <= cy0 + 8 and r.y0 >= upper_cap_y and r.x1 > tx0 + 20 and r.x0 < tx1 - 20]
        cand_below = [r for r in avail_rules if r.y0 >= cy1 - 8 and r.y1 <= lower_cap_y and r.x1 > tx0 + 20 and r.x0 < tx1 - 20]

        def distance(rule):
            return min(abs(rule.y1 - cy0), abs(rule.y0 - cy1))

        # A pair of closely spaced rules is only one grid boundary.
        for candidates in (cand_above, cand_below):
            if len(candidates) < 2:
                continue
            anchor = min(candidates, key=distance)
            if distance(anchor) >= 45:
                continue
            # Axis lines of a neighboring plot can overlap most of the table
            # without matching its outer edges.
            aligned = [r for r in candidates if abs(r.x0 - anchor.x0) < body_sz
                       and abs(r.x1 - anchor.x1) < body_sz]
            if max(r.y1 for r in aligned) - min(r.y0 for r in aligned) > body_sz / 2:
                break
        else:
            aligned = []

        if aligned:
            grid = pymupdf.Rect(min(r.x0 for r in aligned), min(r.y0 for r in aligned),
                                max(r.x1 for r in aligned), max(r.y1 for r in aligned))
            # A missing outer rule leaves cell rows immediately outside the
            # grid. Require horizontally separated cells on the same baseline.
            bands = collections.defaultdict(list)
            for bi in blocks_info:
                if CAPTION_START_RE.match(bi["text"]):
                    continue
                for line in bi["span_lines"]:
                    for span in line:
                        x, y, u, v = span["bbox"]
                        if (grid.x0 - 1 <= x < u <= grid.x1 + 1 and upper_cap_y <= (y + v) / 2 <= lower_cap_y
                                and not cy0 <= (y + v) / 2 <= cy1 and not grid.y0 <= (y + v) / 2 <= grid.y1):
                            bands[round(span["origin"][1])].append((x, y, u, v))
            for cells in sorted(bands.values(), key=lambda row: max(grid.y0 - row[0][3], row[0][1] - grid.y1)):
                cells.sort()
                if not any(b[0] - a[2] > body_sz / 2 for a, b in zip(cells, cells[1:])):
                    continue
                top, bottom = min(c[1] for c in cells), max(c[3] for c in cells)
                if max(grid.y0 - bottom, top - grid.y1) < body_sz / 2:
                    grid.y0 = min(top, grid.y0)
                    grid.y1 = max(bottom, grid.y1)
            if grid.height <= 560:
                used_table_rects.append(grid)
                exclude_rects.append(grid + (-4, -4, 4, 4))
                t_item = _analyze_table_region(page, grid, tc.num, W, H, drawings, page_td=td)
                tables.append(t_item)
        else:
            # Borderless / narrow-rule fallback: find contiguous tabular block adjacent to caption (never swallowing References!)
            cand_blocks = []
            for bi in blocks_info:
                br = bi["rect"]
                if br.x1 <= tx0 + 10 or br.x0 >= tx1 - 10:
                    continue
                if re.match(r"^\[\d+\]\s+[A-Z]", bi["text"]):
                    continue
                if br.y1 <= cy0 + 4 and br.y0 >= max(upper_cap_y, cy0 - 240):
                    cand_blocks.append(("above", cy0 - br.y1, bi))
                elif br.y0 >= cy1 - 4 and br.y1 <= min(lower_cap_y, cy1 + 240):
                    cand_blocks.append(("below", br.y0 - cy1, bi))
            for side in ("below", "above"):
                sb_ordered = sorted(
                    [(dist, bi) for sd, dist, bi in cand_blocks if sd == side],
                    key=lambda x: x[0],
                )
                # A plot above its caption may start before the next prose block.
                adjacent_plot = side == "below" and any(c.bbox[1] == lower_cap_y + 2 for c in fig_caps)
                tab_b = []
                prev_edge = cy1 if side == "below" else cy0
                for _, bi in sb_ordered:
                    br = bi["rect"]
                    gap = (br.y0 - prev_edge) if side == "below" else (prev_edge - br.y1)
                    max_gap = 1.2 * body_sz if tab_b and adjacent_plot else max(26.0, body_sz * 2.6)
                    if (gap > max_gap or bi["size"] > body_sz + 0.3 or body_block(bi)
                            or CAPTION_START_RE.match(bi["text"])):
                        break
                    if (len(re.findall(r"\d", bi["text"])) >= 4 or bi["size"] < body_sz - 0.5) and len(bi["text"]) < 900:
                        tab_b.append(bi)
                        prev_edge = max(prev_edge, br.y1) if side == "below" else min(prev_edge, br.y0)
                    else:
                        break
                if tab_b:
                    rx0 = min(bi["rect"].x0 for bi in tab_b) - 3
                    ry0 = min(bi["rect"].y0 for bi in tab_b) - 3
                    rx1 = max(bi["rect"].x1 for bi in tab_b) + 3
                    ry1 = max(bi["rect"].y1 for bi in tab_b) + 3
                    trect = pymupdf.Rect(rx0, ry0, rx1, ry1)
                    if 25 <= trect.height <= 360:
                        t_probe = _analyze_table_region(page, trect, tc.num, W, H, drawings, page_td=td)
                        if t_probe.n_rows >= 3 and t_probe.n_cols >= 2 and t_probe.n_cells >= 6:
                            used_table_rects.append(trect)
                            exclude_rects.append(trect)
                            tables.append(t_probe)
                            break

    # Step 2b: Exclude bounded algorithm / listing boxes (between horizontal rules) from body prose
    for ac in alg_caps:
        cx0, cy0, cx1, cy1 = ac.bbox
        # A caption block can include the first few steps. Anchor to its first
        # line and stop at the first matching rule beyond the caption block.
        center = (cx0 + cx1) / 2
        rules = sorted((r for r in h_rules if r.width >= min_rule_w and r.x0 <= center <= r.x1
                        and 40 < r.y0 <= r.y1 < H - 45
                        and (not is_two_col or cx1 - cx0 > W * 0.52
                             or (r.x1 <= mid + 6 if center < mid else r.x0 >= mid - 6))),
                       key=lambda r: r.y0)
        for direction in (1, -1):
            ordered = rules if direction == 1 else rules[::-1]
            near = [r for r in ordered if cy0 - body_sz <= r.y0 <= cy1 + body_sz]
            if not near:
                continue
            start = near[-1]
            if direction == 1 and start.y0 >= cy1 - 3 and len(near) >= 3:
                start = near[-2]
            end = next((r for r in ordered if
                        (r.y0 > max(start.y1 + 3, cy1 - 3) if direction == 1
                         else r.y1 < min(start.y0 - 3, cy0 - 3))), None)
            if (end is None or abs(end.y0 - start.y0) > 420
                    or abs(end.x0 - start.x0) > 6 or abs(end.x1 - start.x1) > 6):
                continue
            box = pymupdf.Rect(start.x0, min(start.y0, end.y0), start.x1, max(start.y1, end.y1))
            if any(c is not ac and box.intersects(c.bbox) for c in captions) or any(
                    box.intersects(t) for t in used_table_rects):
                continue
            blocks = [b for b in blocks_info if box.intersects(b["rect"]) and b["text"] != ac.text]
            if not blocks or any(body_block(b) and not re.search(r"[←∼∈]", b["text"])
                                 and not re.match(r"^(?:\d+:|Input:|Output:)", b["text"]) for b in blocks):
                continue
            # Disconnected material is unsafe to classify as one code block.
            edge = max(box.y0, cy1) if direction == 1 else box.y0
            for b in sorted(blocks, key=lambda b: b["rect"].y0):
                if b["rect"].y0 - edge > 2 * body_sz:
                    break
                edge = max(edge, b["rect"].y1)
            else:
                if box.y1 - edge <= 2 * body_sz:
                    exclude_rects.append(box + (-2, -2, 2, 2))
                    break

    # Detect PyMuPDF raster/vector figure areas (above or beside figure captions) & extract internal text/number/dot-abbr counts
    fig_regions: list[FigureRegion] = []
    page_imgs = page.get_image_info()
    # Read possible bibliography boundaries before masking figures. A
    # bracketed number alone can also label a panel or a cited baseline.
    bib_marks = []
    frames = []
    check_bib = bool(fig_caps) and (in_bibliography or any(
        BIBLIOGRAPHY.fullmatch(b["first_line"]) or BIBLIOGRAPHY.fullmatch(b["text"])
        for b in blocks_info
    ))

    def sentence_block(b):
        return (abs(b["size"] - body_sz) <= 1.0
                and b["text"].endswith((".", "!", "?"))
                and any(c.isalpha() for c in b["text"]))

    if check_bib or (fig_caps and any(sentence_block(b) for b in blocks_info)):
        # Keep the original figure text masks independent of page budgeting.
        frames = _figure_frames(page, body_sz, (
            (op == "fill-image", bounds) for op, bounds in page.get_bboxlog()
            if op in ("stroke-path", "fill-image", "fill-path")
        ))
    if check_bib:
        for ln in extract_clean_lines(page, body_sz, is_two_col, exclude_rects, page_td=td):
            heading = is_section_heading_line(ln, body_sz)
            if not heading and not (in_bibliography and NUMBERED_ENTRY_RE.match(ln.text)):
                continue
            box = pymupdf.Rect(ln.x0, ln.y0, ln.x1, ln.y1)
            if any(frame.contains(box) for frame in frames):
                continue
            # Keep the heading that ends a list as a boundary, even if
            # all its entries were on the previous page.
            if in_bibliography or BIBLIOGRAPHY.fullmatch(ln.text):
                bib_marks.append(box)
            if heading:
                in_bibliography = bool(BIBLIOGRAPHY.fullmatch(ln.text))
    for fc in fig_caps:
        cx0, cy0, cx1, cy1 = fc.bbox
        if is_two_col:
            full_w = (cx1 - cx0) > 0.52 * W
            fx0 = 25 if full_w else (25 if cx1 < mid + 20 else mid - 5)
            fx1 = W - 25 if full_w else (mid + 5 if cx1 < mid + 20 else W - 25)
        else:
            # In 1-column layouts, respect narrow wrapfigures / side-by-side captions
            if (cx1 - cx0) > 0.55 * W:
                fx0, fx1 = 25.0, W - 25.0
            else:
                fx0, fx1 = max(25.0, cx0 - 16.0), min(W - 25.0, cx1 + 16.0)
        # A bibliography can continue without its heading. Search the
        # column, since a centered caption may miss left-aligned labels.
        bib_bottom = max((
            r.y1 for r in bib_marks if r.y1 < cy0
            and (not is_two_col or (r.x1 > fx0 and r.x0 < fx1))
        ), default=None)
        top_y = bib_bottom or 40.0
        # Use a frame only if it encloses the figure's text. A panel or
        # an axis inside a larger chart is not an outer boundary.
        frame = min((
            r for r in frames if r.y0 >= top_y and r.height >= 25
            and 0 <= cy0 - r.y1 <= 3 * body_sz and r.x0 < cx1 and r.x1 > cx0
        ), key=lambda r: (r.y0, -r.width), default=None)
        if frame is not None:
            labels = [b["rect"] for b in blocks_info
                      if frame.y0 < b["rect"].y1 <= cy0 - 2
                      and b["rect"].x1 >= fx0 + 10 and b["rect"].x0 <= fx1 - 10]
            if labels and all(frame.contains(r) for r in labels):
                # A shared caption can sit below several stacked panels.
                # Look for prose outside all of them. A label in an upper
                # panel can itself end in a period or contain a citation.
                upper_panels = [r for r in frames if top_y <= r.y0 and r.y1 <= frame.y0
                                and r.x0 < fx1 and r.x1 > fx0]
                previous = max((
                    b for b in blocks_info if top_y < b["rect"].y1 < frame.y0
                    and b["rect"].x1 >= fx0 + 10 and b["rect"].x0 <= fx1 - 10
                    and not any(r.contains(b["rect"]) for r in upper_panels)
                ), key=lambda b: b["rect"].y1, default=None)
                if previous and sentence_block(previous):
                    top_y = previous["rect"].y1
        for bi in blocks_info:
            br = bi["rect"]
            if br.y1 > cy0 - 2 or br.y1 <= top_y:
                continue
            if br.x1 < fx0 + 10 or br.x0 > fx1 - 10:
                continue
            if bib_bottom and any(r.contains(br) for r in frames):
                continue
            if bi["n_lines"] >= 2 and abs(bi["size"] - body_sz) <= 1.0 and (br.width > 0.55 * (fx1 - fx0)) and len(bi["text"]) > 100:
                top_y = max(top_y, br.y1)
            elif CAPTION_START_RE.match(bi["text"]):
                top_y = max(top_y, br.y1)
            elif bib_bottom and body_block(bi):
                top_y = max(top_y, br.y1)
        frect = pymupdf.Rect(fx0, top_y + 1, fx1, cy0 - 1)
        has_gfx = False
        if frect.height >= 25:
            has_gfx = any((pymupdf.Rect(d["rect"]) + (-0.5, -0.5, 0.5, 0.5)).intersects(frect) for d in drawings) or any(
                pymupdf.Rect(im["bbox"]).intersects(frect) for im in page_imgs
            )
        # Side-by-side 1-column figure (e.g. caption in right half beside figure in left half)
        if (not has_gfx) and (not is_two_col) and (cx1 - cx0) <= 0.55 * W:
            side_x0, side_x1 = (25.0, cx0 - 4.0) if cx0 > 0.42 * W else (cx1 + 4.0, W - 25.0)
            if side_x1 - side_x0 >= 60.0:
                side_probe = pymupdf.Rect(side_x0, max(40.0, cy0 - 18.0), side_x1, min(H - 35.0, cy1 + 40.0))
                hit_imgs = [pymupdf.Rect(im["bbox"]) for im in page_imgs if pymupdf.Rect(im["bbox"]).intersects(side_probe)]
                if hit_imgs:
                    frect = pymupdf.Rect(
                        min(r.x0 for r in hit_imgs), min(r.y0 for r in hit_imgs),
                        max(r.x1 for r in hit_imgs), max(r.y1 for r in hit_imgs),
                    )
                    has_gfx = True
                else:
                    # Text-only PDF forms have neither raster images nor paths.
                    # Grow from overlapping labels to the contiguous stack beside the caption.
                    labels = [b["rect"] for b in blocks_info if side_x0 <= b["rect"].x0
                              and b["rect"].x1 <= side_x1 and b["n_lines"] <= 2
                              and len(b["text"].split()) <= 10 and not body_block(b)
                              and not CAPTION_START_RE.match(b["text"])]
                    side = pymupdf.Rect(side_x0, cy0, side_x1, cy1)
                    hits = [r for r in labels if side.intersects(r)]
                    if hits:
                        cluster = pymupdf.Rect(hits[0])
                        for r in sorted(labels, key=lambda r: max(cy0 - r.y1, r.y0 - cy1, 0)):
                            if r.y0 <= cluster.y1 + body_sz and r.y1 >= cluster.y0 - body_sz:
                                cluster |= r
                        if cluster.height >= 25:
                            frect = cluster
                            has_gfx = True
        # Only fall back to the conventional above-caption region after
        # checking beside the caption (including for text-only figures).
        if not drawings and not has_gfx:
            has_gfx = any(frect.intersects(b["rect"]) for b in blocks_info) or bool(page.get_xobjects())
        if has_gfx and frect.height >= 25:
                exclude_rects.append(frect)
                ftoks = []
                for b in td["blocks"]:
                    if b["type"] != 0:
                        continue
                    if not pymupdf.Rect(b["bbox"]).intersects(frect):
                        continue
                    for l in b.get("lines", []):
                        for s in l["spans"]:
                            if is_margin_line_number(s, W, H):
                                continue
                            sr = pymupdf.Rect(s["bbox"])
                            if (sr & frect).get_area() <= 0.35 * max(sr.get_area(), 1e-3):
                                continue
                            st = _norm_ligatures(s["text"]).strip()
                            if st:
                                ftoks.append(st)
                ftxt = " ".join(ftoks)
                fws = re.findall(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\.?", ftxt)
                fns = _FIG_NUM_RE.findall(ftxt)
                fdots = find_truncated_dot_abbrs(ftxt)
                fig_regions.append(FigureRegion(
                    page=page.number + 1,
                    zone="main_core",
                    caption_num=fc.num,
                    n_words=len(fws),
                    n_numbers=len(fns),
                    dot_abbrs=fdots,
                    bbox=(frect.x0, frect.y0, frect.x1, frect.y1),
                ))

    for im in page.get_image_info():
        ir = pymupdf.Rect(im["bbox"])
        # Ignore 1x1 / tiny-pixel stretched background images and full-page watermarks/backgrounds (closes bg-image text hiding!)
        if im.get("width", 0) <= 4 or im.get("height", 0) <= 4:
            continue
        if ir.get_area() > 0.72 * W * H:
            continue
        if ir.width > 40 and ir.height > 40:
            # Also don't exclude if this image sits under >55% of the page's body-sized text blocks
            body_blocks = [bi for bi in blocks_info if abs(bi["size"] - body_sz) <= 1.2 and len(bi["text"]) >= 40]
            if body_blocks:
                covered = sum(1 for bi in body_blocks if (bi["rect"] & ir).get_area() > 0.5 * max(bi["rect"].get_area(), 1.0))
                if covered / len(body_blocks) > 0.55:
                    continue
            exclude_rects.append(ir)

    return exclude_rects, captions, tables, fig_regions, len(fig_caps)


def _analyze_table_region(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    cap_num: str,
    W: float,
    H: float,
    drawings: list[dict[str, Any]] | None = None,
    page_td: dict[str, Any] | None = None,
) -> TableItem:
    """Estimate rows, cols, cells, spacing, colors, font size, and dot-abbreviations inside a table bbox."""
    td = page_td if page_td is not None else page.get_text("dict", clip=rect)
    spans = []
    for b in td["blocks"]:
        if b["type"] != 0:
            continue
        if page_td is not None and not pymupdf.Rect(b["bbox"]).intersects(rect):
            continue
        for l in b.get("lines", []):
            for s in l["spans"]:
                if is_margin_line_number(s, W, H):
                    continue
                if page_td is not None:
                    sr = pymupdf.Rect(s["bbox"])
                    if (sr & rect).get_area() <= 0.35 * max(sr.get_area(), 1e-3):
                        continue
                if s["text"].strip():
                    spans.append(s)

    if not spans:
        return TableItem(page=page.number + 1, zone="main_core", n_rows=0, n_cols=0, n_cells=0, n_numeric_cells=0, bbox=tuple(rect), caption_num=cap_num)

    spans.sort(key=lambda s: (round((s["bbox"][1] + s["bbox"][3]) / 2.0, 1), s["bbox"][0]))
    rows: list[list[dict]] = []
    for s in spans:
        ym = (s["bbox"][1] + s["bbox"][3]) / 2.0
        if not rows or abs(ym - ((rows[-1][0]["bbox"][1] + rows[-1][0]["bbox"][3]) / 2.0)) > 4.2:
            rows.append([s])
        else:
            rows[-1].append(s)

    row_cells = []
    n_cells = 0
    n_num_cells = 0
    sizes = []
    col_gaps = []
    tot_ch = 0
    col_ch = 0
    for r in rows:
        r.sort(key=lambda s: s["bbox"][0])
        cells = []
        for s in r:
            sizes.append(s["size"])
            st = _norm_ligatures(s["text"]).strip()
            tot_ch += len(st)
            if _rgb_chroma_int(s.get("color", 0)) > 0.15:
                col_ch += len(st)
            if not cells or (s["bbox"][0] - cells[-1]["x1"]) > max(4.0, s["size"] * 0.45):
                if cells:
                    col_gaps.append(s["bbox"][0] - cells[-1]["x1"])
                cells.append({"x0": s["bbox"][0], "x1": s["bbox"][2], "text": st})
            else:
                cells[-1]["x1"] = max(cells[-1]["x1"], s["bbox"][2])
                cells[-1]["text"] += " " + st
        row_cells.append(cells)
        n_cells += len(cells)
        for c in cells:
            if re.search(r"\d", c["text"]):
                n_num_cells += 1

    col_counts = sorted(len(c) for c in row_cells if len(c) > 0)
    est_cols = col_counts[int(0.8 * (len(col_counts) - 1))] if col_counts else 0
    sizes_sorted = sorted(sizes)
    min_fs = round(sizes_sorted[0], 2) if sizes_sorted else 0.0
    med_fs = round(sizes_sorted[len(sizes_sorted) // 2], 2) if sizes_sorted else 0.0

    # Row spacing ratio & col gap ratio normalized by median table font size
    row_ys = [sorted((s["bbox"][1] + s["bbox"][3]) / 2.0 for s in r)[len(r) // 2] for r in rows]
    dys = sorted(row_ys[i + 1] - row_ys[i] for i in range(len(row_ys) - 1) if 3.0 < row_ys[i + 1] - row_ys[i] < 35.0)
    row_sp_ratio = round((dys[len(dys) // 2] / med_fs), 3) if (dys and med_fs > 0) else 0.0
    col_gaps_s = sorted(col_gaps)
    col_gap_ratio = round((col_gaps_s[max(0, int(0.25 * (len(col_gaps_s) - 1)))] / med_fs), 3) if (col_gaps_s and med_fs > 0) else 0.0

    # Table shading / fill colors
    fill_colors = set()
    accents = set()
    has_shading = False
    for d in (drawings or []):
        dr = pymupdf.Rect(d["rect"])
        if dr.height >= 7.0 and dr.width > 12.0 and (dr & rect).get_area() > 0.5 * max(1e-3, dr.get_area()):
            fc = d.get("fill")
            if fc is not None and d["type"] in ("f", "fs") and min(fc) < 0.98:
                has_shading = True
                chroma = max(fc) - min(fc)
                if min(fc) < 0.80 or chroma > 0.150001:
                    fill_colors.add(tuple(round(x * 8) / 8 for x in fc))
                elif chroma >= 0.05:
                    accents.add(tuple(round(x * 255) for x in fc))

    colored_text_pct = round(col_ch / max(1, tot_ch) * 100.0, 2)
    # Identify true header rows (top 1-2 rows before the first mostly-numeric data row)
    hdr_rows = []
    for r_cells in row_cells[:2]:
        num_c = sum(1 for c in r_cells if re.fullmatch(r"[+\-−±]?\d+(?:[.,]\d+)?%?", c["text"].strip()))
        if hdr_rows and len(r_cells) >= 3 and num_c / max(1, len(r_cells)) >= 0.45:
            break
        hdr_rows.append(r_cells)
    header_cells = [c["text"] for r in hdr_rows for c in r if len(c["text"]) >= 2 and any(ch.isalpha() for ch in c["text"])]
    all_text_cells = [c["text"] for r in row_cells for c in r if any(ch.isalpha() for ch in c["text"])]
    # Row labels & group-header banners (first cell of data rows + single-cell spanning group headers)
    row_labels: list[str] = []
    for r_cells in row_cells[len(hdr_rows):]:
        if not r_cells:
            continue
        if len(r_cells) == 1:
            txt0 = r_cells[0]["text"].strip()
            if any(ch.isalpha() for ch in txt0):
                row_labels.append(txt0)
        else:
            txt0 = r_cells[0]["text"].strip()
            if any(ch.isalpha() for ch in txt0):
                row_labels.append(txt0)
    header_text = " ".join(c["text"] for r in hdr_rows for c in r)[:600]
    cell_text = " ".join(c["text"] for r in row_cells for c in r)[:4000]
    num_vals: list[str] = []
    for r in row_cells:
        for c in r:
            for nm in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", c["text"]):
                clean_n = nm.replace(",", "")
                if "." in clean_n:
                    num_vals.append(clean_n)
                else:
                    try:
                        iv = int(clean_n)
                        if iv >= 11 and not (1985 <= iv <= 2030):
                            num_vals.append(clean_n)
                    except ValueError:
                        pass
    return TableItem(
        page=page.number + 1,
        zone="main_core",
        n_rows=len(rows),
        n_cols=est_cols,
        n_cells=n_cells,
        n_numeric_cells=n_num_cells,
        bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
        caption_num=cap_num,
        min_font_size=min_fs,
        med_font_size=med_fs,
        row_spacing_ratio=row_sp_ratio,
        col_gap_p25_ratio=col_gap_ratio,
        n_fill_colors=len(fill_colors), accent_count=len(accents),
        has_shading=has_shading,
        colored_text_pct=colored_text_pct,
        header_text=header_text,
        cell_text=cell_text,
        header_cells=header_cells,
        all_text_cells=all_text_cells,
        cell_rows=[[cell["text"] for cell in row] for row in row_cells],
        row_labels=row_labels,
        numeric_values=num_vals,
        number_count=sum(len(re.findall(r"(?<![\w.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", c["text"]))
                         for row in row_cells for c in row),
    )


def count_references_from_lines(ref_lines: list[CleanLine], is_two_col: bool, page_w: float) -> tuple[int, str, list[str], set[int]]:
    """Accurately count and segment unique bibliographic entries for numbered ([1]) and author-year styles."""
    if not ref_lines:
        return 0, "author_year", [], set()

    def _dedup_entries(entries_in: list[str]) -> list[str]:
        seen_e: set[str] = set()
        out_e: list[str] = []
        for e in entries_in:
            norm_e = re.sub(r"^\[\d{1,3}\]\s*", "", e)
            norm_e = re.sub(r"[^a-z0-9]+", " ", norm_e.lower()).strip()
            if len(norm_e) >= 8 and norm_e in seen_e:
                continue
            if len(norm_e) >= 8:
                seen_e.add(norm_e)
            out_e.append(e)
        return out_e

    # Check numbered style: [1], [2], ...
    bracket_nums = []
    for ln in ref_lines:
        m = NUMBERED_ENTRY_RE.match(ln.text)
        if m:
            bracket_nums.append(int(m.group(1)))
    if len(bracket_nums) >= 8:
        entries_list: list[str] = []
        cur: list[str] = []
        for ln in ref_lines:
            if NUMBERED_ENTRY_RE.match(ln.text):
                if cur:
                    entries_list.append(" ".join(cur))
                cur = [ln.text]
            elif cur:
                cur.append(ln.text)
        if cur:
            entries_list.append(" ".join(cur))
        deduped = _dedup_entries(entries_list)
        # Keep unique numbers corresponding to non-duplicate entries (blocks 36 identical 'Placeholder' entries!)
        valid_nums = set()
        for e in deduped:
            m = re.match(r"^\[(\d{1,3})\]\s+", e)
            if m:
                valid_nums.add(int(m.group(1)))
        return len(deduped), "numbered", deduped, valid_nums

    # Hanging-indent author-year style (ACL / NeurIPS / ICML / ICLR)
    col_x0s: dict[int, list[float]] = collections.defaultdict(list)
    for ln in ref_lines:
        if ln.total_chars >= 12:
            col_x0s[ln.col].append(ln.x0)
    col_left: dict[int, float] = {}
    for col, xs in col_x0s.items():
        xs.sort()
        col_left[col] = xs[max(0, int(0.05 * len(xs)))]

    indented = sum(1 for ln in ref_lines if ln.col in col_left and (ln.x0 - col_left[ln.col]) >= 5.0)
    if indented >= max(5, 0.25 * len(ref_lines)):
        entries_list = []
        cur = []
        for ln in ref_lines:
            if ln.col not in col_left:
                continue
            if (ln.x0 - col_left[ln.col]) <= 4.0 and len(ln.text) >= 10:
                if not re.match(r"^(References|Bibliography)$", ln.text, re.I):
                    if cur:
                        entries_list.append(" ".join(cur))
                    cur = [ln.text]
            elif cur:
                cur.append(ln.text)
        if cur:
            entries_list.append(" ".join(cur))
        deduped = _dedup_entries(entries_list)
        return len(deduped), "author_year", deduped, set()

    # Fallback: group by author-surname start lines
    entries_list = []
    cur = []
    for ln in ref_lines:
        if re.match(r"^[A-Z][A-Za-z'\-]+(?:,\s*[A-Z]|\s+[A-Z]\.)", ln.text):
            if cur:
                entries_list.append(" ".join(cur))
            cur = [ln.text]
        elif cur:
            cur.append(ln.text)
    if cur:
        entries_list.append(" ".join(cur))
    deduped = _dedup_entries(entries_list)
    full_ref = "\n".join(deduped) if deduped else "\n".join(ln.text for ln in ref_lines)
    year_hits = len(re.findall(r"\b(?:19[6-9]\d|20[0-2]\d)[a-z]?\.", full_ref))
    return max(len(deduped), min(year_hits, int(len(ref_lines) / 2))), "author_year", deduped, set()


def is_section_heading_line(ln: CleanLine, body_sz: float) -> bool:
    t = ln.text.strip()
    if len(t) > 105 or len(t) < 2 or t[0].islower():
        return False
    is_smallcaps_or_large = (ln.max_size >= body_sz + 0.8) or (t.isupper() and len(t) >= 5 and ln.max_size >= body_sz)
    if BIBLIOGRAPHY.fullmatch(t) or POST_CONCL_RE.match(t) or ABSTRACT_HEAD_RE.match(t) or INTRO_UNNUM_RE.match(t):
        return ln.is_bold_all or ln.dom_size >= body_sz + 0.4 or is_smallcaps_or_large
    if SECTION_HEAD_RE.match(t):
        if t.endswith(".") or CAPTION_START_RE.match(t):
            return False
        # Reject numeric table rows like "0.78 0.76 0.37" (section numbers never start with 0 and titles need >=2 letters)
        m_sh = SECTION_HEAD_RE.match(t)
        if m_sh.group(1).startswith("0") or sum(c.isalpha() for c in m_sh.group(2)) < 2:
            return False
        # Reject inline bold numbered items/paragraphs like "1. Validity (20 pts): Does it run..."
        if re.match(r"^\d+\.\s+", t) and ln.max_size <= body_sz + 0.25:
            if ":" in t or "(" in t or len(t) > 55:
                return False
            if not ln.is_bold_all and not is_smallcaps_or_large:
                return False
        if (ln.dom_size >= body_sz + 0.35 or ln.max_size >= body_sz + 0.8) and (ln.is_bold_all or ln.max_size >= body_sz + 0.8 or is_smallcaps_or_large):
            return True
        # ICLR small-caps sections like "1 INTRODUCTION" or "2.1 EXPERIMENTAL SETUP" (non-bold, ALL CAPS)
        if is_smallcaps_or_large and ":" not in t and len(t) <= 85:
            return True
        # Venues (ICML/USENIX/ACL) setting \subsection at body_sz in all-bold with "X.Y Title"
        if ln.is_bold_all and re.match(r"^(?:\d+\.\d+|[A-Z]\.\d+)\.?\s+[A-Z0-9]", t) and ":" not in t and len(t) <= 80:
            return True
    if APP_HEAD_RE.match(t) and (ln.is_bold_all or ln.dom_size >= body_sz + 0.5 or is_smallcaps_or_large):
        if ":" not in t and len(t) <= 85:
            return True
    return False


def is_display_math_or_noise(ln: CleanLine, body_sz: float, page_h: float = 792.0) -> bool:
    t = ln.text.strip()
    if not t:
        return True
    # Pure equation number or numbered display formula like "r(v) = max[g(v), max r(w)] + e(v) (1)"
    if re.fullmatch(r"\(\d+\)", t):
        return True
    if re.search(r"\(\d{1,2}\)\s*$", t) and ("=" in t or "≤" in t or "≥" in t or "≈" in t) and len(t.split()) <= 16:
        return True
    # Very small font: drop genuine footnotes (bottom of page or footnote-numbered) and tiny labels (< body-3pt),
    # but keep full-width \footnotesize prose paragraphs in the main body (closes \footnotesize evasion!).
    if ln.dom_size < body_sz - 1.5 and not ln.is_bold_all:
        is_bottom_footnote = (ln.y0 > 0.76 * page_h)
        is_tiny_or_short = (ln.dom_size < body_sz - 3.0) or (len(t.split()) <= 4)
        is_fn_marker = bool(re.match(r"^(?:\d{1,2}|[*†‡§])\s+[A-Za-z]", t)) and (ln.y0 > 0.55 * page_h)
        if is_bottom_footnote or is_tiny_or_short or is_fn_marker:
            return True
    # High symbol-to-letter ratio (math equation line), EXCEPT keep prose continuation lines of
    # comma-separated decimals/percentages (e.g. "81.2, 74.5, 69.1, 63.4") and wrapped citation year lines ("[Smith, 2020]")!
    if re.search(r"(?:\d+\.\d+%?\s*,\s*){2,}\d+\.\d+", t):
        return False
    if re.search(r"(?:19[6-9]\d|20[0-2]\d)[a-z]?[\)\]]", t) and len(t) <= 65:
        return False
    if CITATION_SENTENCE_RE.fullmatch(t):
        return False
    letters = sum(c.isalpha() for c in t)
    if len(t) >= 4 and letters / len(t) < 0.35 and not re.search(r"\b(the|and|for|with|from|that|this|are|was|were)\b", t, re.I):
        return True
    return False


def _budget_displays(
    captions: list[CaptionItem], tables: list[TableItem], figures: list[FigureRegion],
    boundary: CleanLine | None, two_col: bool, width: float,
) -> list[CaptionItem | TableItem | FigureRegion]:
    """Use the caption's reading position on a page shared with closing matter.

    Figure masks can start above the section heading. Keep a region and its
    caption on the same side of the boundary without changing corpus zones.
    """
    def before_heading(cap):
        if boundary is None:
            return cap.zone == "main_core"
        if cap.page != boundary.page:
            return cap.page < boundary.page
        x0, y0, x1, _ = cap.bbox
        if two_col and boundary.col >= 0:
            if x1 <= width / 2 + 14 and boundary.col == 1:
                return True
            if x0 >= width / 2 - 14 and boundary.col == 0:
                return False
        return y0 < boundary.y0

    included = [c for c in captions if before_heading(c)]
    keys = {(c.page, c.kind, c.num) for c in included}
    return [
        *included,
        *(t for t in tables if (t.page, "table", t.caption_num) in keys),
        *(f for f in figures if (f.page, "figure", f.caption_num) in keys),
    ]


def _visible_graphics(page):
    # The structured text device applies PDF clipping to the block bounds.
    # The paint log and get_image_info() report the entire source image.
    vectors = getattr(pymupdf, "TEXT_COLLECT_VECTORS", 0)
    for block in page.get_text("blocks", flags=pymupdf.TEXTFLAGS_DICT | vectors):
        if block[6] in (1, 3):
            yield block[6] == 1, block[:4]
    if not vectors:
        # Older MuPDF versions expose clipped paths only via the display list.
        clips = {}
        for path in page.get_cdrawings(extended=True):
            level = path["level"]
            clips = {k: r for k, r in clips.items() if k < level}
            if path["type"] == "clip":
                clips[level] = path["scissor"]
            elif "rect" in path:
                rect = pymupdf.Rect(path["rect"])
                for clip in clips.values():
                    rect &= clip
                if rect.is_valid:
                    yield False, rect


def _mark_spanning_figures(page, captions, body_size):
    """Measure panels sharing a bottom caption on the last two-column page."""
    frames = _figure_frames(page, body_size, _visible_graphics(page))
    mid = page.rect.width / 2
    for cap in captions:
        x0, y0, x1, _ = cap.bbox
        panels = [r for r in frames if r.height >= 25 and 0 <= y0 - r.y1 <= 3 * body_size
                  and r.x0 < x1 and r.x1 > x0]
        cap.spans_columns = (any(r.x0 < mid - 20 for r in panels)
                             and any(r.x1 > mid + 20 for r in panels))


def _last_page_usage(
    lines: list[CleanLine], end_page: int, body_size: float, two_col: bool,
    width: float, displays: list[CaptionItem | TableItem | FigureRegion],
) -> tuple[float, tuple[float, ...]]:
    """Measure vertical reach in each column against interior body baselines."""
    def baseline(line):
        # The longest span avoids most superscripts and inline math.
        span = max(line.spans, key=lambda s: len(s["text"]), default=None)
        return span["origin"][1] if span else line.y1

    end = [line for line in lines if line.page == end_page]
    if not lines:
        return 0.0, ()
    body = [line for line in lines if line.col >= 0 and abs(line.dom_size - body_size) < 0.55]
    interior = [line for line in body if 1 < line.page < end_page]
    columns = collections.defaultdict(list)
    for line in interior or body or lines:
        columns[line.page, line.col].append(baseline(line))
    gaps = []
    for ys in columns.values():
        ys.sort()
        gaps.extend(b - a for a, b in zip(ys, ys[1:]) if b > a)
    pitch = median(gaps) if gaps else max(10.0, body_size * 1.15)
    bottom = max(ys[-1] for ys in columns.values())
    top = min(ys[0] for ys in columns.values())
    height = bottom - top + pitch
    bottoms = [0.0, 0.0] if two_col else [0.0]
    for line in end:
        i = int(two_col and line.col == 1)
        bottoms[i] = max(bottoms[i], baseline(line))
    # Display text is excluded from the prose stream. A bottom float can
    # still occupy the last column or span both columns.
    for obj in displays:
        if obj.page != end_page:
            continue
        x0, _, x1, y1 = obj.bbox
        spanning = x1 - x0 > 0.52 * width or (isinstance(obj, CaptionItem) and obj.spans_columns)
        for i in range(len(bottoms)):
            if not two_col or spanning or i == int(x1 > width / 2 + 20):
                bottoms[i] = max(bottoms[i], y1)
    fills = tuple(max(0.0, min(1.0, (y - top + pitch) / height)) if y else 0.0 for y in bottoms)
    gap = max(0.0, bottom - (bottoms[-1] or bottoms[0])) / pitch
    if not bottoms[-1]:
        gap += height / pitch
    return round(gap, 1), fills


def _footnotes(lines, body_size, height):
    """Follow marked, smaller type near the page bottom, within one column."""
    notes = []
    current = []
    for zone, ln in lines:
        if ln.y0 < 0.55 * height or ln.dom_size > body_size - 0.5:
            current = []
            continue
        marker = re.match(r"^(\d{1,2}|[*†‡§])(?=\s|[A-Za-z])", ln.text)
        if marker and (ln.spans[0]["size"] < ln.dom_size - 0.5 or
                       re.match(r"^(?:\d{1,2}|[*†‡§])\s+", ln.text)):
            current = [ln]
            notes.append((zone, marker[1], current))
        elif current:
            prev = current[-1]
            if (ln.page == prev.page and ln.col == prev.col and zone == notes[-1][0]
                    and 0.6 * ln.dom_size < ln.y0 - prev.y0 < 1.8 * ln.dom_size
                    and abs(ln.dom_size - prev.dom_size) < 0.6):
                current.append(ln)
            else:
                current = []
    return notes


def parse_paper_pdf(pdf_path: str | Path, max_pages: int | None = None, tex_proj: Any = None) -> ParsedPaper:
    """Parse an academic PDF into clean structured zones, paragraphs, captions, tables, and references."""
    pdf_path = Path(pdf_path)
    tex_app_titles: set[str] = set(getattr(tex_proj, "app_section_titles", []) or [])

    def _matches_tex_appendix_heading(heading_text: str) -> bool:
        if not tex_app_titles:
            return False
        stripped = re.sub(r"^(?:Appendix\s+)?(?:[A-Z](?:\.\d+)*|\d+(?:\.\d+)*)\.?\s+", "", heading_text.strip())
        norm = re.sub(r"[^a-z0-9]+", " ", stripped.lower()).strip()
        if not norm:
            return False
        if norm in tex_app_titles:
            return True
        if len(norm) >= 12:
            for at in tex_app_titles:
                if len(at) >= 12 and (at.startswith(norm) or norm.startswith(at)):
                    return True
        return False
    doc = pymupdf.open(pdf_path)
    n_pages_total = len(doc)
    n_pages = min(n_pages_total, max_pages) if max_pages else n_pages_total
    W, H = doc[0].rect.width, doc[0].rect.height
    body_sz, body_fam, is_two_col = detect_body_typography(doc)
    warnings: list[str] = []

    all_lines: list[CleanLine] = []
    all_captions: list[CaptionItem] = []
    all_tables: list[TableItem] = []
    all_fig_regions: list[FigureRegion] = []
    page_fig_counts: dict[int, int] = {}
    page_tab_counts: dict[int, int] = {}
    page_ws_frac: dict[int, float] = {}

    in_bibliography = False
    for pno in range(n_pages):
        pg = doc[pno]
        page_td = pg.get_text("dict")
        excl, caps, tabs, fregs, n_figs = find_table_and_figure_regions(
            pg, body_sz, is_two_col, page_td=page_td, in_bibliography=in_bibliography
        )
        lines = extract_clean_lines(pg, body_sz, is_two_col, excl, page_td=page_td)
        # Continue a bibliography across page boundaries until a new
        # section starts. Use only headings outside the final float masks.
        for ln in reversed(lines):
            if is_section_heading_line(ln, body_sz):
                in_bibliography = bool(BIBLIOGRAPHY.fullmatch(ln.text))
                break
        all_lines.extend(lines)
        all_captions.extend(caps)
        all_tables.extend(tabs)
        all_fig_regions.extend(fregs)
        page_fig_counts[pno + 1] = n_figs
        page_tab_counts[pno + 1] = len(tabs)
        # Estimate ink area vs page area for sparse-page detection
        used_area = 0.0
        for b in page_td["blocks"]:
            r = pymupdf.Rect(b["bbox"])
            if r.y0 > 0.06 * H and r.y1 < 0.94 * H:
                used_area += r.get_area()
        for im in pg.get_image_info():
            used_area += pymupdf.Rect(im["bbox"]).get_area()
        page_ws_frac[pno + 1] = max(0.0, 1.0 - min(1.0, used_area / (W * H * 0.78)))

    # Walk lines to assign zones: preamble -> abstract -> main_core -> post_conclusion -> references -> appendix
    zone = "preamble"
    current_section = "Preamble"
    sections: list[dict[str, Any]] = []
    zone_lines: dict[str, list[tuple[str, CleanLine]]] = collections.defaultdict(list)
    ref_lines: list[CleanLine] = []
    supplementary_ref_numbers: set[int] = set()
    ref_start_page: int | None = None
    app_start_page: int | None = None
    seen_intro = False
    seen_abstract = False
    preamble_p1_lines: list[CleanLine] = []
    dropped_small_prose_words = 0
    display_eq_count = 0
    last_eq_pg_col_y: tuple[int, int, float] | None = None

    budget_boundary = None

    def record_section(line: CleanLine, title: str):
        nonlocal budget_boundary
        sections.append({"title": title, "zone": zone, "page": line.page})
        # A later main section can supersede an early Limitations heading.
        if zone == "main_core":
            budget_boundary = None
        elif budget_boundary is None:
            budget_boundary = line

    note_candidates = []
    reference_boxes = collections.defaultdict(list)
    line_zones = {}
    for ln in all_lines:
        t = ln.text.strip()
        if zone == "references" or BIBLIOGRAPHY.fullmatch(current_section.strip()):
            reference_boxes[ln.page].append((ln.x0, ln.y0, ln.x1, ln.y1))
        else:
            line_zones[id(ln)] = zone
        # Abstract start
        if zone == "preamble" and ABSTRACT_HEAD_RE.match(t) and ln.page <= 2:
            zone = "abstract"
            seen_abstract = True
            current_section = "Abstract"
            continue
        # Some papers (USENIX/ICML/NeurIPS) write "Abstract—" inline on line 1
        if zone == "preamble" and re.match(r"^Abstract\s*[:.—–\-]\s*\S", t, re.I) and ln.page <= 2:
            zone = "abstract"
            seen_abstract = True
            current_section = "Abstract"
            ln = dataclasses.replace(ln, text=re.sub(r"^Abstract\s*[:.—–\-]\s*", "", t, flags=re.I))
            zone_lines["abstract"].append(("Abstract", ln))
            continue

        # Inline acknowledgments can share the first line with the funding text.
        if zone == "main_core" and seen_intro and (
            re.match(r"^Acknowledg(?:e)?ments?\b[.:\s]", t, re.I)
            or (CONCL_HEAD_RE.match(current_section)
                and re.match(r"^(?:We|The authors) (?:would like to )?thank\b", t, re.I))
        ):
            zone = "post_conclusion"
            current_section = "Acknowledgments"
            record_section(ln, current_section)
            if not POST_CONCL_RE.match(t):
                zone_lines[zone].append((current_section, ln))
            continue

        # Check section heading transitions
        if is_section_heading_line(ln, body_sz):
            if REF_HEAD_RE.match(t) and ln.page >= 2 and ref_start_page is None:
                zone = "references"
                ref_start_page = ln.page
                current_section = "References"
                record_section(ln, t)
                continue
            elif zone in ("appendix", "post_conclusion") and BIBLIOGRAPHY.fullmatch(t):
                # Preserve the outer zone and the main reference list. Later
                # headings may resume supplementary prose on this same page.
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "references" and re.match(r"^(?:[2-9]|1[0-5])\.?\s+[A-Z][a-z]", t) and len(ref_lines) < 5:
                # False early References heading followed immediately by numbered main section (2..15, never year '2018.') -> recover!
                zone = "main_core"
                ref_start_page = None
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "references" and (APP_HEAD_RE.match(t) or re.match(r"^A\.?\s+[A-Z]", t) or APP_EXPLICIT_RE.match(t)):
                zone = "appendix"
                app_start_page = ln.page
                current_section = t
                record_section(ln, t)
                continue
            elif zone in ("main_core", "post_conclusion") and POST_CONCL_RE.match(t) and seen_intro:
                zone = "post_conclusion"
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "post_conclusion" and not POST_CONCL_RE.match(t) and not APP_EXPLICIT_RE.match(t) and not REF_HEAD_RE.match(t):
                # Recover back to main_core on ANY genuine main section after early Limitations (numbered OR starred \section*{Results}!)
                if re.match(r"^(?:\d+|[IVX]+)\.?\s+[A-Z]", t) or re.search(r"\b(?:results?|experiments?|evaluation|method|approach|analysis|discussion|conclusion|ablation)\b", t, re.I):
                    zone = "main_core"
                    current_section = t
                    record_section(ln, t)
                    continue
            elif zone in ("preamble", "abstract") and (
                INTRO_UNNUM_RE.match(t)
                or (re.match(r"^(?:1|I)\.?\s+[A-Z]", t) and (seen_abstract or ln.page >= 2 or re.search(r"intro|overview|motivation|background", t, re.I)))
            ):
                # Recover unheaded Page-1 abstract (common in modern preprints without an "Abstract" label)
                if not seen_abstract and preamble_p1_lines:
                    best_run: list[CleanLine] = []
                    cur_run: list[CleanLine] = []
                    for pln in preamble_p1_lines:
                        pt = pln.text.strip()
                        # A link can wrap after the last sentence, leaving
                        # "Code is available" on the same line as the prose.
                        if cur_run and re.search(r"https?://", pt):
                            for line in (pln, cur_run[-1]):
                                match = re.match(r"(.+[.!?])\s+(?:code|project|data(?:set)?|source code|https?://)\b", line.text, re.I)
                                if match:
                                    trimmed = dataclasses.replace(line, text=match[1])
                                    if line is pln:
                                        cur_run.append(trimmed)
                                    else:
                                        cur_run[-1] = trimmed
                                    break
                        words = pt.split()
                        affiliation = re.search(r"\b(?:university|institute|college|laboratory|department|school)\b", pt, re.I)
                        is_meta = (
                            pln.dom_size >= body_sz + 1.5 or pln.dom_size < body_sz - 2.5
                            or re.search(r"https?://|@|\b(?:preprint|arxiv:|correspondence|github\.com|huggingface\.co|code:|dataset:)\b|^[†‡*§#]", pt, re.I)
                            or (affiliation and (len(words) < 8 or sum(w.islower() for w in words) < 4))
                        )
                        if cur_run and (is_meta or pln.y0 - cur_run[-1].y1 > body_sz
                                        or abs(pln.dom_size - cur_run[-1].dom_size) > 0.6):
                            if len(cur_run) >= 3 and sum(len(x.text.split()) for x in cur_run) > sum(len(x.text.split()) for x in best_run):
                                best_run = cur_run
                            cur_run = []
                        # Require a prose opening, then retain short or number-heavy continuations.
                        if not is_meta and (cur_run or sum(w.islower() for w in words) >= 4):
                            cur_run.append(pln)
                    if len(cur_run) >= 3 and sum(len(x.text.split()) for x in cur_run) > sum(len(x.text.split()) for x in best_run):
                        best_run = cur_run
                    if best_run and sum(len(x.text.split()) for x in best_run) >= 50 and best_run[-1].text.strip().endswith((".", "!", "?")):
                        for aln in best_run:
                            zone_lines["abstract"].append(("Abstract", aln))
                        seen_abstract = True
                zone = "main_core"
                seen_intro = True
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "main_core" and ln.page >= 5 and APP_EXPLICIT_RE.match(t) and not re.match(r"^\d+", t):
                # Only enter pre-References appendix on an EXPLICIT "Appendix / Supplementary" heading (never "A Better Model"!)
                zone = "appendix"
                app_start_page = ln.page
                current_section = t
                record_section(ln, t)
                continue
            elif zone in ("main_core", "post_conclusion") and (seen_intro or ln.page >= 2) and _matches_tex_appendix_heading(t):
                # TeX-verified pre-References \appendix section (e.g. "A Instructions for participants" before References)
                zone = "appendix"
                if app_start_page is None:
                    app_start_page = ln.page
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "appendix" and ref_start_page is None and re.match(r"^(?:\d+|[IVX]+)\.?\s+[A-Z]", t) and not POST_CONCL_RE.match(t):
                # False pre-reference appendix followed by numbered main sections -> recover cleanly!
                zone = "main_core"
                app_start_page = None
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "main_core":
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "appendix":
                current_section = t
                record_section(ln, t)
                continue
            elif zone == "post_conclusion" and (APP_EXPLICIT_RE.match(t) or APP_HEAD_RE.match(t)):
                zone = "appendix"
                app_start_page = ln.page
                current_section = t
                record_section(ln, t)
                continue

        # Also catch unnumbered TeX-verified \appendix \section*{...} headings (even without A/1 prefix)
        if zone in ("main_core", "post_conclusion") and (seen_intro or ln.page >= 2) and (ln.is_bold_all or ln.dom_size >= body_sz + 0.35 or ln.max_size >= body_sz + 0.8) and _matches_tex_appendix_heading(t):
            zone = "appendix"
            if app_start_page is None:
                app_start_page = ln.page
            current_section = t
            record_section(ln, t)
            continue

        # Also catch Appendix starting right after References even if not bold-all (e.g. "7 APPENDIX", "\section*{\Large Appendix}", or "A Proofs")
        if zone == "references" and ln.page > (ref_start_page or 1):
            if re.match(r"^(?:(?:\d+\.?\s+)?(?:Appendix|Appendices|Supplementary\s+Materials?)|A\.?\s+[A-Z][a-z])", t, re.I) and (ln.dom_size >= body_sz + 0.5 or ln.is_bold_all or t.isupper()):
                zone = "appendix"
                app_start_page = ln.page
                current_section = t
                record_section(ln, t)
                continue

        if zone == "preamble" and ln.page == 1:
            preamble_p1_lines.append(ln)
        elif zone == "references":
            ref_lines.append(ln)
        elif zone in ("abstract", "main_core", "post_conclusion", "appendix"):
            if not BIBLIOGRAPHY.fullmatch(current_section.strip()):
                note_candidates.append((zone, ln))
            elif zone == "appendix" and (entry := NUMBERED_ENTRY_RE.match(t)):
                # A second list can be short and non-contiguous. Preserve
                # only printed labels without extending the main bibliography.
                supplementary_ref_numbers.add(int(entry[1]))
            if not is_display_math_or_noise(ln, body_sz, H):
                zone_lines[zone].append((current_section, ln))
            elif zone == "main_core":
                # Track dropped tiny-font non-bottom prose lines (closes \tiny body hiding!)
                if ln.dom_size < body_sz - 3.0 and ln.y0 <= 0.76 * H and len(t.split()) >= 5 and sum(c.isalpha() for c in t) / max(1, len(t)) >= 0.55:
                    dropped_small_prose_words += len(t.split())
                # Track distinct display equations (equation numbers or math-heavy lines >= body_sz-1.2)
                is_eq_num = bool(re.search(r"\(\d{1,2}\)\s*$", t))
                is_math_ln = (ln.dom_size >= body_sz - 1.5 and len(t) >= 3 and bool(re.search(r"[=≈≤≥<>∑∏∫∈→←±×]|\\|\(\d{1,2}\)", t)))
                if is_eq_num or is_math_ln:
                    same_block = (
                        last_eq_pg_col_y is not None
                        and last_eq_pg_col_y[0] == ln.page
                        and last_eq_pg_col_y[1] == ln.col
                        and abs(ln.y0 - last_eq_pg_col_y[2]) <= 22.0
                    )
                    if not same_block:
                        display_eq_count += 1
                    last_eq_pg_col_y = (ln.page, ln.col, ln.y1)

    for obj in (*all_captions, *all_tables, *all_fig_regions):
        if app_start_page and obj.page >= app_start_page:
            obj.zone = "appendix"
        elif ref_start_page and obj.page > ref_start_page:
            obj.zone = "references"
        else:
            obj.zone = "main_core"
        if isinstance(obj, CaptionItem) and obj.lines:
            obj.lines.zone = obj.zone

    footnotes = []
    for zone, marker, lines in _footnotes(note_candidates, body_sz, H):
        for line in lines:
            line.in_footnote = True
        if len(lines) >= 3:
            footnotes.append(NoteLines(lines[0].page, zone, f"Footnote {marker}",
                                       [l.text for l in lines], [l.x1 - l.x0 for l in lines],
                                       lines[-1].is_mono_all))

    # Reconstruct paragraphs per zone
    paragraphs: list[Paragraph] = []
    for z in ("abstract", "main_core", "post_conclusion", "appendix"):
        z_items = zone_lines.get(z, [])
        paragraphs.extend(_group_lines_into_paragraphs(z, z_items, body_sz, is_two_col, W))

    abs_paras = [p for p in paragraphs if p.zone == "abstract"]
    abstract_text = " ".join(p.text for p in abs_paras).strip()
    abstract_lines = sum(p.n_lines for p in abs_paras)

    n_refs, cite_style, ref_entries, ref_numbers = count_references_from_lines(ref_lines, is_two_col, W)
    # Cross-check citation style from main body text (bracketed [12] vs author-year (2020))
    main_txt = " ".join(p.text for p in paragraphs if p.zone == "main_core")
    ay_hits = len(re.findall(r"[\(\[][A-Z][A-Za-z\-]+(?:\s+et\s+al\.|\s+(?:and|&)\s+[A-Z][A-Za-z\-]+)?,\s*(?:19|20)\d\d", main_txt))
    num_hits = len(re.findall(r"(?<!\w)\[\d{1,3}(?:\s*[-–,]\s*\d{1,3})*\]", main_txt))
    grouped_round = re.findall(r"\(\s*\d{1,3}\s*(?:;\s*|\)\s*\(\s*)\d{1,3}\s*[;)]", main_txt)
    if len(grouped_round) >= 2 and not ay_hits and n_refs >= 5:
        cite_style = "numbered"
    elif num_hits > ay_hits * 2 and num_hits >= 10:
        cite_style = "numbered"
    elif ay_hits >= 5:
        cite_style = "author_year"
    elif tex_proj is not None and getattr(tex_proj, "natbib_num_style", "") in ("round", "super", "square"):
        cite_style = "numbered"

    first_end_page = min([p for p in (ref_start_page, app_start_page) if p is not None], default=None)
    main_body_pages = (first_end_page - 1) if (first_end_page and first_end_page > 1) else n_pages
    if ref_start_page is None:
        warnings.append("Could not detect References heading")
    if not abstract_text:
        warnings.append("Could not detect Abstract")

    # Compute exact typography/layout craftsmanship signals on main body
    main_core_lines = [ln for _, ln in zone_lines.get("main_core", [])]
    displays = _budget_displays(all_captions, all_tables, all_fig_regions, budget_boundary, is_two_col, W)
    # Floats can occupy an entire page after the final paragraph.
    last_prose_page = max((ln.page for ln in main_core_lines), default=0)
    main_core_end_page = max(last_prose_page, max((obj.page for obj in displays), default=0))
    if not main_core_end_page:
        main_core_end_page = max(1, main_body_pages)
    if is_two_col:
        final_figures = [c for c in displays if isinstance(c, CaptionItem)
                         and c.kind == "figure" and c.page == main_core_end_page]
        if final_figures:
            _mark_spanning_figures(doc[main_core_end_page - 1], final_figures, body_sz)
    doc.close()
    main_core_end_page_lines = sum(1 for ln in main_core_lines if ln.page == main_core_end_page)

    # Parse integrity guard (closes silent empty-body / swallowed Section-1 bypass without penalizing long Appendices!)
    parse_integrity_errors: list[str] = []
    main_words_chk = len(main_txt.split())
    abs_words_chk = len(abstract_text.split())
    # Restrict raw-word denominator strictly to pre-References / pre-Appendix main pages (long appendices are fine!)
    main_end_bound = min(
        [p for p in (ref_start_page, app_start_page) if p is not None],
        default=n_pages + 1,
    )
    non_app_raw_words = sum(
        len(l.text.split())
        for l in all_lines
        if l.page < main_end_bound or (l.page == main_end_bound and last_prose_page >= main_end_bound)
    )
    if main_words_chk < 250:
        parse_integrity_errors.append(
            f"Main body prose recall failed or draft is an incomplete stub ({main_words_chk} words extracted across {n_pages} pages)."
        )
    if dropped_small_prose_words >= 80:
        warnings.append(f"Dropped {dropped_small_prose_words} tiny-font (<{body_sz - 3.0:.1f}pt) prose words in main body (possible \\tiny / shrunk text).")
    if abs_words_chk > 900:
        parse_integrity_errors.append(
            f"Abstract absorbed {abs_words_chk} words (Section 1 heading was likely missed or occluded, merging body into Abstract)."
        )
    if non_app_raw_words >= 1200 and main_words_chk / max(1, non_app_raw_words) < 0.25:
        parse_integrity_errors.append(
            f"Main body accounts for only {main_words_chk}/{non_app_raw_words} ({main_words_chk/non_app_raw_words*100:.1f}%) of pre-appendix PDF words; zone segmentation likely failed."
        )
    parse_integrity_ok = len(parse_integrity_errors) == 0

    # 1. Exact bottom-line alignment gap on main_core_end_page (lines short of normal body bottom margin)
    bottom_gap_lines, column_fills = _last_page_usage(
        main_core_lines, main_core_end_page, body_sz, is_two_col, W, displays,
    )

    # 2. Hyphen-broken 1-word paragraph tails, orphan headings, overfull hboxes, hyphen ladders, mid-page floats
    # Estimate right-margin limit per column from main_core body lines
    col_x1_samples: dict[int, list[float]] = collections.defaultdict(list)
    for ln in main_core_lines:
        if ln.total_chars >= 25 and ln.col >= 0:
            col_x1_samples[ln.col].append(ln.x1)
    col_x1_lim = {c: sorted(xs)[min(len(xs) - 1, int(0.92 * len(xs)))] for c, xs in col_x1_samples.items() if len(xs) >= 10}

    hyphen_broken_tails: list[dict[str, Any]] = [
        {"page": p.page_end, "col": p.col, "quote": p.broken_tail_quote}
        for p in paragraphs
        if p.zone == "main_core" and p.broken_tail_quote
    ]
    orphan_headings: list[dict[str, Any]] = []
    overfull_lines: list[dict[str, Any]] = []
    hyphen_ladders: list[dict[str, Any]] = []

    # Include headings in all manuscript zones except references.
    ref_line_ids = {id(ln) for ln in ref_lines}
    pg_all_main: dict[int, list[CleanLine]] = collections.defaultdict(list)
    for ln in all_lines:
        if id(ln) in line_zones and id(ln) not in ref_line_ids:
            pg_all_main[ln.page].append(ln)
    # Proceedings often switch to one column for proofs. Look for body
    # lines spanning the gutter across the supplement. A page with paired
    # left/right prose still uses the two-column margins.
    wide_pages = set()
    if is_two_col and app_start_page:
        app_pages = {pg: lines for pg, lines in pg_all_main.items() if pg >= app_start_page}
        paired = set()
        spanning = set()
        for pg, lines in app_pages.items():
            body_lines = [ln for ln in lines if abs(ln.dom_size - body_sz) < 1
                          and len(re.findall(r"[A-Za-z]{2,}", ln.text)) >= 4]
            if any(ln.x1 - ln.x0 > .55 * W for ln in body_lines):
                spanning.add(pg)
            # Isolated aligned fragments in equations do not establish
            # two columns. Require a run of prose on either side of the gutter.
            left = [ln.y0 for ln in body_lines if ln.x1 < W / 2]
            right = [ln.y0 for ln in body_lines if W / 2 < ln.x0 < W / 2 + 3 * body_sz]
            if sum(any(abs(y - z) < body_sz / 2 for z in right) for y in left) >= 3:
                paired.add(pg)
        wide_pages = spanning - paired
        if len(wide_pages) > len(app_pages) / 2:
            wide_pages.update(app_pages.keys() - paired)

    for pg_no, lns in sorted(pg_all_main.items()):
        by_col: dict[int, list[CleanLine]] = collections.defaultdict(list)
        for ln in lns:
            if pg_no in wide_pages:
                by_col[0].append(ln)
            elif ln.col >= 0:
                by_col[ln.col].append(ln)
        for c, clns in by_col.items():
            clns.sort(key=lambda ln: ln.y0)
            for i, ln in enumerate(clns):
                if (is_section_heading_line(ln, body_sz) and not BIBLIOGRAPHY.fullmatch(ln.text.strip())
                        and re.search(r"[A-Za-z]{3}", ln.text)):
                    after_body = [x for x in clns[i + 1:] if not is_section_heading_line(x, body_sz)]
                    if len(after_body) <= 1 and ln.y0 > 0.72 * H:
                        orphan_headings.append({"page": pg_no, "col": c, "heading": ln.text, "zone": line_zones[id(ln)]})

    # Estimate margins from body prose only. A full-width float may cross
    # the gutter, so compare its right edge against the outer column.
    def overflow(page, col, right, text, zone, kind):
        if page in wide_pages:
            col = 1  # rightmost edge of the full text block
        if col in col_x1_lim and right > col_x1_lim[col] + 4.5:
            overfull_lines.append(dict(page=page, col=col, over_pt=round(right-col_x1_lim[col], 1),
                                       quote=text[-60:], zone=zone, kind=kind))

    for obj in (*all_tables, *all_captions):
        if obj.zone == "references":
            continue
        left, _, right, _ = obj.bbox
        centered = left < W / 2 < right and abs(left + right - W) < 2 * body_sz
        col = int(is_two_col and (centered or left >= W/2 or right-left > W*0.52 or right > W*0.60))
        text = obj.text if isinstance(obj, CaptionItem) else f"Table {obj.caption_num}"
        overflow(obj.page, col, right, text, obj.zone, "caption" if isinstance(obj, CaptionItem) else "table")

    by_column = collections.defaultdict(list)
    for z, lines in zone_lines.items():
        for section, ln in lines:
            if ln.page in wide_pages:
                ln = dataclasses.replace(ln, col=0)
            if ln.col >= 0 and not BIBLIOGRAPHY.fullmatch(section.strip()):
                by_column[z, ln.page, ln.col].append(ln)
                if ln.total_chars >= 15:
                    overflow(ln.page, ln.col, ln.x1, ln.text, z, "paragraph")
    for (z, page, col), lines in by_column.items():
        run = []
        lines.sort(key=lambda ln: ln.y0)
        for ln in [*lines, None]:
            hyphen = ln and len(ln.text) >= 15 and re.search(r"[A-Za-z]-$", ln.text)
            if run and (not hyphen or ln.y0 - run[-1].y0 > 1.8 * body_sz):
                if len(run) >= 3:
                    hyphen_ladders.append(dict(page=page, col=col, count=len(run), zone=z,
                                               quote=" | ".join(x.text[-18:] for x in run)))
                run = []
            if hyphen:
                run.append(ln)

    # Mid-page floats: main-body figure/table caption with body prose BOTH above AND below in same col
    mid_page_floats: list[dict[str, Any]] = []
    for cap in all_captions:
        if cap.zone not in ("main_core", "appendix"):
            continue
        cx0, cy0, cx1, cy1 = cap.bbox
        full_w = (cx1 - cx0) > 0.52 * W or not is_two_col
        cap_col = -1 if full_w else (0 if cx1 < W / 2.0 + 20 else 1)
        pg_mc = [ln for section, ln in zone_lines[cap.zone] if not BIBLIOGRAPHY.fullmatch(section.strip()) and ln.page == cap.page and (cap_col == -1 or ln.col == cap_col)]
        above_prose = [ln for ln in pg_mc if ln.y1 < cy0 - 35 and ln.total_chars >= 20]
        below_prose = [ln for ln in pg_mc if ln.y0 > cy1 + 8 and ln.total_chars >= 20]
        if len(above_prose) >= 3 and len(below_prose) >= 3:
            mid_page_floats.append({
                "page": cap.page, "zone": cap.zone, "kind": cap.kind, "num": cap.num,
                "quote": f"{cap.kind.title()} {cap.num}",
            })

    # Estimate the printed text block from long body lines across pages.
    prose = [l for l in all_lines if l.page <= last_prose_page and abs(l.dom_size - body_sz) < 0.55
             and len(l.text) >= 30 and l.x1 - l.x0 > 0.26 * W and 35 < l.y0 < l.y1 < H - 34]
    left = [l.x0 for l in prose if l.x0 < 0.24 * W]
    right = [l.x1 for l in prose if l.x1 > 0.76 * W]
    frame = None
    if left and right:
        frame = median(right) - median(left), max(l.y1 for l in prose) - min(l.y0 for l in prose)

    return ParsedPaper(
        text_frame=frame,
        footnotes=footnotes, reference_boxes=dict(reference_boxes),
        path=str(pdf_path),
        n_pages=n_pages_total,
        page_width=W,
        page_height=H,
        is_two_col=is_two_col,
        body_size=body_sz,
        body_font=body_fam,
        citation_style=cite_style,
        main_body_pages=max(1, main_body_pages),
        main_core_end_page=main_core_end_page,
        main_prose_end_page=last_prose_page or max(1, main_body_pages),
        last_main_page_bottom_gap_lines=bottom_gap_lines,
        last_main_column_fills=column_fills,
        ref_start_page=ref_start_page,
        app_start_page=app_start_page,
        abstract_text=abstract_text,
        abstract_lines=abstract_lines,
        sections=sections,
        paragraphs=paragraphs,
        captions=all_captions,
        tables=all_tables,
        figure_regions=all_fig_regions,
        n_references=n_refs,
        ref_raw_text="\n".join(l.text for l in ref_lines),
        ref_entries=ref_entries,
        display_eq_count=display_eq_count,
        hyphen_broken_tails=hyphen_broken_tails,
        orphan_headings=orphan_headings,
        overfull_lines=overfull_lines,
        hyphen_ladders=hyphen_ladders,
        mid_page_floats=mid_page_floats,
        page_figure_counts=page_fig_counts,
        page_table_counts=page_tab_counts,
        page_whitespace_frac=page_ws_frac,
        parse_warnings=warnings,
        parse_integrity_ok=parse_integrity_ok,
        parse_integrity_errors=parse_integrity_errors,
        main_core_end_page_lines=main_core_end_page_lines,
        ref_numbers=ref_numbers,
        supplementary_ref_numbers=supplementary_ref_numbers,
        dropped_small_prose_words=dropped_small_prose_words,
    )


def _group_lines_into_paragraphs(
    zone: str,
    items: list[tuple[str, CleanLine]],
    body_sz: float,
    is_two_col: bool,
    page_w: float,
) -> list[Paragraph]:
    """Group CleanLines into semantic paragraphs using column left-margin, indentation,
    vertical spacing, bold lead-ins, and bullet starts."""
    if not items:
        return []

    # Estimate normal column left margin & right margin & line spacing
    col_x0s: dict[int, list[float]] = collections.defaultdict(list)
    col_x1s: dict[int, list[float]] = collections.defaultdict(list)
    dys: list[float] = []
    prev_ln = None
    for _, ln in items:
        if ln.total_chars >= 20:
            col_x0s[ln.col].append(ln.x0)
            col_x1s[ln.col].append(ln.x1)
        if prev_ln and prev_ln.page == ln.page and prev_ln.col == ln.col:
            dy = ln.y0 - prev_ln.y0
            if 0.6 * body_sz <= dy <= 2.2 * body_sz:
                dys.append(dy)
        prev_ln = ln

    col_left = {c: sorted(xs)[max(0, int(0.08 * len(xs)))] for c, xs in col_x0s.items()}
    col_right = {c: sorted(xs)[min(len(xs) - 1, int(0.92 * len(xs)))] for c, xs in col_x1s.items()}
    med_dy = sorted(dys)[len(dys) // 2] if dys else body_sz * 1.2

    groups: list[tuple[str, list[CleanLine]]] = []
    cur_sec, cur_lines = items[0][0], [items[0][1]]

    for sec, ln in items[1:]:
        prev = cur_lines[-1]
        new_para = False
        if sec != cur_sec:
            new_para = True
        else:
            # Check vertical gap within same page & column
            same_col = (ln.page == prev.page and ln.col == prev.col)
            if same_col:
                dy = ln.y0 - prev.y0
                if dy > med_dy * 1.42 or dy < -5:
                    new_para = True
            # Check paragraph first-line indent
            left_m = col_left.get(ln.col, ln.x0)
            indent = ln.x0 - left_m
            if indent >= 6.5 and not re.match(r"^[a-z]", ln.text):
                # Check previous line didn't end mid-sentence unless it's a bullet/numbered list
                if prev.text.rstrip().endswith((".", "!", "?", ":", ".)", "\")", "''", "”")) or re.match(r"^([•●▪◦\-–*]|\d+\.)\s", ln.text):
                    new_para = True
            # Check short previous line (natural paragraph end)
            right_m = col_right.get(prev.col, prev.x1)
            col_w = max(100.0, right_m - col_left.get(prev.col, prev.x0))
            prev_short = (right_m - prev.x1) > col_w * 0.14
            if prev_short and prev.text.rstrip().endswith((".", "!", "?", ".)", "\")", "”")) and (ln.text[0].isupper() or re.match(r"^([•●▪◦\-–*]|\d+\.)", ln.text)):
                new_para = True
            # Check bold lead-in (\paragraph{...}) at start of line
            if ln.spans and is_bold_span(ln.spans[0]) and len(ln.spans[0]["text"].strip()) >= 4:
                if prev.text.rstrip().endswith((".", "!", "?", ".)", "”")):
                    # Look for bold phrase ending in period or colon in first 2 spans
                    lead = ""
                    for sp in ln.spans[:4]:
                        if is_bold_span(sp):
                            lead += sp["text"]
                        else:
                            break
                    if lead.strip().endswith((".", ":")) and len(lead.strip()) >= 6:
                        new_para = True
            # Check bullet item start
            if re.match(r"^([•●▪◦]|\(\d+\)|\d+\.\s+[A-Z])", ln.text):
                new_para = True

        if new_para:
            groups.append((cur_sec, cur_lines))
            cur_sec, cur_lines = sec, [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        groups.append((cur_sec, cur_lines))

    out: list[Paragraph] = []
    for sec, lns in groups:
        text = join_hyphenated_lines(lns)
        if len(text) < 20 and not CITATION_SENTENCE_RE.fullmatch(text):
            continue

        # Detect paragraph lead-in bold (\paragraph{...})
        has_leadin = False
        leadin_text = ""
        leadin_chars = 0
        first_spans = lns[0].spans
        if first_spans and is_bold_span(first_spans[0]):
            buf = []
            for sp in first_spans:
                if is_bold_span(sp):
                    buf.append(sp["text"])
                else:
                    break
            cand = "".join(buf).strip()
            if len(cand) >= 4 and (cand.endswith((".", ":")) or len(buf) < len(first_spans)):
                has_leadin = True
                leadin_text = cand
                leadin_chars = sum(len(x.strip()) for x in buf)

        total_ch = sum(l.total_chars for l in lns)
        mono_ch = sum(l.mono_chars for l in lns)
        ital_ch = sum(l.italic_chars for l in lns)
        bold_ch = max(0, sum(l.bold_chars for l in lns) - leadin_chars)

        # Extract inline bold phrases (excluding lead-in), monospace tokens, and short italic phrases
        inline_bold_phrases: list[str] = []
        mono_tokens: list[str] = []
        italic_phrases: list[str] = []
        cur_b = []
        cur_m = []
        cur_i = []
        para_mostly_italic = (ital_ch / max(1, total_ch) >= 0.65)
        for li, l in enumerate(lns):
            skip_lead = has_leadin and li == 0
            for si, sp in enumerate(l.spans):
                st = sp["text"].strip()
                if not st:
                    continue
                if skip_lead:
                    if is_bold_span(sp):
                        continue
                    else:
                        skip_lead = False
                if is_bold_span(sp):
                    cur_b.append(st)
                else:
                    if cur_b:
                        ph = " ".join(cur_b)
                        if len(ph) >= 3:
                            inline_bold_phrases.append(ph)
                        cur_b = []
                if is_mono_span(sp):
                    cur_m.append(st)
                else:
                    if cur_m:
                        mt = " ".join(cur_m)
                        if len(mt) >= 2:
                            mono_tokens.append(mt)
                        cur_m = []
                if not para_mostly_italic and is_italic_span(sp) and not is_bold_span(sp):
                    cur_i.append(st)
                else:
                    if cur_i:
                        ip = re.sub(r"\s+", " ", " ".join(cur_i)).strip(" .,;:()\"'")
                        if 3 <= len(ip) <= 45 and 1 <= len(ip.split()) <= 4:
                            italic_phrases.append(ip)
                        cur_i = []
        if cur_b:
            ph = " ".join(cur_b)
            if len(ph) >= 3:
                inline_bold_phrases.append(ph)
        if cur_m:
            mt = " ".join(cur_m)
            if len(mt) >= 2:
                mono_tokens.append(mt)
        if cur_i:
            ip = re.sub(r"\s+", " ", " ".join(cur_i)).strip(" .,;:()\"'")
            if 3 <= len(ip) <= 45 and 1 <= len(ip.split()) <= 4:
                italic_phrases.append(ip)

        last_words = len(lns[-1].text.split())
        # Widow line: paragraph >= 3 lines whose last line has 1-3 words (zlab LA.1)
        is_widow_line = (len(lns) >= 3 and 1 <= last_words <= 3)
        # Widow paragraph: last line alone on a new page or new column
        is_widow_para = (
            len(lns) >= 3
            and (lns[-1].page != lns[-2].page or (lns[-2].col, lns[-1].col) == (0, 1))
        )
        # Hyphen-broken 1-word paragraph tail (e.g., "implementa- / tions.")
        broken_tail_q = ""
        if (
            len(lns) >= 2
            and lns[-2].text.endswith("-")
            and not lns[-2].text.endswith("--")
            and last_words == 1
            and lns[-1].text.strip().endswith((".", ".)", "?”", "!”", ".'", '."'))
        ):
            broken_tail_q = f"{lns[-2].text[-35:]} / {lns[-1].text.strip()}"
        is_list = bool(re.match(r"^([•●▪◦\-–*]|\d+\.)\s", lns[0].text))

        out.append(Paragraph(
            zone=zone,
            section=sec,
            page_start=lns[0].page,
            page_end=lns[-1].page,
            col=lns[0].col,
            text=text,
            n_lines=len(lns),
            last_line_words=last_words,
            last_line_text=lns[-1].text.strip(),
            is_widow_line=is_widow_line,
            is_widow_para=is_widow_para,
            has_leadin_bold=has_leadin,
            leadin_text=leadin_text,
            total_chars=total_ch,
            mono_chars=mono_ch,
            inline_bold_chars=bold_ch,
            inline_bold_phrases=inline_bold_phrases,
            mono_tokens=mono_tokens,
            italic_chars=ital_ch,
            italic_phrases=italic_phrases,
            is_list_item=is_list,
            broken_tail_quote=broken_tail_q,
            end_col=lns[-1].col,
            line_pages=[l.page for l in lns],
            line_texts=[l.text for l in lns],
            line_widths=[l.x1 - l.x0 for l in lns],
            non_prose_tail=lns[-1].is_mono_all or lns[-1].in_footnote,
        ))
    return out
