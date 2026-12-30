"""Pillar 3: Deterministic zlab-guides (Writing Guide + Figure & Table Guide) linter (v0.4.0).

Upgrades over v0.3.0:
  - Multi-file LaTeX support via `TexProject` (\\input / \\include / \\subfile + \\graphicspath + multi-bib).
  - Exact `file.tex:line` source locations on both TeX and PDF findings.
  - TeX<->PDF freshness & consistency verification (`IN.stale_pdf`, `IN.tex_pdf_mismatch`, `IN.unresolved_input`).
  - Bibliography coverage checks and cited-only BibTeX audit.
  - Sentence-local `L.5` check, `longtable` / `[t]` support in `FG.1`, true `end_col` & `main_core_end_page_lines`.
  - Clean Appendix policy: format/grammar checks only (no length, sparse-page, or density penalties on Appendix).
"""
from __future__ import annotations

import collections
import re
from pathlib import Path
from typing import Any

from ..layout import prose_end_page, prefix, spot_blocks, spot_prose, prose_ending, first_mentions
from ..pdf_parser import ParsedPaper, find_truncated_dot_abbrs
from ..tex_utils import REAL_CITE_CMD_RE, TexProject, check_tex_pdf_consistency, load_tex_project, parse_xparse_argspec
from ..writing_lint.stats import find_acronyms_and_definitions


def _strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", tex, flags=re.M)


def _strip_math_and_cmds_for_prose(tex: str) -> str:
    t = tex
    t = re.sub(
        r"\\begin\{(tabular\*?|tabularx|tabulary|longtable|lstlisting|verbatim|equation\*?|align\*?)\}.*?\\end\{\1\}",
        lambda m: " " * len(m[0]),
        t,
        flags=re.S,
    )
    return t


def _parse_bib_files(bib_paths: list[Path]) -> list[dict[str, Any]]:
    """Lightweight multi-file BibTeX parser returning key, entry_type, fields, file, line."""
    entries = []
    for bib_path in bib_paths:
        if not bib_path or not bib_path.is_file():
            continue
        raw = bib_path.read_text(encoding="utf-8", errors="ignore")
        bname = bib_path.name
        for m in re.finditer(r"@(\w+)\s*([{(])\s*([^,\s]+)\s*,", raw):
            etype = m.group(1).lower()
            open_ch = m.group(2)
            close_ch = "}" if open_ch == "{" else ")"
            key = m.group(3).strip()
            if etype in ("comment", "preamble", "string"):
                continue
            start = m.end()
            depth = 1
            i = start
            while i < len(raw) and depth > 0:
                if raw[i] == open_ch:
                    depth += 1
                elif raw[i] == close_ch:
                    depth -= 1
                i += 1
            body = raw[start:i - 1]
            fields: dict[str, str] = {}
            for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", body, re.S):
                fk = fm.group(1).lower()
                fv = fm.group(2).strip().strip("{}\"").strip()
                fields[fk] = re.sub(r"\s+", " ", fv)
            line_no = raw[:m.start()].count("\n") + 1
            entries.append({"key": key, "type": etype, "fields": fields, "file": bname, "line": line_no})
    return entries


def _extract_braced_from(s: str, brace_idx: int) -> tuple[str, int]:
    if brace_idx < 0 or brace_idx >= len(s) or s[brace_idx] != "{":
        return "", brace_idx
    depth = 0
    out = []
    for j in range(brace_idx + 1, len(s)):
        ch = s[j]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                return "".join(out), j + 1
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out), len(s)


def _add(
    findings: list[dict[str, Any]],
    rule: str,
    category: str,
    severity: str,
    message: str,
    search: str = "",
    location: str = "",
    source_loc: str = "",
    zone: str = "",
    confirmed: bool = False,
    match: str = "",
) -> None:
    loc_full = location
    if source_loc and source_loc not in location:
        loc_full = f"{location} | {source_loc}" if location else source_loc
    findings.append({
        "rule": rule,
        "category": category,
        "severity": severity,
        "message": message,
        "search": search[:160],
        "location": loc_full,
        "source_loc": source_loc,
        "confirmed": confirmed,
    })
    if match:
        findings[-1]["match"] = match
    if zone:
        findings[-1].update(zone=zone, raw_severity=severity, blocks_gate=False)
        if zone == "appendix" and not loc_full.startswith("Appendix"):
            findings[-1]["location"] = "Appendix · " + loc_full


def run_zlab_checks(
    parsed: ParsedPaper,
    tex_path: Path | None = None,
    bib_path: Path | None = None,
    tex_proj: TexProject | None = None,
    page_limit: int | None = None,
) -> dict[str, Any]:
    """Run all deterministic zlab Writing Guide + Figure & Table Guide checks."""
    findings: list[dict[str, Any]] = []

    if tex_proj is None and tex_path and tex_path.is_file():
        tex_proj = load_tex_project(tex_path, explicit_bib=bib_path, pdf_path=Path(parsed.path))

    tex_nc = tex_proj.expanded_raw if tex_proj else ""
    tex_raw = tex_proj.expanded_raw_with_comments if tex_proj else ""
    tex_main = tex_proj.expanded_main if tex_proj else ""
    tex_app = tex_proj.expanded_appendix if tex_proj else ""
    app_idx = tex_proj.appendix_offset if tex_proj else -1

    # Keep offsets in the expanded source, including across input files.
    def mask(m):
        return " " * len(m[0])

    tex_spot = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", mask, tex_nc, flags=re.S)

    bib_paths: list[Path] = []
    if bib_path and bib_path.is_file():
        bib_paths = [bib_path]
    elif tex_proj and tex_proj.bib_paths:
        bib_paths = list(tex_proj.bib_paths)
    bib_entries = _parse_bib_files(bib_paths)
    bib_by_key = {e["key"]: e for e in bib_entries}

    def _loc_off(offset: int) -> str:
        return tex_proj.locate_offset(offset) if tex_proj else ""

    def _loc_q(quote: str) -> str:
        if not tex_proj or not quote:
            return ""
        sl, _ = tex_proj.locate_quote(quote)
        return sl

    # =========================================================
    # 0. INPUT / PARSE INTEGRITY CHECKS
    # =========================================================
    if not parsed.parse_integrity_ok:
        for err in parsed.parse_integrity_errors:
            _add(findings, "IN.parse", "Integrity", "FAIL", err, location=Path(parsed.path).name)
    if tex_proj:
        for iss in check_tex_pdf_consistency(tex_proj, parsed, Path(parsed.path)):
            _add(
                findings, iss["rule"], iss["category"], iss["severity"], iss["message"],
                search=iss.get("search", ""), location=iss.get("location", ""),
                source_loc=iss.get("location", ""), confirmed=iss["rule"] in {"AP.4", "C.7", "IN.compile"},
            )
        # Guard against hidden white-text prose injection (\textcolor{white}{...} / \color{white}) in TeX
        white_txt_words = 0
        white_offsets = []
        for wm in re.finditer(r"\\textcolor\{white\}\{([^{}]{20,})\}", tex_spot, re.I):
            wcnt = len(re.findall(r"[A-Za-z]+", wm.group(1)))
            if wcnt >= 8:
                white_txt_words += wcnt
                white_offsets.append(wm.start())
        if white_txt_words >= 20:
            for offset in white_offsets:
                _add(
                    findings, "IN.invisible_text", "Integrity", "FAIL",
                    f"Detected {white_txt_words} word(s) inside \\textcolor{{white}}{{...}} in LaTeX.",
                    search="\\textcolor{white}", source_loc=_loc_off(offset),
                    zone="appendix" if 0 <= app_idx <= offset else "main",
                )

    if parsed.dropped_small_prose_words >= 80:
        _add(
            findings, "IN.small_font_prose", "Integrity", "WARN",
            f"Dropped {parsed.dropped_small_prose_words} tiny-font prose words (<{parsed.body_size - 3.0:.1f}pt) in main body; avoid shrinking main prose to \\tiny.",
            location="Main body",
        )

    # =========================================================
    # 1. STRUCTURE & LENGTH BUDGET (S.2, S.3, S.5, S.8, S.9, S.10, S.12, SUB.1)
    # =========================================================
    sec_word_shares: dict[str, int] = collections.defaultdict(int)
    for p in parsed.paragraphs:
        if p.zone != "main_core":
            continue
        m = re.match(r"^(\d+|[IVX]+)\b", p.section)
        top_key = f"Sec {m.group(1)}" if m else p.section
        sec_word_shares[top_key] += len(p.text.split())
    tot_main_w = max(1, sum(sec_word_shares.values()))
    if len(sec_word_shares) >= 3:
        share_str = ", ".join(f"{k}: {w}w ({w/tot_main_w*100:.0f}%)" for k, w in sec_word_shares.items())
        _add(
            findings, "S.5", "Length/Budget", "INFO",
            f"Main-body section length budget ({tot_main_w}w across {prose_end_page(parsed)} main-core pages): {share_str}.",
            location="Main body",
        )
        for p_sec in parsed.sections:
            if p_sec["zone"] != "main_core":
                continue
            m = re.match(r"^(\d+)\.?\s+(.+)$", p_sec["title"])
            if not m:
                continue
            snum, stitle = m.group(1), m.group(2)
            if re.search(r"related|intro|conclu|eval|experiment|result", stitle, re.I):
                continue
            w = sec_word_shares.get(f"Sec {snum}", 0)
            if 0 < w < tot_main_w * 0.13 and snum in ("2", "3"):
                _add(
                    findings, "S.5", "Length/Budget", "WARN",
                    f"Core section '{p_sec['title']}' is thin ({w}w = {w/tot_main_w*100:.1f}% of main body; zlab S.5: ensure core contribution section has sufficient depth).",
                    search=p_sec["title"], location=f"p.{p_sec['page']}", source_loc=_loc_q(p_sec["title"]),
                )

    # SUB.1 uses the main-text boundary only. Overruns of an explicit
    # budget are handled by IN.page_limit in the CLI.
    end_pg = parsed.main_core_end_page
    fills = parsed.last_main_column_fills
    gap = parsed.last_main_page_bottom_gap_lines
    page_fill = sum(fills) / len(fills) if fills else None
    if page_limit is not None:
        assess = end_pg < page_limit or (end_pg == page_limit and bool(fills))
    else:
        # No inferred page budget. Keep the physical gap check for complete papers.
        assess = (parsed.ref_start_page and end_pg >= 4
                  and (gap >= 2.5 or (page_fill is not None and page_fill < 0.80)))
    if assess:
        shared = (parsed.ref_start_page == end_pg or parsed.app_start_page == end_pg
                  or any(p.zone == "post_conclusion" and p.page_start == end_pg for p in parsed.paragraphs))
        details = [f"Main text ends on p.{end_pg}"]
        if page_limit is not None:
            details.append(f"limit {page_limit} pages")
        if page_fill is not None:
            details.append(f"page fill {page_fill:.1%}")
            if parsed.is_two_col:
                details.append(f"last column {fills[-1]:.1%}")
        if gap:
            details.append(f"~{gap:g} lines below main text")
        if shared:
            details.append("other sections share this page")
        # A separate bibliography leaves the page budget easier to assess.
        # Across 84 such papers, P15 page fill and P25 final-column fill
        # are both about 82%. With no closing material, P15 is about 98%.
        short = page_limit is not None and end_pg < page_limit
        reach = min(page_fill, fills[-1]) if page_fill is not None else None
        if short or (reach is not None and reach < 0.80 and (page_limit is not None or not shared)):
            severity = "FAIL"
        elif page_limit is None or reach is None or reach < 0.98:
            severity = "WARN"
        else:
            severity = "INFO"
        last = next((p.last_line_text for p in reversed(parsed.paragraphs)
                     if p.zone == "main_core" and p.page_end == end_pg), "")
        _add(findings, "SUB.1", "Layout/Budget", severity, " · ".join(details),
             search=last, location=f"p.{end_pg}", source_loc=_loc_q(last) if last else "")
        findings[-1].update(
            why="Page averages can hide unused space in the final column.",
            criterion=(
                "Reach the last allowed page and fill ≥98% of the page and final column. "
                "High if a whole page is unused or either fill is below 80%."
                if page_limit is not None else
                "Review gaps of ≥2.5 lines or page fill below 80%. "
                "High requires fill below 80% on a page without closing sections or references."
            ),
        )

    max_lines = 24 if parsed.is_two_col else 12
    short_paras = [p for p in parsed.paragraphs if p.zone == "main_core" and not p.is_list_item and p.n_lines < 3]
    long_paras = [p for p in parsed.paragraphs if p.zone == "main_core" and not p.is_list_item and p.n_lines > max_lines]
    def paragraph_start(p):
        unit = "line" if p.n_lines == 1 else "lines"
        return f"{p.n_lines} {unit} · " + " ".join(p.text.split()[:6]) + "…"

    for p in short_paras:
        _add(
            findings, "S.2", "Structure", "WARN",
            f"Short paragraph ({p.n_lines} lines < 3); merge with neighbor if possible.",
            search=p.text[:90], match=paragraph_start(p),
            location=f"p.{p.page_start} ({p.section})", source_loc=_loc_q(p.text[:90]),
        )
    for p in long_paras:
        _add(
            findings, "S.2", "Structure", "WARN",
            f"Very long paragraph ({p.n_lines} lines > {max_lines} in {'2-col' if parsed.is_two_col else '1-col'}); split into single-point paragraphs (S.1/S.2).",
            search=p.text[:90], match=paragraph_start(p),
            location=f"p.{p.page_start} ({p.section})", source_loc=_loc_q(p.text[:90]),
        )

    if parsed.abstract_text:
        abs_w = len(re.findall(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?", parsed.abstract_text))
        if (not parsed.is_two_col and parsed.abstract_lines > 18) or (parsed.is_two_col and parsed.abstract_lines > 28) or abs_w > 225:
            _add(
                findings, "S.3", "Structure", "WARN",
                f"Abstract is {parsed.abstract_lines} lines / {abs_w} words (zlab S.3 targets <=18 single-col lines).",
                search=parsed.abstract_text[:90], location="Abstract (p.1)", source_loc=_loc_q(parsed.abstract_text[:90]),
            )

    if tex_nc:
        sec_matches = list(re.finditer(r"\\section\*?\{([^}]+)\}", tex_main))
        for idx, m in enumerate(sec_matches):
            if re.search(r"related\s+work", m.group(1), re.I):
                if idx == 1 and len(sec_matches) >= 4:
                    _add(
                        findings, "S.8", "Structure", "INFO",
                        f"Related Work is Section {idx+1} (right after Intro); zlab S.8 recommends placing Related Work before Conclusion unless background is strictly required first.",
                        search=f"\\section{{{m.group(1)}}}", location=f"Section {idx+1}", source_loc=_loc_off(m.start()),
                    )
                rw_start = m.end()
                rw_end = sec_matches[idx + 1].start() if idx + 1 < len(sec_matches) else len(tex_main)
                rw_body = tex_main[rw_start:rw_end]
                if r"\subsection" in rw_body:
                    _add(
                        findings, "S.9", "Structure", "WARN",
                        "Related Work uses \\subsection; zlab S.9 recommends \\paragraph{} topics (2-4 paragraphs).",
                        search=r"\subsection", location="Related Work", source_loc=_loc_off(rw_start + rw_body.find(r"\subsection")),
                    )
                rw_paras = [
                    x.strip()
                    for x in re.split(r"\n\s*\n", re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", "", rw_body, flags=re.S))
                    if len(x.strip()) > 60 and not x.strip().startswith("\\begin{figure")
                ]
                if len(rw_paras) > 4:
                    _add(
                        findings, "S.9", "Structure", "WARN",
                        f"Related Work has {len(rw_paras)} paragraphs (zlab S.9 recommends 2-4).",
                        search=f"\\section{{{m.group(1)}}}", location="Related Work", source_loc=_loc_off(m.start()),
                    )

        for m in sec_matches:
            if re.fullmatch(r"Conclusion", m.group(1).strip(), re.I):
                _add(
                    findings, "S.10", "Structure", "INFO",
                    "Section titled 'Conclusion' (zlab S.10 suggests 'Conclusion and Discussion' to invite forward-looking implications beyond abstract summary).",
                    search=f"\\section{{{m.group(1)}}}", location="Conclusion", source_loc=_loc_off(m.start()),
                )

        for m in re.finditer(r"\\subsubsection\*?\{([^}]+)\}", tex_spot):
            _add(
                findings, "S.12", "Structure", "FAIL",
                f"Uses \\subsubsection{{{m.group(1)}}} (zlab S.12 forbids subsubsections).",
                search=m.group(0), location="Appendix" if 0 <= app_idx <= m.start() else "Main body", source_loc=_loc_off(m.start()),
            )
        all_main_secs = list(re.finditer(r"\\section\*?\{([^}]+)\}", tex_spot))
        for i, sm in enumerate(all_main_secs):
            s_end = all_main_secs[i + 1].start() if i + 1 < len(all_main_secs) else len(tex_spot)
            subs = list(re.finditer(r"\\subsection\*?\{([^}]+)\}", tex_spot[sm.end():s_end]))
            if len(subs) == 1:
                _add(
                    findings, "S.12", "Structure", "FAIL",
                    f"Section '{sm.group(1)}' contains only one lone subsection '{subs[0].group(1)}' (zlab S.12: merge or add another).",
                    search=f"\\subsection{{{subs[0].group(1)}}}", location=("Appendix · " if 0 <= app_idx <= sm.start() else "") + sm.group(1),
                    source_loc=_loc_off(sm.end() + subs[0].start()),
                )

    # =========================================================
    # 2. LANGUAGE (L.1, L.2, L.5, L.6, L.8, L.9, L.10)
    # =========================================================
    blocks = list(spot_blocks(parsed))
    full_prose_pdf = "\n\n".join(p.text for p in blocks)
    prose_src = _strip_math_and_cmds_for_prose(tex_spot) if tex_spot else full_prose_pdf

    def prose_location(offset):
        for p in blocks:
            if offset < len(p.text):
                return f"{prefix(p)}p.{p.page_start} {p.section}"
            offset -= len(p.text) + 2
        return ""

    wordy_pats = [
        (r"\bin order to\b", "in order to -> to"),
        (r"\bdue to the fact that\b", "due to the fact that -> because"),
        (r"\bit is worth noting that\b", "it is worth noting that -> cut"),
        (r"\bit should be noted that\b", "it should be noted that -> cut"),
        (r"\ba (?:method|framework|system|approach) that (?:is able to|can)\b", "wordy 'a method that can...'"),
        (r"\bfor the purpose of\b", "for the purpose of -> for / to"),
        (r"\ba large number of\b", "a large number of -> many"),
    ]
    for pat, hint in wordy_pats:
        for m in re.finditer(pat, full_prose_pdf, re.I):
            ctx = full_prose_pdf[max(0, m.start() - 25):min(len(full_prose_pdf), m.end() + 40)].strip()
            _add(findings, "L.1", "Language", "WARN", f"Wordy phrase ({hint}).", search=ctx, match=m[0], location=prose_location(m.start()), source_loc=_loc_q(ctx))

    hype_re = re.compile(
        r"\b(novel|groundbreaking|revolutionary|unprecedented|strikingly|remarkably|decisively|dramatically|game-changing|compelling)\b",
        re.I,
    )
    for m in hype_re.finditer(full_prose_pdf):
        ctx = full_prose_pdf[max(0, m.start() - 30):min(len(full_prose_pdf), m.end() + 45)].strip()
        _add(
            findings, "L.2", "Language", "WARN",
            f"Self-praising or hype modifier '{m.group(0)}' (zlab L.2: use plain descriptive wording).",
            search=ctx, match=m[0], location=prose_location(m.start()), source_loc=_loc_q(ctx),
        )

    # L.5 Consensus claim without citation in the SAME sentence (supports LaTeX \cite, parenthetical/inline Author (Yr), numbered [12], & alpha [Vas17])
    uncited_re = re.compile(
        r"\b(commonly assumed|widely believed|widely accepted|well[- ]known|generally assumed|conventional wisdom|commonly thought)\b",
        re.I,
    )
    for sentence in re.finditer(r".+?(?:(?<=[.!?])(?=\s)|(?=\n\n)|\Z)", prose_src, re.S):
        sent = sentence[0]
        m = uncited_re.search(sent)
        if not m:
            continue
        has_cite = (
            r"\cite" in sent
            or bool(re.search(r"\([A-Z][^()]{0,60}(?:19|20)\d\d", sent))
            or bool(re.search(r"[A-Z][A-Za-z'\-]+(?:\s+(?:et\s+al\.?|(?:and|&)\s+[A-Z][A-Za-z'\-]+))?\s*\(\s*(?:19|20)\d\d[a-z]?\s*\)", sent))
            or bool(re.search(r"\[\d{1,3}(?:\s*[-–,]\s*\d{1,3})*\]", sent))
            or bool(re.search(r"\[[A-Za-z]{2,8}\d{2}[a-z]?(?:\s*,\s*[A-Za-z]{2,8}\d{2}[a-z]?)*\]", sent))
        )
        if not has_cite:
            _add(
                findings, "L.5", "Language", "WARN",
                f"Consensus claim '{m.group(0)}' appears without a citation in the same sentence.",
                search=sent.strip()[:120], match=m[0],
                location="" if tex_spot else prose_location(sentence.start()+m.start()),
                source_loc=_loc_off(sentence.start()+m.start()),
            )

    ai_only_re = re.compile(
        r"\b(delve|delves|delving|underscore|underscores|underscoring|pivotal|tapestry|holistic|nuanced|multifaceted|seamlessly|paramount|testament|meticulous|meticulously|myriad|plethora|catalyst|leverage|leverages|leveraging)\b",
        re.I,
    )
    for m in ai_only_re.finditer(full_prose_pdf):
        ctx = full_prose_pdf[max(0, m.start() - 30):min(len(full_prose_pdf), m.end() + 45)].strip()
        _add(findings, "L.6", "Language", "WARN", f"Clichéd AI-sounding word '{m.group(0)}' (zlab L.6).", search=ctx, match=m[0], location=prose_location(m.start()), source_loc=_loc_q(ctx))

    # L.8 Contractions (checked across main body AND appendix; normalizes curly apostrophes and ignores quoted examples)
    all_prose_pdf = full_prose_pdf
    all_prose_unquoted = re.sub(r"(?:“[^”]{1,240}”|\"[^\"]{1,240}\"|``[^']{1,240}'')", mask, all_prose_pdf)
    all_prose_norm_apos = all_prose_unquoted.replace("’", "'").replace("‘", "'")
    contr_re = re.compile(
        r"\b(?:isn't|aren't|wasn't|weren't|don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|hasn't|haven't|hadn't|it's|that's|there's|we're|they're|you're|we've|they've|let's)\b",
        re.I,
    )
    for m in contr_re.finditer(all_prose_norm_apos):
        ctx = all_prose_norm_apos[max(0, m.start() - 25):min(len(all_prose_norm_apos), m.end() + 35)].strip()
        _add(findings, "L.8", "Language", "WARN", f"Contraction '{m.group(0)}' in academic prose (zlab L.8: expand unless inside a verbatim quote).", search=ctx, match=m[0], location=prose_location(m.start()), source_loc=_loc_q(ctx))

    # Split small caps can look like multiple undefined acronyms.
    acr_text = re.sub(r"\b[A-Z]\s+[A-Z]{2,}(?:\s+(?:[-‐‑]\s*)?[A-Z]\s+[A-Z]{2,})+\b", mask, full_prose_pdf)
    _, unexp_acrs = find_acronyms_and_definitions(acr_text)
    for item in unexp_acrs:
        _add(
            findings, "L.9", "Language", "WARN",
            f"Acronym '{item['acronym']}' appears without an adjacent full-name expansion or citation at first use.",
            search=item["context"], match=item["acronym"],
            location=prose_location(acr_text.index(item["context"]) + item["context"].index(item["acronym"])),
            source_loc=_loc_q(item["context"]),
        )

    for m in re.finditer(r"(?<!\w)(i\.e\.|e\.g\.)(?!\s*,)", full_prose_pdf):
        ctx = full_prose_pdf[max(0, m.start() - 20):min(len(full_prose_pdf), m.end() + 35)].strip()
        _add(findings, "L.10", "Language", "WARN", f"'{m.group(1)}' missing trailing comma (zlab L.10: write 'e.g.,' / 'i.e.,').", search=ctx, match=m[0], location=prose_location(m.start()), source_loc=_loc_q(ctx))

    # =========================================================
    # 3. FORMATTING & CONSISTENCY (F.1 - F.9)
    # =========================================================
    if tex_nc:
        eg_ital = len(re.findall(r"\\(?:emph|textit)\{(?:e\.g\.|i\.e\.)", tex_spot))
        eg_plain = len(re.findall(r"(?<!\{)\b(?:e\.g\.|i\.e\.)", tex_spot))
        if eg_ital > 0 and eg_plain > 0:
            _add(
                findings, "F.1", "Formatting", "WARN",
                f"Inconsistent styling of e.g./i.e.: {eg_ital} italicized vs {eg_plain} roman (zlab F.1: pick one).",
                search="e.g.",
            )

        hyphs = set(re.findall(r"\b([a-z]{3,}-[a-z]{3,})\b", tex_spot.lower()))
        for h in sorted(hyphs):
            joined = h.replace("-", "")
            spaced = h.replace("-", " ")
            if h in ("e-mail", "co-author", "t-test"):
                continue
            n_h = len(re.findall(r"\b" + re.escape(h) + r"\b", tex_spot, re.I))
            n_j = len(re.findall(r"\b" + re.escape(joined) + r"\b", tex_spot, re.I))
            n_s = len(re.findall(r"\b" + re.escape(spaced) + r"\b", tex_spot, re.I))
            if n_h >= 2 and n_j >= 2:
                _add(findings, "F.1", "Formatting", "WARN", f"Inconsistent hyphenation: '{h}' ({n_h}x) vs '{joined}' ({n_j}x).", search=f"{h} / {joined}")
            elif n_h >= 2 and n_s >= 2 and h.split("-")[0] in {"sub", "multi", "single", "pre", "post", "fine", "red", "raw", "log", "open", "cross"}:
                _add(findings, "F.1", "Formatting", "WARN", f"Inconsistent hyphenation: '{h}' ({n_h}x) vs '{spaced}' ({n_s}x).", search=f"{h} / {spaced}")

        dash_hits = []
        for m in re.finditer(r"(?:---|(?<![0-9a-zA-Z\\$\{])--(?![0-9a-zA-Z\$\}])|—)", prose_src):
            ctx = prose_src[max(0, m.start() - 30):min(len(prose_src), m.end() + 35)].strip()
            if "& --" in ctx or "-- &" in ctx or "-- \\\\" in ctx or r"\text{--}" in ctx:
                continue
            dash_hits.append((ctx, m.start()))
        if len(dash_hits) > 2:
            for ctx, offset in dash_hits:
                _add(findings, "F.2", "Formatting", "WARN", f"Found {len(dash_hits)} punctuation dashes (--- / -- / —); zlab F.2 recommends at most a couple.", search=ctx, source_loc=_loc_off(offset))

    for p in parsed.paragraphs:
        if spot_prose(p) and len(p.inline_bold_phrases) >= 3:
            _add(
                findings, "F.3", "Formatting", "WARN",
                f"Paragraph has {len(p.inline_bold_phrases)} inline bold spans ({', '.join(p.inline_bold_phrases)}); zlab F.3 warns against bold overuse.",
                search=p.text[:100], location=f"{prefix(p)}p.{p.page_start} ({p.section})", source_loc=_loc_q(p.text[:90]),
            )

    mid_proper = set(re.findall(r"(?<=[a-z]\s)([A-Z][a-z]{3,})\b", full_prose_pdf))
    common_cap_ok = {"Table", "Figure", "Section", "Appendix", "Equation", "Algorithm", "First", "Second", "Third", "Across", "Adding", "Removing", "Excluding", "Comparing", "Isolating"}
    for m in re.finditer(r"[a-z]:\s+([A-Z][a-z]{3,})\b", full_prose_pdf):
        w = m.group(1)
        if w in common_cap_ok or w in mid_proper:
            continue
        ctx = full_prose_pdf[max(0, m.start() - 25):min(len(full_prose_pdf), m.end() + 35)].strip()
        _add(findings, "F.4", "Formatting", "INFO", f"Capitalized word '{w}' after colon (zlab F.4: avoid unnecessary capitalization after colons).", search=ctx, location=prose_location(m.start()), source_loc=_loc_q(ctx))

    if tex_spot:
        p_heads = []
        for pm in re.finditer(r"\\paragraph\{", tex_spot):
            ph, _ = _extract_braced_from(tex_spot, pm.end() - 1)
            if ph.strip():
                p_heads.append((ph.strip(), pm.start()))
        if p_heads:
            with_dot = [(h, o) for h, o in p_heads if h.endswith((".", "?", "!", ":"))]
            no_dot = [(h, o) for h, o in p_heads if not h.endswith((".", "?", "!", ":"))]
            if with_dot and no_dot:
                for heading, offset in no_dot:
                    _add(
                        findings, "F.5", "Formatting", "WARN",
                        f"Inconsistent \\paragraph{{}} ending punctuation: {len(with_dot)} end with punctuation vs {len(no_dot)} without.",
                        search=f"\\paragraph{{{heading}}}", source_loc=_loc_off(offset),
                    )

        prec_hits = list(re.finditer(r"\b\d+\.\d{2}\s*\\%", tex_spot))
        for m in prec_hits:
            _add(findings, "F.6", "Formatting", "WARN", "Use one decimal for percentages.",
                 search=m[0], source_loc=_loc_off(m.start()))

        math_pct = list(re.finditer(r"\$\d+(?:\.\d+)?\\%\$", prose_src))
        plain_pct = list(re.finditer(r"(?<!\$)\b\d+(?:\.\d+)?\\%(?!\$)", prose_src))
        if len(math_pct) >= 2 and len(plain_pct) >= 2:
            for m in sorted(math_pct + plain_pct, key=lambda m: m.start()):
                _add(
                    findings, "F.7", "Formatting", "WARN",
                    f"Mixed percentages in prose ({len(math_pct)} math-mode and {len(plain_pct)} plain).",
                    search=m[0], source_loc=_loc_off(m.start()),
                )

        prose_no_tt = re.sub(r"\\texttt\{[^{}]*\}", mask, prose_src)
        prose_no_tt = re.sub(r"\\verb\|[^|]*\|", mask, prose_no_tt)
        sq_matches = list(re.finditer(r'(?<!\\)"[A-Za-z][^"\n]{1,40}"', prose_no_tt))
        for m in sq_matches:
            _add(
                findings, "F.8", "Formatting", "WARN",
                f"Found {len(sq_matches)} straight ASCII quote(s) in prose (use LaTeX ``...'' instead of \"...\").",
                search=m.group(0), source_loc=_loc_off(m.start()),
            )

        no_tilde = list(re.finditer(r"\b(?:Figure|Fig\.|Table|Tab\.|Section|Sec\.|Appendix|Equation|Eq\.)[ \t]+\\ref\{[^}]+\}", tex_spot))
        for m in no_tilde:
            _add(
                findings, "F.9", "Formatting", "WARN",
                f"Found {len(no_tilde)} cross-reference(s) using regular space instead of non-breaking '~' before \\ref (prevents orphan 'Figure' at line end).",
                search=m.group(0), source_loc=_loc_off(m.start()),
            )

    # =========================================================
    # 4. LAYOUT & MICRO-TYPOGRAPHY
    # =========================================================
    from ..layout import tail_findings, tails
    for rule, loc, quote, text in tail_findings(parsed):
        message = ("Review the short final line." if rule == "LA.1a"
                   else "Review the word split across the final two lines.")
        _add(findings, rule, "Layout", "FAIL", message, search=quote, location=loc,
             source_loc=_loc_q(text[-80:]))
    widow_paras = [p for p in parsed.paragraphs if p.is_widow_para and not any(tails(p))
                   and prose_ending(p) and p.col >= 0 and p.end_col >= 0]
    for wp in widow_paras:
        _add(
            findings, "LA.1c", "Layout", "WARN",
            f"Widow paragraph: final single line spills alone onto p.{wp.page_end} col {wp.end_col}.",
            search=wp.last_line_text or wp.text[-80:], location=f"{prefix(wp)}p.{wp.page_end} ({wp.section})",
            source_loc=_loc_q(wp.text[-80:]),
        )
    for oh in parsed.orphan_headings:
        _add(
            findings, "LA.2", "Layout", "WARN",
            f"Orphan heading near bottom of p.{oh['page']} col {oh['col']} with <=1 body line below it.",
            search=oh["heading"], zone=oh.get("zone"), location=f"p.{oh['page']}", source_loc=_loc_q(oh["heading"]),
        )
    # LA.3 Overfull hbox: prefer compiler-verified fresh main.log overfulls, plus PDF geometry fallback
    logged = set()
    if tex_proj and tex_proj.log_path and tex_proj.log_overfulls:
        pdf_p = Path(parsed.path)
        if not pdf_p.exists() or tex_proj.log_path.stat().st_mtime >= pdf_p.stat().st_mtime - 5.0:
            for lov in tex_proj.log_overfulls:
                name = lov.get("file") or tex_proj.root_tex.name
                start, end = lov["line_start"], lov["line_end"]
                logged.add((name, start, end))
                _add(findings, "LA.3", "Layout", "WARN",
                     f"Compiler-reported Overfull \\hbox (+{lov['over_pt']}pt too wide).",
                     location=f"{name}:{start}-{end}", source_loc=f"{name}:{start}")
    for ov in parsed.overfull_lines:
        source = _loc_q(ov["quote"])
        file, _, line = source.rpartition(":")
        if line.isdigit() and any(file == f and a <= int(line) <= b for f, a, b in logged):
            continue
        _add(findings, "LA.3", "Layout", "WARN",
             f"Overfull {ov['kind']} extends +{ov['over_pt']}pt past right margin.",
             search=ov["quote"], location=f"p.{ov['page']} col {ov['col']}", source_loc=source, zone=ov["zone"])
    for hl in parsed.hyphen_ladders:
        if hl["count"] < 4:
            continue
        _add(
            findings, "LA.4", "Layout", "WARN",
            f"Hyphen ladder: {hl['count']} consecutive lines end with '-' on p.{hl['page']} col {hl['col']}.",
            search=hl["quote"], zone=hl["zone"], location=f"p.{hl['page']}",
        )

    # =========================================================
    # 5. CITATIONS & BIBTEX HYGIENE (C.3, C.5, C.6, C.7, C.8, C.9)
    # =========================================================
    # A low count alone cannot establish a missing source.
    if parsed.n_references == 0:
        _add(
            findings, "C.3", "Citations", "WARN",
            "No bibliography entries detected.",
            search="References", location="References",
        )
    elif parsed.n_references < 35:
        _add(
            findings, "C.3", "Citations", "WARN",
            f"{parsed.n_references} references (below the 35-reference advisory threshold).",
            search="References", location="References",
        )

    cited_keys_in_tex: set[str] = set()
    nocite_keys_in_tex: set[str] = set()
    if tex_nc:
        for cm in REAL_CITE_CMD_RE.finditer(tex_nc):
            for k in cm.group(1).split(","):
                ks = k.strip()
                if ks and "#" not in ks and "\\" not in ks:
                    cited_keys_in_tex.add(ks)
        for nm in re.finditer(r"\\nocite\s*\{([^}]+)\}", tex_nc):
            for k in nm.group(1).split(","):
                ks = k.strip()
                if ks and ks != "*" and "#" not in ks and "\\" not in ks:
                    nocite_keys_in_tex.add(ks)

        raw_cites = list(re.finditer(r"\\cite\{[^}]+\}", tex_nc))
        citep_cnt = len(re.findall(r"\\citep(?:\[[^\]]*\])*\{", tex_nc))
        if raw_cites and r"\usepackage" in tex_nc and "acl" in tex_nc and citep_cnt == 0:
            for m in raw_cites:
                _add(findings, "C.5", "Citations", "WARN", f"Uses raw \\cite{{}} ({len(raw_cites)}x) under acl.sty instead of explicit \\citep{{}} / \\citet{{}} (zlab C.5).", search=m.group(0), source_loc=_loc_off(m.start()))
        # C.5: \citep used as grammatical component (author-year ONLY! In numeric natbib `in [29]` is valid prose!)
        is_numeric_cites = (
            parsed.citation_style == "numbered"
            or bool(tex_proj and tex_proj.natbib_num_style in ("square", "round", "super"))
        )
        if not is_numeric_cites:
            c5_seen: set[int] = set()
            for m in re.finditer(r"(?<![A-Za-z])\b(?:in|of|by|from|following)[\s~]+\\citep(?:\[[^\]]*\])*\{[^}]+\}", tex_nc, re.I):
                c5_seen.add(m.start())
                _add(findings, "C.5", "Citations", "FAIL", "Likely \\citep used where \\citet is needed (citation is a grammatical component).", search=m.group(0).strip(), source_loc=_loc_off(m.start()))
            for m in re.finditer(
                r"(?:\A|\n[ \t]*\n|[.!?][ \t\n]+)[ \t]*\\citep(?:\[[^\]]*\])*\{[^}]+\}\s+(?:show|shows|propose|proposes|introduce|introduces|find|finds|demonstrate|demonstrates|evaluate|evaluates|report|reports|highlight|highlights)\b",
                tex_nc,
            ):
                if m.start() not in c5_seen:
                    _add(findings, "C.5", "Citations", "FAIL", "Likely \\citep used where \\citet is needed (citation is a grammatical subject).", search=m.group(0).strip(), source_loc=_loc_off(m.start()))

        if not (tex_proj and tex_proj.natbib_num_style == "super"):
            for m in re.finditer(r"[A-Za-z0-9.,;:!?]\\cite[pt]?(?:\[[^\]]*\])*\{[^}]+\}", tex_nc):
                ctx = tex_nc[max(0, m.start() - 20):min(len(tex_nc), m.end() + 15)].strip()
                _add(findings, "C.8", "Citations", "FAIL", "Missing space or '~' before citation command.", search=ctx, source_loc=_loc_off(m.start()))

        if r"\nocite{*}" in tex_nc and len(cited_keys_in_tex) < 5:
            _add(
                findings, "C.nocite", "Citations", "WARN",
                f"Uses \\nocite{{*}} while explicitly citing only {len(cited_keys_in_tex)} key(s) in TeX; avoid padding References with uncited entries.",
                search=r"\nocite{*}",
            )
        if bib_by_key:
            missing_bib_keys = sorted(k for k in (cited_keys_in_tex | nocite_keys_in_tex) if k not in bib_by_key)
            for key in missing_bib_keys:
                _add(findings, "C.7", "Citations", "FAIL", "Citation keys not found in the bibliography.",
                     search=key, source_loc=_loc_q(key), confirmed=True)

            out_of_order = []
            for m in re.finditer(r"\\cite[pt]?(?:\[[^\]]*\])*\{([^}]+)\}", tex_nc):
                keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
                if len(keys) < 2:
                    continue
                yrs = []
                for k in keys:
                    e = bib_by_key.get(k)
                    if e and re.fullmatch(r"\d{4}", e["fields"].get("year", "")):
                        yrs.append((int(e["fields"]["year"]), k))
                if len(yrs) >= 2 and [y for y, _ in yrs] != sorted(y for y, _ in yrs):
                    out_of_order.append((m.group(0), [(k, y) for y, k in yrs], m.start()))
            for cmd, ky, off in out_of_order:
                _add(findings, "C.9", "Citations", "WARN", f"Multi-citation not in chronological order ({', '.join(f'{k}:{y}' for k, y in ky)}).", search=cmd, source_loc=_loc_off(off))

    if bib_entries:
        # Audit ONLY actually cited entries when TeX is present (closes unused-bib padding hack!)
        active_bib = [e for e in bib_entries if (not cited_keys_in_tex or e["key"] in cited_keys_in_tex)]
        if not active_bib:
            active_bib = bib_entries
        seen_titles: dict[str, tuple[str, str]] = {}
        full_conf_entries = []
        vol_page_entries = []
        arxiv_entries = []
        for e in active_bib:
            t_norm = re.sub(r"[^a-z0-9]+", " ", e["fields"].get("title", "").lower()).strip()
            if t_norm and t_norm in seen_titles:
                prev_k, prev_loc = seen_titles[t_norm]
                _add(findings, "C.7", "Citations", "FAIL", f"Duplicate BibTeX entry: '{e['key']}' duplicates '{prev_k}' ({prev_loc}).", search=e["key"], location=f"{e['file']}:{e['line']}", source_loc=f"{e['file']}:{e['line']}")
            elif t_norm:
                seen_titles[t_norm] = (e["key"], f"{e['file']}:{e['line']}")
            bt = e["fields"].get("booktitle", "")
            if len(bt) > 25 and re.search(r"proceedings|advances|international|annual meeting", bt, re.I):
                full_conf_entries.append(e)
            if any(k in e["fields"] for k in ("pages", "volume", "number")):
                vol_page_entries.append(e)
            if "arxiv" in (e["fields"].get("journal", "") + e["fields"].get("eprint", "")).lower():
                arxiv_entries.append(e)

        def bib_locations(entries, severity, message):
            for entry in entries:
                _add(findings, "C.6", "Citations", severity, message, search=entry["key"],
                     source_loc=f"{entry['file']}:{entry['line']}")

        bib_locations(full_conf_entries, "WARN",
                      f"{len(full_conf_entries)}/{len(active_bib)} cited entries use full conference names.")
        bib_locations(vol_page_entries, "INFO", "Cited entries include volume or page fields.")
        bib_locations(arxiv_entries, "INFO", "Check cited preprints for published versions.")
        misc_entries = [e for e in active_bib if e["type"] in ("misc", "online", "unpublished")]
        if len(misc_entries) >= 5 and len(misc_entries) / len(active_bib) >= 0.18:
            bib_locations(misc_entries, "WARN",
                          f"{len(misc_entries)}/{len(active_bib)} cited entries are web or unpublished sources.")

    # =========================================================
    # 6. APPENDIX FORMAT & NAVIGATION (Per policy: NO length/sparse-page/density penalties!)
    # =========================================================
    if parsed.app_start_page:
        app_pages = parsed.n_pages - parsed.app_start_page + 1
        if app_pages > 5 and tex_app and not re.search(r"(?:minitoc|tableofcontents|Appendix\s+Contents|\\section\*?\{[^}]*Contents)", tex_app, re.I):
            _add(findings, "AP.7", "Appendix", "INFO", f"Appendix is {app_pages} pages without a Table of Contents (long/dense appendices are fine; a quick TOC helps reviewers navigate).", search=r"\appendix", location="Appendix")

    if tex_nc:
        # Strip \iffalse ... \fi blocks before checking \ref targets
        tex_ref_scan = re.sub(r"\\iffalse\b.*?\\fi\b", lambda m: " " * len(m.group(0)), tex_nc, flags=re.S)
        _ref_cmd_re = re.compile(
            r"\\(?:ref|eqref|autoref|cref|Cref|pageref|vref|Vref|nameref|labelcref|labelcpageref|namecref|nameCref|lcnamecref)\*?\s*\{([^}]+)\}"
        )
        _ref_range_re = re.compile(
            r"\\(?:cref|Cref|cpageref|Cpageref|vref|Vref)range\*?\s*\{([^}]+)\}\s*\{([^}]+)\}"
        )

        # Collect wrapper macros around \ref* / \crefrange* (including local .sty files + fixed-point nested macros!)
        ref_macro_meta: dict[str, dict[str, Any]] = {}
        ref_macro_def_spans: list[tuple[int, int]] = []
        raw_ref_macros: list[tuple[str, int, bool, str, str]] = []

        def _harvest_ref_macros(src: str, record_spans: bool) -> None:
            for nm in re.finditer(
                r"\\(?:re|provide)?newcommand\*?\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))(?:\s*\[(\d+)\](?:\s*\[([^\]]*)\])?)?\s*\{",
                src,
            ):
                cmd_nm = nm.group(1) or nm.group(2)
                mbody, end_pos = _extract_braced_from(src, nm.end() - 1)
                if record_spans:
                    ref_macro_def_spans.append((nm.start(), end_pos))
                raw_ref_macros.append((
                    cmd_nm, int(nm.group(3)) if nm.group(3) else 0, nm.group(4) is not None, nm.group(4) or "", mbody
                ))
            for dm in re.finditer(r"\\def\s*\\([A-Za-z@]+)([^{]*)\{", src):
                mbody, end_pos = _extract_braced_from(src, dm.end() - 1)
                if record_spans:
                    ref_macro_def_spans.append((dm.start(), end_pos))
                p_nums = [int(x) for x in re.findall(r"#(\d)", dm.group(2))]
                raw_ref_macros.append((dm.group(1), max(p_nums) if p_nums else 0, False, "", mbody))
            for xm in re.finditer(
                r"\\(?:New|Renew|Provide|Declare)DocumentCommand\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))\s*\{([^{}]*)\}\s*\{",
                src,
            ):
                cmd_nm = xm.group(1) or xm.group(2)
                mbody, end_pos = _extract_braced_from(src, xm.end() - 1)
                if record_spans:
                    ref_macro_def_spans.append((xm.start(), end_pos))
                n_a, has_o1, o1_def = parse_xparse_argspec(xm.group(3))
                raw_ref_macros.append((cmd_nm, n_a, has_o1, o1_def, mbody))

        local_sty_defs = getattr(tex_proj, "local_sty_defs", "") if tex_proj is not None else ""
        if local_sty_defs:
            _harvest_ref_macros(local_sty_defs, record_spans=False)
        _harvest_ref_macros(tex_ref_scan, record_spans=True)

        # Pass 0: direct wrappers of built-in \ref* / \crefrange*
        for cmd_nm, n_args, has_opt1, opt1_def, mbody in raw_ref_macros:
            rhits = [rm.group(1).strip() for rm in _ref_cmd_re.finditer(mbody)]
            for rrm in _ref_range_re.finditer(mbody):
                rhits.extend([rrm.group(1).strip(), rrm.group(2).strip()])
            if rhits:
                ref_macro_meta[cmd_nm] = {"n_args": n_args, "has_opt1": has_opt1, "opt1_default": opt1_def, "tpls": rhits}

        # Fixed-point passes 1..4: resolve 2+ level nested ref wrappers (\newcommand\mytab[1]{Table~\tref{#1}})
        def _expand_ref_macro_calls(src: str, meta_map: dict[str, dict[str, Any]], skip_defs: bool = False) -> list[tuple[str, int]]:
            if not meta_map:
                return []
            rm_re_l = re.compile(
                r"\\(" + "|".join(re.escape(c) for c in sorted(meta_map.keys(), key=len, reverse=True)) + r")(?![A-Za-z@])\*?\s*(?:\[([^\]]*)\])?"
            )
            hits: list[tuple[str, int]] = []
            for m_call in rm_re_l.finditer(src):
                if skip_defs and (_in_ref_def(m_call.start()) or (doc_start_ref != -1 and m_call.start() < doc_start_ref)):
                    continue
                meta_c = meta_map[m_call.group(1)]
                n_mand = max(0, meta_c["n_args"] - (1 if meta_c["has_opt1"] else 0))
                pos_c = m_call.end()
                mvals_c: list[str] = []
                ok_c = True
                for _ in range(n_mand):
                    while pos_c < len(src) and src[pos_c] in " \t\n":
                        pos_c += 1
                    if pos_c >= len(src) or src[pos_c] != "{":
                        ok_c = False
                        break
                    val_c, pos_c = _extract_braced_from(src, pos_c)
                    mvals_c.append(val_c)
                if not ok_c:
                    continue
                amap_c: dict[int, str] = {}
                if meta_c["has_opt1"]:
                    amap_c[1] = m_call.group(2) if m_call.group(2) is not None else meta_c["opt1_default"]
                    for idx_m, mv in enumerate(mvals_c, start=2):
                        amap_c[idx_m] = mv
                else:
                    for idx_m, mv in enumerate(mvals_c, start=1):
                        amap_c[idx_m] = mv
                for tpl in meta_c["tpls"]:
                    res_t = re.sub(r"#(\d)", lambda mm: amap_c.get(int(mm.group(1)), mm.group(0)), tpl)
                    hits.append((res_t, m_call.start()))
            return hits

        for _rpass in range(4):
            added_ref = False
            for cmd_nm, n_args, has_opt1, opt1_def, mbody in raw_ref_macros:
                if cmd_nm in ref_macro_meta:
                    continue
                exp_hits = [t for t, _ in _expand_ref_macro_calls(mbody, ref_macro_meta, skip_defs=False)]
                if exp_hits:
                    ref_macro_meta[cmd_nm] = {"n_args": n_args, "has_opt1": has_opt1, "opt1_default": opt1_def, "tpls": exp_hits}
                    added_ref = True
            if not added_ref:
                break

        def _in_ref_def(off: int) -> bool:
            return any(s <= off < e for s, e in ref_macro_def_spans)

        doc_start_ref = tex_ref_scan.find(r"\begin{document}")
        body_for_labels = tex_ref_scan[doc_start_ref:] if doc_start_ref != -1 else tex_ref_scan
        definitions = collections.defaultdict(list)

        def float_zone(offset: int) -> str:
            return "appendix" if 0 <= app_idx <= offset else "main"

        label_offsets: dict[str, int] = {}
        labels: set[str] = set()
        for lm in re.finditer(r"\\label\s*\{([^}]+)\}", tex_ref_scan):
            if _in_ref_def(lm.start()):
                continue
            lk = lm.group(1).strip()
            if lk and "#" not in lk and "\\" not in lk:
                labels.add(lk)
                label_offsets.setdefault(lk, lm.start())
                if doc_start_ref == -1 or lm.start() >= doc_start_ref:
                    definitions[lk].append(lm.start())
        for lm in re.finditer(r"\blabel\s*=\s*\{([^}]+)\}", body_for_labels):
            lk = lm.group(1).strip()
            if lk and "#" not in lk and "\\" not in lk:
                labels.add(lk)
                label_offsets.setdefault(lk, max(0, doc_start_ref) + lm.start())

        ref_names: set[str] = set()
        ref_offsets = collections.defaultdict(set)
        for m in _ref_cmd_re.finditer(tex_ref_scan):
            if _in_ref_def(m.start()):
                continue
            raw_arg = m.group(1)
            if "#" in raw_arg or "\\" in raw_arg:
                continue
            for part in raw_arg.split(","):
                k = part.strip()
                if k:
                    ref_names.add(k)
                    ref_offsets[k].add(m.start())
        for m in _ref_range_re.finditer(tex_ref_scan):
            if _in_ref_def(m.start()):
                continue
            for raw_arg in (m.group(1), m.group(2)):
                if "#" in raw_arg or "\\" in raw_arg:
                    continue
                k = raw_arg.strip()
                if k:
                    ref_names.add(k)
                    ref_offsets[k].add(m.start())

        # Expand reference wrapper macro calls (1-level and nested, including local .sty macros!)
        for resolved_ref, call_off in _expand_ref_macro_calls(tex_ref_scan, ref_macro_meta, skip_defs=True):
            if "#" in resolved_ref or "\\" in resolved_ref:
                continue
            for part in resolved_ref.split(","):
                k = part.strip()
                if k:
                    ref_names.add(k)
                    ref_offsets[k].add(call_off)

        missing_labels = sorted(ref_names - labels)
        pdf_p = Path(parsed.path)
        fresh_log = bool(
            tex_proj and tex_proj.log_path
            and tex_proj.log_path.stat().st_mtime >= (pdf_p.stat().st_mtime - 5.0 if pdf_p.exists() else 0.0)
        )
        fresh_clean_log = bool(fresh_log and not tex_proj.log_undef_refs)
        for key in missing_labels:
            for offset in sorted(ref_offsets[key]):
                _add(
                    findings, "AP.4", "Appendix", "WARN" if fresh_clean_log else "FAIL",
                    "Static \\ref target has no literal \\label{}."
                    + (" The log is clean, so check for macro-generated labels." if fresh_clean_log else ""),
                    search=key, source_loc=_loc_off(offset), zone=float_zone(offset),
                )
        if not fresh_log:
            for key, offsets in definitions.items():
                if len(offsets) > 1:
                    for offset in offsets:
                        _add(findings, "AP.4", "Integrity", "FAIL", "Duplicate \\label{} in LaTeX source.",
                             search=f"\\label{{{key}}}", source_loc=_loc_off(offset), zone=float_zone(offset))

        # =========================================================
        # 7. FIGURE & TABLE GUIDE DETERMINISTIC CHECKS (FG.1 - FG.9)
        # =========================================================
        def float_issue(rule, message, search, offset):
            zone = float_zone(offset)
            _add(findings, rule, "Figure/Table", "FAIL", message, search=search,
                 location="Appendix" if zone == "appendix" else "Main body",
                 source_loc=_loc_off(offset), zone=zone)

        for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|tabulary|longtable)\}", tex_nc):
            env_name = m.group(1)
            pos = m.end()
            while pos < len(tex_nc) and tex_nc[pos] in " \t\n":
                pos += 1
            # Skip optional position argument [t]/[b]/[c]/[l]/[r]
            if pos < len(tex_nc) and tex_nc[pos] == "[":
                end_br = tex_nc.find("]", pos)
                if end_br != -1:
                    pos = end_br + 1
                while pos < len(tex_nc) and tex_nc[pos] in " \t\n":
                    pos += 1
            # Skip width argument for tabular*, tabularx, tabulary
            if env_name in ("tabular*", "tabularx", "tabulary") and pos < len(tex_nc) and tex_nc[pos] == "{":
                _, pos = _extract_braced_from(tex_nc, pos)
                while pos < len(tex_nc) and tex_nc[pos] in " \t\n":
                    pos += 1
                if pos < len(tex_nc) and tex_nc[pos] == "[":
                    end_br = tex_nc.find("]", pos)
                    if end_br != -1:
                        pos = end_br + 1
                    while pos < len(tex_nc) and tex_nc[pos] in " \t\n":
                        pos += 1
            if pos < len(tex_nc) and tex_nc[pos] == "{":
                colspec, _ = _extract_braced_from(tex_nc, pos)
                if "|" in colspec:
                    float_issue("FG.1", f"Vertical line '|' in table column spec '{colspec}' (zlab Figure Guide: remove all vertical lines in tables).",
                                m.group(0), m.start())
        for m in re.finditer(r"\\multicolumn\{\d+\}\{([^}]*\|[^}]*)\}", tex_nc):
            float_issue("FG.1", f"Vertical line '|' in \\multicolumn spec '{m.group(1)}' (zlab Figure Guide: remove all vertical lines).",
                        m.group(0), m.start())

        fg2_start = max(0, doc_start_ref)
        for m in re.finditer(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]+\.(?:png|jpg|jpeg))\}", tex_spot[fg2_start:], re.I):
            abs_off = fg2_start + m.start()
            if not _in_ref_def(abs_off):
                float_issue("FG.2", f"Raster image '{m[1]}' included instead of vector PDF.", m[0], abs_off)

        fig_tab_labels = {l for l in labels if l.startswith(("fig:", "tab:", "lst:"))}
        for label in sorted(fig_tab_labels - ref_names):
            float_issue("FG.3", f"Unreferenced figure/table label '{label}'.",
                        f"\\label{{{label}}}", label_offsets[label])

    # PDF-level fallback check for rendered unresolved "Section ??" / "Eq. (??)" / "in ??" (e.g. broken \autoref, even without .log!)
    for p in blocks:
        for qm in re.finditer(r"(?<!\?)\?\?(?!\?)", p.text):
            context = p.text[max(0, qm.start()-35):qm.end()+15]
            definite = bool(re.search(
                r"\b(?:Section|Sec\.|Figure|Fig\.|Table|Tab\.|Appendix|App\.|Equation|Eq\.|Eqs\.|Algorithm|Alg\.|Theorem|Lemma|Proposition|Corollary|in|of|by|from|see|on|to|at)\s+\(?$",
                p.text[:qm.start()], re.I))
            _add(findings, "AP.4", "Integrity", "FAIL" if definite else "WARN",
                 "Rendered PDF contains a possible unresolved reference.", confirmed=definite,
                 search=context, location=f"{prefix(p)}p.{p.page_start} ({p.section}) char {qm.start()+1}")
    for t in parsed.tables:
        if t.zone in ("main_core", "appendix"):
            for qm in re.finditer(r"(?<!\?)\?\?(?!\?)", t.cell_text):
                _add(findings, "AP.4", "Integrity", "WARN", "Possible unresolved table reference.",
                     search="??", location=f"{prefix(t)}Table {t.caption_num} p.{t.page} char {qm.start()+1}")

    mentions = {z: first_mentions(p for p in parsed.paragraphs if p.zone == z and spot_prose(p))
                for z in ("main_core", "appendix")}
    for cap in parsed.captions:
        if cap.zone not in ("main_core", "appendix"):
            continue
        pat_word = r"(?:Figure|Fig\.)" if cap.kind == "figure" else (r"(?:Table|Tab\.)" if cap.kind == "table" else r"Listing")
        ref_re = re.compile(rf"\b{pat_word}\s*{re.escape(cap.num)}\b", re.I)
        first_ref_page, _ = mentions[cap.zone].get((cap.kind, cap.num), (None, ""))
        if first_ref_page is None:
            first_ref_page = next((p.page_start for p in parsed.paragraphs
                                   if p.zone == cap.zone and spot_prose(p) and ref_re.search(p.text)), None)
        if first_ref_page is not None and abs(cap.page - first_ref_page) >= 2:
            _add(
                findings, "FG.4", "Layout", "WARN",
                f"{cap.kind.title()} {cap.num} sits on p.{cap.page} but is first referenced on p.{first_ref_page} ({abs(cap.page-first_ref_page)} pages apart; zlab Figure Guide targets <=0.5-1 page).",
                search=f"{cap.kind.title()} {cap.num}", zone=cap.zone, location=f"p.{cap.page} vs p.{first_ref_page}",
            )

    for t in parsed.tables:
        if t.zone not in ("main_core", "appendix"):
            continue
        if 0 < t.min_font_size < 6.5:
            _add(
                findings, "FG.6", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) has tiny printed text (min={t.min_font_size:.1f}pt, median={t.med_font_size:.1f}pt across {t.n_cols} cols / {t.n_cells} cells).",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )
        elif t.med_font_size > 0 and t.med_font_size / max(1.0, parsed.body_size) < 0.68:
            _add(
                findings, "FG.6", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) median font is {t.med_font_size:.1f}pt ({t.med_font_size/parsed.body_size:.2f}x body < 0.68x).",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )
        h_dots = sorted({tok for c in t.header_cells for tok in find_truncated_dot_abbrs(c)})
        if len(h_dots) >= 2:
            _add(
                findings, "FG.8", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) uses truncated dot-abbreviations in column headers ({', '.join(h_dots)}); use clean full words or standard symbols.",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )
        if t.n_fill_colors or t.accent_count >= 3:
            _add(
                findings, "FG.8", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) uses {t.n_fill_colors} heavy fills and {t.accent_count} pale accents. Prefer subtle row shading with at most two accents.",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )
        if 0 < t.row_spacing_ratio < 0.98:
            _add(
                findings, "FG.8", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) has cramped vertical row spacing ({t.row_spacing_ratio:.2f}x font < 0.99x).",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )
        if 0 < t.col_gap_p25_ratio < 1.15:
            _add(
                findings, "FG.8", "Figure/Table", "WARN",
                f"Table {t.caption_num} (p.{t.page}) has cramped column gaps ({t.col_gap_p25_ratio:.2f}x font < 1.15x).",
                search=f"Table {t.caption_num}", zone=t.zone, location=f"p.{t.page}",
            )

    for mf in parsed.mid_page_floats:
        _add(
            findings, "FG.7", "Layout", "WARN",
            f"{mf['quote']} sits mid-page splitting body prose on p.{mf['page']} (prefer top-of-page [t] placement).",
            search=mf["quote"], zone=mf.get("zone"), location=f"p.{mf['page']}",
        )
    fig1_caps = [c for c in parsed.captions if c.zone == "main_core" and c.kind == "figure" and c.num == "1"]
    if fig1_caps and fig1_caps[0].page > 2:
        _add(
            findings, "FG.9", "Layout", "INFO",
            f"Figure 1 first appears on p.{fig1_caps[0].page} (top venues typically place the overview/teaser figure on p.1-2).",
            search="Figure 1", location=f"p.{fig1_caps[0].page}",
        )

    no_vis_run = []
    for pg in range(1, prose_end_page(parsed) + 1):
        has_vis = (parsed.page_figure_counts.get(pg, 0) + parsed.page_table_counts.get(pg, 0)) > 0
        if not has_vis:
            no_vis_run.append(pg)
        else:
            if len(no_vis_run) >= 2:
                _add(findings, "FG.5", "Figure/Table", "WARN", f"Consecutive main-body pages {no_vis_run} have no figure or table (zlab Figure Guide: avoid 2+ text-only pages in a row).", search=f"pages {no_vis_run[0]}-{no_vis_run[-1]}", location=f"p.{no_vis_run[0]}-{no_vis_run[-1]}")
            no_vis_run = []
    if len(no_vis_run) >= 2:
        _add(findings, "FG.5", "Figure/Table", "WARN", f"Consecutive main-body pages {no_vis_run} have no figure or table (zlab Figure Guide).", search=f"pages {no_vis_run[0]}-{no_vis_run[-1]}", location=f"p.{no_vis_run[0]}-{no_vis_run[-1]}")

    # =========================================================
    # 8. PROJECT & SUBMISSION HYGIENE (P.4, SUB.3)
    # =========================================================
    if tex_raw:
        todo_matches = list(re.finditer(r"(?<![A-Za-z0-9_])(?:TODO|FIXME|XXX)\b|\\comment\b|\\note\{|\\textcolor\{red\}|\\color\{red\}", tex_raw))
        for m in todo_matches:
            idx = tex_raw.count("\n", 0, m.start())
            rel, line, _ = tex_proj.line_meta[min(idx, len(tex_proj.line_meta)-1)]
            _add(findings, "SUB.3", "Submission", "WARN", f"Found {len(todo_matches)} TODO/FIXME/red-text markers in LaTeX source ({m.group(0)}).", search=m.group(0), source_loc=f"{rel}:{line}")
        if tex_proj:
            included = set(re.findall(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]+)\}", tex_nc))
            inc_names = {Path(x.strip()).name for x in included}
            inc_stems = {Path(x.strip()).stem for x in included}
            unused = []
            for gp in tex_proj.graphics_paths:
                if gp == tex_proj.root_dir:
                    continue
                for fp in sorted(gp.glob("*.pdf")):
                    if fp.name not in inc_names and fp.stem not in inc_stems:
                        unused.append(fp.name)
            if unused:
                _add(findings, "P.4", "Project", "INFO", f"{len(unused)} unused figure PDF(s) in graphics folder(s): {', '.join(unused[:6])}.", search=unused[0], location="figures/")

    counts = collections.Counter(f["severity"] for f in findings)
    return {
        "status": "OK" if tex_proj else "PDF_ONLY_PARTIAL",
        "tex_files_checked": len(tex_proj.source_files) if tex_proj else 0,
        "bib_files_checked": len(bib_paths),
        "summary": {"FAIL": counts["FAIL"], "WARN": counts["WARN"], "INFO": counts["INFO"], "total": len(findings)},
        "findings": findings,
    }
