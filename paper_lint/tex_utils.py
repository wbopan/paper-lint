"""Multi-file LaTeX project loader, source-map locator, and TeX<->PDF integrity checker.

Resolves recursive \\input / \\include / \\subfile dependencies, parses \\graphicspath
and \\bibliography / \\addbibresource declarations, maps any character offset or PDF
snippet back to exact `file.tex:line` locations, and verifies that the compiled PDF
matches the LaTeX source tree (preventing stale-PDF or split-subfile bypasses).
"""
from __future__ import annotations

import bisect
import dataclasses
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


_INPUT_CMD_RE = re.compile(
    r"\\(input|include|subfile)(?![A-Za-z@])(?:\s*\{([^}]+)\}|[ \t]+([^\s%\\{}]+))"
    r"|\\(import|subimport)(?![A-Za-z@])\s*\{([^}]+)\}\s*\{([^}]+)\}"
    r"|\\(usepackage)(?![A-Za-z@])(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}"
)

# Explicit allowlist of LaTeX / natbib / biblatex commands whose braced arg holds citation keys
# (never matches \citestyle{authoryear}, \citeform, \citepunct, \defcitealias, etc.)
REAL_CITE_CMD_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar|citenum|citen|citeonline|"
    r"citefullauthor|citetalias|citepalias|parencite|textcite|footcite|autocite|supercite|smartcite|"
    r"fullcite|Cite|Citep|Citet|Citealp|Citealt|Citeauthor|Citeyear|Parencite|Textcite|Autocite)"
    r"\*?(?:\[[^\]]*\])*\s*\{([^}]+)\}"
)

_SYSTEM_TEX_INPUTS = {
    "glyphtounicode", "glyphtounicode.tex",
    "pdfgentounicode", "pdfgentounicode.tex",
    "t1enc.def", "utf8enc.dfu", "ix-utf8enc.dfu",
}


def parse_xparse_argspec(spec: str) -> tuple[int, bool, str]:
    """Parse LaTeX3 xparse argspec (e.g. 'm', 'mm', 'O{3in} m', 'o m') -> (n_args, has_opt1, opt1_default)."""
    n_args = 0
    has_opt1 = False
    opt1_default = ""
    i = 0
    n = len(spec)
    while i < n:
        ch = spec[i]
        if ch in " \t\n\r+!":
            i += 1
            continue
        if ch == ">":
            # Argument processor >{...}
            i += 1
            if i < n and spec[i] == "{":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    if spec[i] == "{":
                        depth += 1
                    elif spec[i] == "}":
                        depth -= 1
                    i += 1
            continue
        if ch in ("m", "v"):
            n_args += 1
            i += 1
        elif ch == "o":
            n_args += 1
            if n_args == 1:
                has_opt1 = True
                opt1_default = ""
            i += 1
        elif ch == "O":
            n_args += 1
            i += 1
            while i < n and spec[i] in " \t\n":
                i += 1
            dval = ""
            if i < n and spec[i] == "{":
                depth = 1
                i += 1
                start = i
                while i < n and depth > 0:
                    if spec[i] == "{":
                        depth += 1
                    elif spec[i] == "}":
                        depth -= 1
                    i += 1
                dval = spec[start : i - 1]
            if n_args == 1:
                has_opt1 = True
                opt1_default = dval
        else:
            i += 1
    return n_args, has_opt1, opt1_default


def _mask_conditional_block(tex: str, if_cmd: str, is_true: bool) -> str:
    """Mask inactive branch of \\<if_cmd> ... (\\else | \\fi) while preserving exact line count (never matching \\newif\\if...)."""
    start_pat = re.compile(r"\\" + re.escape(if_cmd) + r"(?![A-Za-z@])")
    fi_pat = re.compile(r"\\fi(?![A-Za-z@])")
    out = []
    pos = 0
    search_from = 0
    head_len = len(if_cmd) + 1
    while True:
        m_s = start_pat.search(tex, search_from)
        if not m_s:
            break
        # Never treat `\newif\ifcamera` declaration as an opening `\ifcamera ... \fi` block!
        if tex[:m_s.start()].rstrip().endswith(r"\newif"):
            search_from = m_s.end()
            continue
        m_f = fi_pat.search(tex, m_s.end())
        if not m_f:
            break
        out.append(tex[pos:m_s.start()])
        body = tex[m_s.end():m_f.start()]
        full_block = tex[m_s.start():m_f.end()]
        m_else = re.search(r"\\else(?![A-Za-z@])", body)
        if is_true:
            if m_else:
                alive = body[:m_else.start()]
                dead = full_block[head_len + m_else.start():]
                out.append(" " * head_len)
                out.append(alive)
                out.append("".join("\n" if ch == "\n" else " " for ch in dead))
            else:
                out.append(" " * head_len)
                out.append(body)
                out.append("   ")
        else:
            if m_else:
                dead = full_block[: head_len + m_else.end()]
                alive = body[m_else.end():]
                out.append("".join("\n" if ch == "\n" else " " for ch in dead))
                out.append(alive)
                out.append("   ")
            else:
                out.append("".join("\n" if ch == "\n" else " " for ch in full_block))
        pos = m_f.end()
        search_from = pos
    out.append(tex[pos:])
    return "".join(out)


def _mask_iffalse_preserve_lines(tex: str, if_flags: dict[str, bool] | None = None) -> str:
    """Mask \\begin{comment}...\\end{comment} blocks AND inactive \\iffalse / custom \\newif branches (preserving lines)."""
    # 1. Mask \begin{comment}...\end{comment} (from comment / verbatim package) preserving exact line numbers
    tex = re.sub(
        r"\\begin\s*\{comment\}.*?\\end\s*\{comment\}",
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        tex,
        flags=re.S,
    )
    # 2. Mask inactive \iffalse / \iftrue branches
    tex = _mask_conditional_block(tex, "iffalse", is_true=False)
    tex = _mask_conditional_block(tex, "iftrue", is_true=True)
    # 3. Mask inactive custom \newif\if<name> branches (e.g. \camerafalse -> \ifcamera...\fi masked!)
    if if_flags:
        for flag_name, flag_val in if_flags.items():
            tex = _mask_conditional_block(tex, f"if{flag_name}", is_true=flag_val)
    return tex
_GRAPHICSPATH_RE = re.compile(r"\\graphicspath\s*\{(.*?)\}\s*(?:\n|$)", re.S)
_BIB_CMD_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*(?:\[[^\]]*\])?\{([^}]+)\}")


def strip_tex_comments_preserve_lines(raw: str) -> str:
    """Strip unescaped % comments while preserving exact line count (for 1:1 line mapping)."""
    out_lines = []
    for line in raw.splitlines(keepends=True):
        # Find first unescaped %
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        nl = "\n" if line.endswith("\n") else ""
        kept = line[:cut].rstrip("\r\n") + nl
        out_lines.append(kept)
    return "".join(out_lines)


def _resolve_tex_include(base_dir: Path, root_dir: Path, target: str) -> Path | None:
    t = target.strip().strip('"').strip("'")
    if not t:
        return None
    cands = []
    for d in (base_dir, root_dir):
        p = d / t
        cands.append(p)
        if not p.suffix:
            cands.append(p.with_suffix(".tex"))
    for c in cands:
        if c.is_file():
            return c.resolve()
    return None


def _norm_for_match(s: str) -> str:
    """Normalize LaTeX or PDF text into plain lowercase alphanumeric words for fuzzy locator matching."""
    t = re.sub(r"\\(?:cite[pt]?|ref|eqref|autoref|cref|Cref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", s)
    t = re.sub(r"\\(?:textbf|textit|emph|texttt|textsc|mathrm|text)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", t)
    t = t.replace("~", " ").replace("``", '"').replace("''", '"').replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^a-zA-Z0-9]+", " ", t).lower()
    return re.sub(r"\s+", " ", t).strip()


@dataclasses.dataclass
class TexProject:
    root_tex: Path
    root_dir: Path
    expanded_raw: str          # comment-stripped expanded source across all included .tex files
    expanded_raw_with_comments: str
    expanded_main: str
    expanded_appendix: str
    appendix_offset: int
    source_files: list[Path]
    unresolved_inputs: list[dict[str, Any]]
    cycles: list[str]
    line_offsets: list[int]
    line_meta: list[tuple[str, int, str]]  # (rel_file, line_no, raw_line)
    norm_lines: list[tuple[str, int, str]] # (rel_file, line_no, normalized_text)
    graphics_paths: list[Path]
    bib_paths: list[Path]
    log_path: Path | None = None
    log_overfulls: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    log_undef_refs: list[str] = dataclasses.field(default_factory=list)
    log_undef_cites: list[str] = dataclasses.field(default_factory=list)
    log_mult_labels: list[str] = dataclasses.field(default_factory=list)
    aux_path: Path | None = None
    aux_citation_groups: int = 0
    aux_cited_keys: list[str] = dataclasses.field(default_factory=list)
    natbib_num_style: str = ""
    tex_main_cite_groups: int = 0
    tex_main_cite_inst: int = 0
    tex_main_cite_events: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    app_section_titles: list[str] = dataclasses.field(default_factory=list)
    local_sty_defs: str = ""
    str_macros: dict[str, str] = dataclasses.field(default_factory=dict)

    def locate_offset(self, char_offset: int) -> str:
        """Map a character offset in `expanded_raw` to `rel_file.tex:line_no`."""
        if not self.line_offsets:
            return self.root_tex.name
        idx = bisect.bisect_right(self.line_offsets, max(0, char_offset)) - 1
        idx = max(0, min(idx, len(self.line_meta) - 1))
        rel, lno, _ = self.line_meta[idx]
        return f"{rel}:{lno}"

    def locate_quote(self, pdf_quote: str, min_words: int = 4) -> tuple[str, float]:
        """Locate a PDF sentence/phrase snippet in the expanded LaTeX source tree.

        Returns `(rel_file:line_no, confidence)` or `("", 0.0)` if no reliable unique match exists.
        """
        q_norm = _norm_for_match(pdf_quote)
        q_words = [w for w in q_norm.split() if len(w) >= 2]
        if len(q_words) < min_words:
            # Try exact short tail match for 1-2 word widow quotes
            short = re.sub(r"[^a-zA-Z0-9]+", " ", pdf_quote).strip().lower()
            if len(short) >= 5:
                hits = [f"{rf}:{ln}" for rf, ln, nt in self.norm_lines if short in nt]
                if len(hits) == 1:
                    return hits[0], 0.85
            return "", 0.0

        # Build sliding 3-line windows over norm_lines (sentences often span 2-3 source lines)
        probe_prefix = " ".join(q_words[:min(8, len(q_words))])
        probe_head = " ".join(q_words[:min(3, len(q_words))])
        probe_set = set(q_words[:18])
        best_score = 0.0
        second_score = 0.0
        best_loc = ""

        def _exact_start_line(idx0: int, rf0: str) -> str:
            for k in (idx0, idx0 + 1, idx0 + 2):
                if k < n and self.norm_lines[k][0] == rf0 and probe_head in self.norm_lines[k][2]:
                    return f"{rf0}:{self.norm_lines[k][1]}"
            # Fall back to the line in the 3-line window with highest word overlap
            best_k, best_ov = idx0, -1
            for k in (idx0, idx0 + 1, idx0 + 2):
                if k < n and self.norm_lines[k][0] == rf0:
                    ov = len(probe_set & set(self.norm_lines[k][2].split()))
                    if ov > best_ov:
                        best_ov, best_k = ov, k
            return f"{rf0}:{self.norm_lines[best_k][1]}"

        n = len(self.norm_lines)
        for i in range(n):
            rf, lno, nt = self.norm_lines[i]
            if not nt:
                continue
            win = nt
            if i + 1 < n and self.norm_lines[i + 1][0] == rf:
                win += " " + self.norm_lines[i + 1][2]
            if i + 2 < n and self.norm_lines[i + 2][0] == rf:
                win += " " + self.norm_lines[i + 2][2]
            if probe_prefix in win:
                return _exact_start_line(i, rf), 0.98
            wset = set(win.split())
            inter = len(probe_set & wset)
            if inter >= max(3, int(len(probe_set) * 0.55)):
                sc = inter / max(1, len(probe_set))
                if sc > best_score:
                    second_score = best_score
                    best_score = sc
                    best_loc = _exact_start_line(i, rf)
                elif sc > second_score:
                    second_score = sc

        if best_score >= 0.65 and (best_score - second_score >= 0.08 or best_score >= 0.85):
            return best_loc, round(best_score, 2)
        return "", 0.0


def _parse_latex_log(log_path: Path) -> tuple[list[dict[str, Any]], list[str], list[str], list[str], set[str]]:
    """Extract compiler-verified Overfull \\hbox, undefined refs/cites, multiply-defined labels, and loaded TeX Live system files."""
    overfulls: list[dict[str, Any]] = []
    undef_refs: list[str] = []
    undef_cites: list[str] = []
    mult_labels: list[str] = []
    loaded_sys_files: set[str] = set()
    if not log_path or not log_path.exists():
        return overfulls, undef_refs, undef_cites, mult_labels, loaded_sys_files
    raw = log_path.read_text(encoding="utf-8", errors="ignore")
    # TeX wraps log lines at 79 columns! Collapse line-wrapped warnings before extracting undefined refs/cites.
    raw_unwrapped = re.sub(r"\n(?=[a-z0-9`'\-_/])", "", raw)
    raw_sp = re.sub(r"\s+", " ", raw)
    for m in re.finditer(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\) in paragraph at lines (\d+)--(\d+)", raw_unwrapped):
        pts = float(m.group(1))
        if pts >= 4.0:
            overfulls.append({"over_pt": round(pts, 1), "line_start": int(m.group(2)), "line_end": int(m.group(3))})
    for src_log in (raw, raw_unwrapped, raw_sp):
        for m in re.finditer(r"LaTeX Warning: Reference `([^']+)' on page \d+ undefined", src_log):
            undef_refs.append(m.group(1).strip())
        for m in re.finditer(r"(?:LaTeX|Package natbib|Package biblatex) Warning: Citation `([^']+)' on page \d+ undefined", src_log):
            undef_cites.append(m.group(1).strip())
        for m in re.finditer(r"LaTeX Warning: Label `([^']+)' multiply defined", src_log):
            mult_labels.append(m.group(1).strip())
    if not undef_refs and re.search(r"There were undefined references\.", raw_sp):
        undef_refs.append("<see main.log: There were undefined references>")
    if not undef_cites and re.search(r"There were undefined citations\.", raw_sp):
        undef_cites.append("<see main.log: There were undefined citations>")
    if not mult_labels and re.search(r"There were multiply-defined labels\.", raw_sp):
        mult_labels.append("<see main.log: There were multiply-defined labels>")
    # Record TeX Live system files confirmed loaded by pdflatex (e.g. (/usr/share/texlive/.../glyphtounicode.tex))
    for sm in re.finditer(r"\((/(?:usr|opt|Library/TeX|var/lib/texmf)[^)\s]+)\)", raw_unwrapped):
        p_sys = Path(sm.group(1))
        loaded_sys_files.add(p_sys.name)
        loaded_sys_files.add(p_sys.stem)
    return overfulls, sorted(set(undef_refs)), sorted(set(undef_cites)), sorted(set(mult_labels)), loaded_sys_files


def _parse_aux_citations(aux_path: Path | None) -> tuple[int, list[str]]:
    """Parse real (non-wildcard) \\citation{...} entries from a LaTeX .aux file, following \\@input{child.aux}."""
    if not aux_path or not aux_path.is_file():
        return 0, []
    groups = 0
    keys: list[str] = []
    seen: set[str] = set()
    visited: set[Path] = set()

    def _walk_aux(p: Path) -> None:
        nonlocal groups
        rp = p.resolve()
        if rp in visited or not rp.is_file():
            return
        visited.add(rp)
        raw = rp.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"\\citation\{([^}]+)\}", raw):
            parts = [k.strip() for k in m.group(1).split(",") if k.strip() and k.strip() != "*"]
            if parts:
                groups += 1
                for k in parts:
                    if k not in seen:
                        seen.add(k)
                        keys.append(k)
        for im in re.finditer(r"\\@input\{([^}]+)\}", raw):
            sub_name = im.group(1).strip()
            for base_d in (rp.parent, aux_path.resolve().parent):
                cand = base_d / sub_name
                if cand.is_file():
                    _walk_aux(cand)
                    break

    _walk_aux(aux_path)
    return groups, keys


def _is_system_tex_file(target: str, loaded_sys_files: set[str]) -> bool:
    """Return True if an unresolved \\input target is a TeX Live system support file (e.g. glyphtounicode)."""
    t = target.strip().strip('"').strip("'")
    if not t:
        return False
    if t in _SYSTEM_TEX_INPUTS or Path(t).name in _SYSTEM_TEX_INPUTS:
        return True
    if t in loaded_sys_files or Path(t).name in loaded_sys_files or Path(t).stem in loaded_sys_files:
        return True
    # Only probe kpsewhich for bare system filenames without path separators
    if "/" not in t and not t.startswith(".") and shutil.which("kpsewhich"):
        cand_name = t if Path(t).suffix else f"{t}.tex"
        try:
            r = subprocess.run(["kpsewhich", cand_name], capture_output=True, text=True, timeout=2)
            out = (r.stdout or "").strip()
            if r.returncode == 0 and out and ("texmf" in out or "/texlive/" in out or "/Library/TeX/" in out):
                return True
        except Exception:
            pass
    return False


def load_tex_project(root_tex: Path, explicit_bib: Path | None = None, pdf_path: Path | None = None) -> TexProject:
    """Recursively expand a LaTeX project with full file:line source mapping."""
    root_tex = root_tex.resolve()
    root_dir = root_tex.parent
    source_files: list[Path] = []
    unresolved_inputs: list[dict[str, Any]] = []
    cycles: list[str] = []
    chunks_nc: list[str] = []
    chunks_raw: list[str] = []
    line_offsets: list[int] = []
    line_meta: list[tuple[str, int, str]] = []
    norm_lines: list[tuple[str, int, str]] = []
    cur_offset = 0
    seen_begin_doc = False
    reached_end_doc = False
    str_macros: dict[str, str] = {}
    if_flags: dict[str, bool] = {}
    input_macros: dict[str, tuple[str, str]] = {}  # cmd -> (kind, path_tpl)
    extra_gpaths: list[Path] = []
    local_sty_chunks: list[str] = []
    visited_stys: set[Path] = set()

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(root_dir))
        except ValueError:
            return p.name

    def _extract_braced_local(s: str, b_idx: int) -> tuple[str, int]:
        if b_idx < 0 or b_idx >= len(s) or s[b_idx] != "{":
            return "", b_idx
        depth = 0
        out_c = []
        for j in range(b_idx + 1, len(s)):
            ch = s[j]
            if ch == "{":
                depth += 1
                out_c.append(ch)
            elif ch == "}":
                if depth == 0:
                    return "".join(out_c), j + 1
                depth -= 1
                out_c.append(ch)
            else:
                out_c.append(ch)
        return "".join(out_c), len(s)

    def _collect_if_flags(src: str) -> None:
        # Track \newif\if<name> (default False per TeX) and \<name>true / \<name>false updates
        for m in re.finditer(r"\\newif\s*\\if([A-Za-z@]+)", src):
            if_flags.setdefault(m.group(1), False)
        if if_flags:
            flag_re = re.compile(r"\\(" + "|".join(re.escape(k) for k in if_flags.keys()) + r")(true|false)(?![A-Za-z@])")
            for m in flag_re.finditer(src):
                if_flags[m.group(1)] = (m.group(2) == "true")

    def _collect_str_macros(src: str) -> None:
        for mm in re.finditer(
            r"\\(?:re|provide)?newcommand\*?\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))\s*\{([^{}\n\\]{1,120})\}",
            src,
        ):
            str_macros[mm.group(1) or mm.group(2)] = mm.group(3).strip()
        for dm in re.finditer(r"\\def\s*\\([A-Za-z@]+)\s*\{([^{}\n\\]{1,120})\}", src):
            str_macros[dm.group(1)] = dm.group(2).strip()
        # Harvest 1-arg wrapper macros around \input/\include/\subfile (e.g. \newcommand{\loadsec}[1]{\input{sections/#1}})
        for nm in re.finditer(
            r"\\(?:re|provide)?newcommand\*?\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))\s*\[1\]\s*\{",
            src,
        ):
            cname = nm.group(1) or nm.group(2)
            body, _ = _extract_braced_local(src, nm.end() - 1)
            m_im = re.search(r"\\(input|include|subfile)(?![A-Za-z@])\s*\{([^}]+)\}", body)
            if m_im:
                input_macros[cname] = (m_im.group(1), m_im.group(2).strip())
        for xm in re.finditer(
            r"\\(?:New|Renew|Provide|Declare)DocumentCommand\s*(?:\{\\([A-Za-z@]+)\}|\\([A-Za-z@]+))\s*\{([^{}]*)\}\s*\{",
            src,
        ):
            cname = xm.group(1) or xm.group(2)
            n_a, _, _ = parse_xparse_argspec(xm.group(3))
            body, _ = _extract_braced_local(src, xm.end() - 1)
            if n_a == 1:
                m_im = re.search(r"\\(input|include|subfile)(?![A-Za-z@])\s*\{([^}]+)\}", body)
                if m_im:
                    input_macros[cname] = (m_im.group(1), m_im.group(2).strip())
            elif n_a == 0 and "\\" not in body and "\n" not in body and 0 < len(body) <= 120:
                str_macros[cname] = body.strip()

    def _expand_path_macros(p_str: str) -> str:
        if "\\" not in p_str or not str_macros:
            return p_str
        return re.sub(
            r"\\([A-Za-z@]+)(?:\{\})?",
            lambda m: str_macros.get(m.group(1), m.group(0)),
            p_str,
        )

    def _visit(path: Path, stack: set[Path], is_root: bool = False, is_subfile: bool = False, is_sty: bool = False) -> None:
        nonlocal cur_offset, seen_begin_doc, reached_end_doc
        if reached_end_doc:
            return
        if path in stack:
            cycles.append(_rel(path))
            return
        stack.add(path)
        if path not in source_files:
            source_files.append(path)
        raw = path.read_text(encoding="utf-8", errors="ignore")
        nc_comments = strip_tex_comments_preserve_lines(raw)
        _collect_if_flags(nc_comments)
        nc = _mask_iffalse_preserve_lines(nc_comments, if_flags=if_flags)
        raw_lines_all = raw.splitlines(keepends=True)
        rel_name = _rel(path)

        # Standalone \subfile{child} files have their own \documentclass + \begin{document}...\end{document}:
        # strip their local wrapper WITHOUT setting global reached_end_doc (preserving parent main.tex expansion!).
        is_child_subdoc = (not is_root) and (not is_sty) and (is_subfile or (r"\documentclass" in nc and r"\begin{document}" in nc))
        local_end_doc = False
        if is_sty:
            m_ei = re.search(r"\\endinput(?![A-Za-z@])", nc)
            if m_ei:
                nc = nc[:m_ei.start()]
                raw_lines_all = raw_lines_all[: nc.count("\n") + 1]
        elif is_child_subdoc:
            b_sub = nc.find(r"\begin{document}")
            if b_sub != -1:
                prefix_end = b_sub + len(r"\begin{document}")
                # Replace subfile preamble with exact newline count so rel_file:line stays 1:1!
                nc = ("\n" * nc[:prefix_end].count("\n")) + nc[prefix_end:]
            e_sub = nc.find(r"\end{document}")
            if e_sub != -1:
                nc = nc[:e_sub]
                max_ln = nc.count("\n") + 1
                raw_lines_all = raw_lines_all[:max_ln]
        else:
            # Truncate cleanly at active \end{document} (ignore trailing drafts/notes after \end{document})
            b_idx = nc.find(r"\begin{document}") if not seen_begin_doc else 0
            if seen_begin_doc or b_idx != -1:
                e_idx = nc.find(r"\end{document}", max(0, b_idx))
                if e_idx != -1:
                    cut_nc = e_idx + len(r"\end{document}")
                    nc = nc[:cut_nc]
                    max_ln = nc.count("\n") + 1
                    raw_lines_all = raw_lines_all[:max_ln]
                    local_end_doc = True

        _collect_str_macros(nc)

        # Resolve all \input / \include / \subfile / \import / local \usepackage across active document
        def _emit_chunk(seg_nc: str, start_line: int) -> None:
            nonlocal cur_offset, seen_begin_doc
            if not is_sty and r"\begin{document}" in seg_nc:
                seen_begin_doc = True
            s_nc_lines = seg_nc.splitlines(keepends=True)
            for k_i, l_nc in enumerate(s_nc_lines):
                lno = start_line + k_i
                l_raw = raw_lines_all[lno - 1] if 0 <= lno - 1 < len(raw_lines_all) else l_nc
                line_offsets.append(cur_offset)
                line_meta.append((rel_name, lno, l_nc))
                norm_lines.append((rel_name, lno, _norm_for_match(l_nc)))
                chunks_nc.append(l_nc)
                chunks_raw.append(l_raw)
                cur_offset += len(l_nc)

        pos = 0
        # Build combined pattern including any harvested 1-arg input wrapper macros (e.g. \loadsec{results})
        if input_macros:
            wrap_re = re.compile(
                r"\\(" + "|".join(re.escape(c) for c in sorted(input_macros.keys(), key=len, reverse=True)) + r")(?![A-Za-z@])\s*\{([^}]+)\}"
            )
            events: list[tuple[int, int, str, Any]] = []
            for m_in in _INPUT_CMD_RE.finditer(nc):
                events.append((m_in.start(), m_in.end(), "std", m_in))
            for m_wr in wrap_re.finditer(nc):
                events.append((m_wr.start(), m_wr.end(), "wrap", m_wr))
            events.sort(key=lambda x: x[0])
        else:
            events = [(m_in.start(), m_in.end(), "std", m_in) for m_in in _INPUT_CMD_RE.finditer(nc)]

        for ev_s, ev_e, ev_kind, m_ev in events:
            if reached_end_doc or ev_s < pos:
                continue
            line_start = nc.rfind("\n", 0, ev_s) + 1
            line_prefix = nc[line_start:ev_s].lstrip()
            if line_prefix.startswith((r"\newcommand", r"\renewcommand", r"\providecommand", r"\def", r"\NewDocumentCommand", r"\RenewDocumentCommand", r"\ProvideDocumentCommand", r"\DeclareDocumentCommand")):
                continue

            if ev_kind == "wrap":
                w_cmd, w_arg = m_ev.group(1), m_ev.group(2).strip()
                if "#" in w_arg:
                    continue
                ikind, itpl = input_macros[w_cmd]
                target_arg = _expand_path_macros(itpl.replace("#1", w_arg))
                if ev_s > pos:
                    _emit_chunk(nc[pos:ev_s], nc[:pos].count("\n") + 1)
                resolved = _resolve_tex_include(path.parent, root_dir, target_arg)
                if resolved:
                    if resolved.parent.is_dir() and resolved.parent not in extra_gpaths:
                        extra_gpaths.append(resolved.parent)
                    _visit(resolved, stack, is_root=False, is_subfile=(ikind == "subfile"))
                else:
                    if "\\" not in target_arg:
                        unresolved_inputs.append({"target": target_arg, "from": rel_name, "line": nc[:ev_s].count("\n") + 1})
                pos = ev_e
                continue

            m_in = m_ev
            if m_in.group(7) == "usepackage":
                # Keep original \usepackage line intact AND harvest macro definitions from local .sty files
                # into local_sty_defs (separate from expanded_raw so venue styles like acl.sty never pollute zlab checks!).
                pkg_list = [p.strip() for p in m_in.group(8).split(",") if p.strip()]
                for pkg in pkg_list:
                    if "\\" in pkg or "#" in pkg:
                        continue
                    for d_cand in (path.parent, root_dir):
                        sp = d_cand / (pkg if pkg.endswith(".sty") else f"{pkg}.sty")
                        if sp.is_file() and sp.resolve() not in visited_stys:
                            sp_res = sp.resolve()
                            visited_stys.add(sp_res)
                            sty_raw = sp_res.read_text(encoding="utf-8", errors="ignore")
                            sty_nc0 = strip_tex_comments_preserve_lines(sty_raw)
                            _collect_if_flags(sty_nc0)
                            sty_nc = _mask_iffalse_preserve_lines(sty_nc0, if_flags=if_flags)
                            m_ei = re.search(r"\\endinput(?![A-Za-z@])", sty_nc)
                            if m_ei:
                                sty_nc = sty_nc[:m_ei.start()]
                            _collect_str_macros(sty_nc)
                            local_sty_chunks.append(sty_nc)
                            break
                continue

            if m_in.group(4) in ("import", "subimport"):
                imp_dir = _expand_path_macros(m_in.group(5).strip())
                imp_file = _expand_path_macros(m_in.group(6).strip())
                if "#" in imp_dir or "#" in imp_file:
                    continue
                if m_in.start() > pos:
                    _emit_chunk(nc[pos:m_in.start()], nc[:pos].count("\n") + 1)
                base_d = (path.parent / imp_dir) if m_in.group(4) == "subimport" else (root_dir / imp_dir)
                resolved = _resolve_tex_include(base_d, root_dir, imp_file)
                if resolved:
                    if resolved.parent.is_dir() and resolved.parent not in extra_gpaths:
                        extra_gpaths.append(resolved.parent)
                    _visit(resolved, stack, is_root=False, is_subfile=False)
                else:
                    if "\\" not in imp_dir and "\\" not in imp_file:
                        unresolved_inputs.append({"target": f"{imp_dir}{imp_file}", "from": rel_name, "line": nc[:m_in.start()].count("\n") + 1})
                pos = m_in.end()
                continue

            # Standard \input / \include / \subfile (with simple path-macro expansion like \figdir/plot!)
            target_arg = _expand_path_macros((m_in.group(2) or m_in.group(3) or "").strip())
            if "#" in target_arg:
                continue
            if m_in.start() > pos:
                _emit_chunk(nc[pos:m_in.start()], nc[:pos].count("\n") + 1)
            resolved = _resolve_tex_include(path.parent, root_dir, target_arg)
            if resolved:
                if resolved.parent.is_dir() and resolved.parent not in extra_gpaths:
                    extra_gpaths.append(resolved.parent)
                _visit(resolved, stack, is_root=False, is_subfile=(m_in.group(1) == "subfile"))
            else:
                if "\\" not in target_arg:
                    unresolved_inputs.append({"target": target_arg, "from": rel_name, "line": nc[:m_in.start()].count("\n") + 1})
            pos = m_in.end()
        if not reached_end_doc and pos < len(nc):
            _emit_chunk(nc[pos:], nc[:pos].count("\n") + 1)
        if local_end_doc:
            reached_end_doc = True

        stack.remove(path)

    _visit(root_tex, set(), is_root=True, is_subfile=False)
    expanded_raw = "".join(chunks_nc)
    expanded_raw_with_comments = "".join(chunks_raw)
    # Locate \appendix OR \begin{appendices} ONLY inside document body (never inside preamble or \begin{comment}!)
    doc_body_start = expanded_raw.find(r"\begin{document}")
    search_start = doc_body_start if doc_body_start != -1 else 0
    m_app = re.search(r"(?:\\appendix(?![A-Za-z@])|\\begin\s*\{appendices\})", expanded_raw[search_start:])
    app_idx = (search_start + m_app.start()) if m_app else -1
    expanded_main = expanded_raw[:app_idx] if app_idx != -1 else expanded_raw
    expanded_appendix = expanded_raw[app_idx:] if app_idx != -1 else ""

    # Extract normalized appendix section titles so PDF parser recognizes pre-References \appendix reliably
    app_section_titles: list[str] = []
    if expanded_appendix:
        for sm in re.finditer(r"\\(?:section|chapter)\*?(?:\[[^\]]*\])?\{([^}]+)\}", expanded_appendix):
            st = _norm_for_match(sm.group(1))
            if len(st) >= 3 and st not in app_section_titles:
                app_section_titles.append(st)

    # Parse \graphicspath{{dir1/}{dir2/}} + directories of imported/included files
    gpaths: list[Path] = [root_dir]
    for gp in extra_gpaths:
        if gp not in gpaths:
            gpaths.append(gp)
    for gm in _GRAPHICSPATH_RE.finditer(expanded_raw):
        for dm in re.finditer(r"\{([^{}]+)\}", gm.group(1)):
            cand = (root_dir / dm.group(1).strip()).resolve()
            if cand.is_dir() and cand not in gpaths:
                gpaths.append(cand)
    for common in ("figures", "figs", "img", "images"):
        cand = (root_dir / common).resolve()
        if cand.is_dir() and cand not in gpaths:
            gpaths.append(cand)

    # Parse \bibliography{a,b} and \addbibresource{x.bib}
    bib_paths: list[Path] = []
    if explicit_bib is not None:
        bib_paths.append(explicit_bib.resolve())
    else:
        for bm in _BIB_CMD_RE.finditer(expanded_raw):
            for entry in bm.group(1).split(","):
                name = entry.strip()
                if not name:
                    continue
                p = root_dir / name
                if not p.suffix:
                    p = p.with_suffix(".bib")
                if p.is_file() and p.resolve() not in bib_paths:
                    bib_paths.append(p.resolve())
        if not bib_paths:
            default_bib = root_dir / "references.bib"
            if default_bib.is_file():
                bib_paths.append(default_bib.resolve())
            else:
                for cand in sorted(root_dir.glob("*.bib")):
                    bib_paths.append(cand.resolve())

    # Prefer .log and .aux sitting next to the target compiled PDF (supports build/main.pdf --tex main.tex!)
    log_cands = []
    aux_cands = []
    if pdf_path is not None:
        pdf_res = Path(pdf_path).resolve()
        log_cands.append(pdf_res.with_suffix(".log"))
        aux_cands.append(pdf_res.with_suffix(".aux"))
    log_cands.append(root_tex.with_suffix(".log"))
    aux_cands.append(root_tex.with_suffix(".aux"))

    log_path = next((p for p in log_cands if p.is_file()), None)
    aux_path = next((p for p in aux_cands if p.is_file()), None)
    log_ov, log_uref, log_ucite, log_mlab, loaded_sys_files = _parse_latex_log(log_path) if log_path else ([], [], [], [], set())
    aux_groups, aux_keys = _parse_aux_citations(aux_path)

    # Filter out confirmed TeX Live system support files (e.g. \input{glyphtounicode}) from unresolved_inputs
    unresolved_inputs = [u for u in unresolved_inputs if not _is_system_tex_file(u["target"], loaded_sys_files)]

    # Detect natbib numeric citation rendering mode (round / super / square) across BOTH main TeX AND local .sty files!
    opts_src = expanded_raw + "\n" + "\n".join(local_sty_chunks)
    natbib_opts: set[str] = set()
    for nm in re.finditer(r"\\(?:usepackage|RequirePackage)\s*\[([^\]]+)\]\s*\{natbib\}", opts_src):
        for tok in nm.group(1).split(","):
            natbib_opts.add(tok.strip().lower())
    for pm in re.finditer(r"\\PassOptionsToPackage\s*\{([^}]+)\}\s*\{natbib\}", opts_src):
        for tok in pm.group(1).split(","):
            natbib_opts.add(tok.strip().lower())
    for sm in re.finditer(r"\\setcitestyle\s*\{([^}]+)\}", opts_src):
        for tok in sm.group(1).split(","):
            natbib_opts.add(tok.strip().lower())
    natbib_num_style = ""
    if "super" in natbib_opts or re.search(r"\\(?:usepackage|RequirePackage)(?:\[[^\]]*\])?\{overcite\}", opts_src):
        natbib_num_style = "super"
    elif "numbers" in natbib_opts and "round" in natbib_opts:
        natbib_num_style = "round"
    elif "numbers" in natbib_opts:
        natbib_num_style = "square"

    # Count verified main-body TeX citation calls (excluding \nocite, \phantom, macro definitions)
    body_main = expanded_main[doc_body_start:] if doc_body_start != -1 else expanded_main
    body_main_clean = re.sub(r"\\(?:h|v)?phantom\{[^{}]*\}", " ", body_main)
    cur_sec = "0"
    sec_marks = [(m.start(), m.group(1).strip()) for m in re.finditer(r"\\section\*?(?:\[[^\]]*\])?\{([^}]+)\}", body_main_clean)]
    sec_pos_idx = 0
    tex_main_cite_groups = 0
    tex_main_cite_inst = 0
    tex_main_cite_events: list[tuple[str, str]] = []
    for cm in REAL_CITE_CMD_RE.finditer(body_main_clean):
        line_start = body_main_clean.rfind("\n", 0, cm.start()) + 1
        lpref = body_main_clean[line_start:cm.start()].lstrip()
        if lpref.startswith((r"\newcommand", r"\renewcommand", r"\providecommand", r"\def")):
            continue
        while sec_pos_idx < len(sec_marks) and sec_marks[sec_pos_idx][0] <= cm.start():
            cur_sec = sec_marks[sec_pos_idx][1]
            sec_pos_idx += 1
        keys = [k.strip() for k in cm.group(1).split(",") if k.strip() and "#" not in k and "\\" not in k]
        if keys:
            tex_main_cite_groups += 1
            tex_main_cite_inst += len(keys)
            for k in keys:
                tex_main_cite_events.append((f"TEX:{k}", cur_sec))

    return TexProject(
        root_tex=root_tex,
        root_dir=root_dir,
        expanded_raw=expanded_raw,
        expanded_raw_with_comments=expanded_raw_with_comments,
        expanded_main=expanded_main,
        expanded_appendix=expanded_appendix,
        appendix_offset=app_idx,
        source_files=source_files,
        unresolved_inputs=unresolved_inputs,
        cycles=cycles,
        line_offsets=line_offsets,
        line_meta=line_meta,
        norm_lines=norm_lines,
        graphics_paths=gpaths,
        bib_paths=bib_paths,
        log_path=log_path,
        log_overfulls=log_ov,
        log_undef_refs=log_uref,
        log_undef_cites=log_ucite,
        log_mult_labels=log_mlab,
        aux_path=aux_path,
        aux_citation_groups=aux_groups,
        aux_cited_keys=aux_keys,
        natbib_num_style=natbib_num_style,
        tex_main_cite_groups=tex_main_cite_groups,
        tex_main_cite_inst=tex_main_cite_inst,
        tex_main_cite_events=tex_main_cite_events,
        app_section_titles=app_section_titles,
        local_sty_defs="\n".join(local_sty_chunks),
        str_macros=dict(str_macros),
    )


def check_tex_pdf_consistency(tex_proj: TexProject, parsed: Any, pdf_path: Path) -> list[dict[str, Any]]:
    """Verify TeX source tree and compiled PDF belong to the same build (closes stale/mismatched TeX<->PDF hack)."""
    issues: list[dict[str, Any]] = []
    pdf_mtime = pdf_path.stat().st_mtime if pdf_path.exists() else 0.0
    newer_tex = [f.name for f in tex_proj.source_files if f.stat().st_mtime > pdf_mtime + 2.0]
    if newer_tex:
        issues.append({
            "rule": "IN.stale_pdf",
            "severity": "WARN",
            "category": "Integrity",
            "message": f"LaTeX source ({', '.join(newer_tex[:4])}) was modified after {pdf_path.name}; recompile PDF so PDF and TeX diagnostics reflect the same revision.",
            "location": newer_tex[0],
            "search": "",
        })

    if tex_proj.unresolved_inputs:
        u0 = tex_proj.unresolved_inputs[0]
        issues.append({
            "rule": "IN.unresolved_input",
            "severity": "FAIL",
            "category": "Integrity",
            "message": f"Could not resolve {len(tex_proj.unresolved_inputs)} \\input/\\include file(s) (e.g., '{u0['target']}' at {u0['from']}:{u0['line']}); TeX checks may be incomplete.",
            "location": f"{u0['from']}:{u0['line']}",
            "search": u0["target"],
        })
    if tex_proj.cycles:
        issues.append({
            "rule": "IN.input_cycle",
            "severity": "FAIL",
            "category": "Integrity",
            "message": f"Detected recursive \\input cycle involving: {', '.join(tex_proj.cycles)}.",
            "location": tex_proj.cycles[0],
            "search": "",
        })

    # Prose token overlap check: extract distinctive >=6-char words from expanded_main vs PDF main_core
    doc_start = tex_proj.expanded_main.find(r"\begin{document}")
    body_tex = tex_proj.expanded_main[doc_start:] if doc_start != -1 else tex_proj.expanded_main
    tex_norm = _norm_for_match(body_tex)
    tex_toks = {w for w in tex_norm.split() if len(w) >= 6 and w.isalpha()}
    pdf_txt = " ".join(p.text for p in parsed.paragraphs if p.zone in ("abstract", "main_core"))
    pdf_toks = {w for w in _norm_for_match(pdf_txt).split() if len(w) >= 6 and w.isalpha()}
    if len(pdf_toks) >= 40 and len(tex_toks) < 20:
        issues.append({
            "rule": "IN.tex_pdf_mismatch",
            "severity": "FAIL",
            "category": "Integrity",
            "message": (
                f"LaTeX source contains only {len(tex_toks)} distinctive body words vs {len(pdf_toks)} in compiled PDF "
                "(empty/stub .tex file or unexpanded inputs)."
            ),
            "location": tex_proj.root_tex.name,
            "search": "",
        })
    elif len(tex_toks) >= 20 and len(pdf_toks) >= 40:
        overlap_pdf = len(tex_toks & pdf_toks) / max(1, len(pdf_toks))
        overlap_tex = len(tex_toks & pdf_toks) / max(1, len(tex_toks))
        if overlap_pdf < 0.45 or overlap_tex < 0.35:
            issues.append({
                "rule": "IN.tex_pdf_mismatch",
                "severity": "FAIL",
                "category": "Integrity",
                "message": (
                    f"TeX source and compiled PDF appear mismatched (distinctive-word overlap: "
                    f"{overlap_pdf*100:.0f}% of PDF words in TeX, {overlap_tex*100:.0f}% of TeX words in PDF). "
                    "Verify --tex points to the source that compiled this PDF."
                ),
                "location": tex_proj.root_tex.name,
                "search": "",
            })

    # Check if log file is fresh and has compiler-verified undefined refs/cites or multiply-defined labels
    if tex_proj.log_path and tex_proj.log_path.stat().st_mtime >= pdf_mtime - 5.0:
        log = tex_proj.log_path.read_text(encoding="utf-8", errors="replace")
        fatal = re.search(r"^! (?:Emergency stop|.*Fatal error occurred|LaTeX Error:).*", log, re.M)
        if fatal:
            issues.append(dict(rule="IN.compile", severity="FAIL", category="Integrity",
                               message=fatal.group(), location=tex_proj.log_path.name))
        if tex_proj.log_undef_refs:
            issues.append({
                "rule": "AP.4",
                "severity": "FAIL",
                "category": "Integrity",
                "message": f"pdflatex log reports {len(tex_proj.log_undef_refs)} undefined reference(s): {', '.join(tex_proj.log_undef_refs[:6])}.",
                "location": tex_proj.log_path.name,
                "search": tex_proj.log_undef_refs[0],
            })
        if tex_proj.log_mult_labels:
            issues.append({
                "rule": "AP.4",
                "severity": "FAIL",
                "category": "Integrity",
                "message": f"pdflatex log reports {len(tex_proj.log_mult_labels)} multiply-defined label(s): {', '.join(tex_proj.log_mult_labels[:6])}.",
                "location": tex_proj.log_path.name,
                "search": tex_proj.log_mult_labels[0],
            })
        if tex_proj.log_undef_cites:
            issues.append({
                "rule": "C.7",
                "severity": "FAIL",
                "category": "Citations",
                "message": f"pdflatex log reports {len(tex_proj.log_undef_cites)} undefined citation(s): {', '.join(tex_proj.log_undef_cites[:6])}.",
                "location": tex_proj.log_path.name,
                "search": tex_proj.log_undef_cites[0],
            })
    return issues
