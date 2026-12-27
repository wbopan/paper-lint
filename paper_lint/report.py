"""Layered Markdown & strict-JSON report renderer for paper-lint (v1.0.0).

Diagnostic UX design:
  - Executive Verdict & Execution Coverage Contract at top (zero silent skips or hidden missing pillars).
  - Optional Iteration Delta when `--compare-prev` is supplied.
  - Layer 1: Deterministic Hard Fixes (`zlab_lint` + `figure_lint`) with `file.tex:line` locators.
  - Layer 2: Localized Actionable Writing Hotspots (never silently hides total counts; shows `file.tex:line`,
    concrete rare verbs, implicit novel 2-word compounds, comma-pivot examples, and table-echo sentences).
  - Layer 3: 9-Family Orthogonal Scorecard (grouped root causes + fix direction, not a 65-row wall of collinear noise),
    with the full raw metric table collapsed inside `<details>`.
  - Optional Layer 4: `--llm` quote-verified semantic findings with coverage disclosure.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_text(s: str) -> str:
    return _CTRL_CHAR_RE.sub("", s)


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace float NaN / Inf with None and strip NUL/control chars for strict JSON & UTF-8 text."""
    if isinstance(obj, str):
        return _clean_text(obj)
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_json(x) for x in obj]
    return obj


def _loc_badge(item: dict[str, Any]) -> str:
    parts = []
    if item.get("page"):
        parts.append(f"p.{item['page']}")
    if item.get("section"):
        parts.append(str(item["section"]))
    if item.get("source_loc"):
        parts.append(f"`{item['source_loc']}`")
    return ", ".join(parts)


def render_markdown_report(result: dict[str, Any]) -> str:
    meta = result["paper"]
    cov = result.get("coverage", {})
    verd = result.get("verdict", {})
    ts = result["text_stats"]
    zl = result["zlab"]
    fl = result["figlint"]
    llm = result.get("llm")
    diff = result.get("diff_prev")

    lines: list[str] = []
    v_status = verd.get("status", "UNKNOWN")
    lines.append(f"# Paper-Lint Diagnostic Report: {meta['name']} — **{v_status}**")
    lines.append("")

    # Verdict & blockers box
    if verd.get("blockers"):
        lines.append("**Pass-Gate Blockers (Fix These First):**")
        for b in verd["blockers"]:
            lines.append(f"- {b}")
        lines.append("")
    elif v_status in ("PASS", "PASS_WITH_WARNINGS"):
        lines.append(f"> **Verdict: {v_status}** — Zero pass-gate blockers. {verd.get('caveat', '')}")
        lines.append("")

    if verd.get("warnings"):
        lines.append("**Advisory Warnings:**")
        for w in verd["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    if diff:
        lines.append("## Iteration Delta (vs Previous Run)")
        lines.append(
            f"- Verdict: `{diff['prev_verdict']}` -> **`{diff['cur_verdict']}`** | "
            f"Layer 1 FAIL delta: `{diff['zlab_fail_delta']:+d}`, WARN delta: `{diff['zlab_warn_delta']:+d}` | "
            f"Hotspot sentences delta: `{diff['hotspot_sents_delta']:+d}` | "
            f"Failing writing families delta: `{diff['families_fail_delta']:+d}`"
        )
        if diff.get("improved_families"):
            lines.append(f"- Improved families: {', '.join(diff['improved_families'])}")
        if diff.get("regressed_families"):
            lines.append(f"- Regressed families: {', '.join(diff['regressed_families'])}")
        lines.append("")

    # Execution Coverage Contract
    lines.append("## 0. Execution Coverage & Paper Overview")
    lines.append("")
    lines.append(
        f"- **PDF:** `{meta['pdf_path']}` ({meta['n_pages']} total pages; {meta.get('main_core_end_page', meta['main_body_pages'])} main-core pages; "
        f"{'2-column' if meta['is_two_col'] else '1-column'}; body {meta['body_size']}pt; {meta['n_references']} refs)"
    )
    if meta.get("tex_path"):
        lines.append(f"- **LaTeX Source:** `{meta['tex_path']}` ({cov.get('tex_files_checked', 1)} `.tex` file(s), {cov.get('bib_files_checked', 0)} `.bib` file(s))")
    else:
        lines.append("- **Source Mode:** `pdf_only` (LaTeX source, BibTeX, and per-figure vector checks were NOT run)")
    lines.append(
        f"- **Pillars:** ran=`{', '.join(cov.get('pillars_ran', [])) or 'none'}`"
        + (f" | skipped=`{', '.join(cov.get('pillars_skipped', []))}`" if cov.get("pillars_skipped") else "")
        + (f" | error=`{', '.join(cov.get('pillars_error', []))}`" if cov.get("pillars_error") else "")
    )
    if cov.get("baseline_n"):
        lines.append(
            f"- **Pre-2022 Baseline:** {cov['baseline_n']} papers (active slice: `{cov.get('slice', 'all')}`, n={cov.get('slice_n', '?')}; sha256 `{cov.get('baseline_sha256', '')}`)"
        )
    if meta.get("parse_warnings"):
        lines.append(f"- **Parser Warnings:** {'; '.join(meta['parse_warnings'])}")
    if not cov.get("parse_integrity_ok", True):
        lines.append(f"- **PARSE INTEGRITY ERROR:** {'; '.join(cov.get('parse_integrity_errors', []))}")

    fc = fl.get("counts", {})
    ev = ts.get("evidence", {})
    ofam = ts.get("orthogonal_families", {})
    n_hot_s = ev.get("n_sentence_hotspots_total", len(ev.get("sentence_hotspots", [])))
    n_hot_p = len(ev.get("high_entropy_paras", [])) + len(ev.get("para_open_dump_samples", []))
    n_hot_ct = len(ev.get("caption_hotspots", [])) + len(ev.get("table_hotspots", []))

    lines.append("")
    lines.append("| Layer / Pillar | Status | FAIL | WARN | INFO | Scope / Denominator |")
    lines.append("|---|---|---:|---:|---:|---|")
    lines.append(
        f"| Layer 1a: `zlab_lint` | `{zl.get('status','OK')}` | {zl['summary']['FAIL']} | {zl['summary']['WARN']} | {zl['summary']['INFO']} "
        f"| {zl.get('tex_files_checked',0)} tex / {zl.get('bib_files_checked',0)} bib (Appendix: grammar/format only) |"
    )
    lines.append(
        f"| Layer 1b: `figure_lint` | `{fl.get('status','OK')}` | {fc.get('main_fail',0)} | {fc.get('main_warn',0) + sum(1 for c in fl.get('consistency_flags',[]) if c['severity']=='WARN')} | {fc.get('appendix',0)} app "
        f"| {fc.get('main_total',0)} main figs ({fc.get('pdf_main_captions',0)} PDF main fig caps), {fc.get('missing',0)} missing, {fc.get('error',0)} err |"
    )
    lines.append(
        f"| Layer 2: Localized Hotspots | `{ts.get('status','OK')}` | - | {n_hot_s + n_hot_p + n_hot_ct} | - "
        f"| {n_hot_s} sentences, {n_hot_p} paras, {len(ev.get('caption_hotspots',[]))} captions, {len(ev.get('table_hotspots',[]))} tables |"
    )
    lines.append(
        f"| Layer 3: 9-Family Profile (`{ts.get('slice','all')}`, n={cov.get('slice_n',0)}) | `{ts.get('status','OK')}` | {ofam.get('n_families_fail',0)}/9 fam | {ofam.get('n_families_warn',0)}/9 fam | - "
        f"| {len(ts.get('comparisons',[]))} empirical metrics grouped into 9 orthogonal families |"
    )
    if llm and llm.get("enabled"):
        lf = llm.get("findings", [])
        lcov = llm.get("coverage", {})
        lines.append(
            f"| Optional `--llm` Enhancer | `{llm.get('status','OK')}` | {sum(1 for x in lf if x.get('severity')=='FAIL')} | {sum(1 for x in lf if x.get('severity')=='WARN')} | 0 "
            f"| {llm.get('batches_ok',0)}/{llm.get('batches_total',0)} batches ok ({lcov.get('audited_coverage_pct',0):.0f}% batch success), {llm.get('dropped_ungrounded_quotes',0)} invalid/ungrounded dropped |"
        )
    lines.append("")

    # =======================================================
    # LAYER 1: Deterministic Hard Fixes (zlab_lint + figure_lint)
    # =======================================================
    lines.append("## 1. Layer 1: Deterministic Hard Fixes (`zlab_lint` + `figure_lint`)")
    lines.append("")
    lines.append("### 1.1 Format, Layout, Typography, Integrity & BibTeX (`zlab_lint`)")
    lines.append("")
    for sev in ("FAIL", "WARN", "INFO"):
        sub = [f for f in zl["findings"] if f["severity"] == sev]
        if not sub:
            continue
        show_lim = 50 if sev == "FAIL" else (25 if sev == "WARN" else 15)
        lines.append(f"**{sev} ({len(sub)} total)**" + (f" *(showing first {show_lim}; full list in JSON)*" if len(sub) > show_lim else ""))
        for f in sub[:show_lim]:
            loc = f" [{f['location']}]" if f.get("location") else ""
            srch = f" — Search: `\"{f['search']}\"`" if f.get("search") else ""
            lines.append(f"- **`{f['rule']}`** ({f['category']}){loc}: {f['message']}{srch}")
        lines.append("")

    lines.append("### 1.2 Figures, Annotations & Cross-Figure Consistency (`figure_lint`)")
    lines.append("")
    for rw in fl.get("pdf_reconciliation_warnings", []):
        lines.append(f"> **Coverage Note:** {rw}")
        lines.append("")
    fl_cons = fl.get("consistency_flags", [])
    if fl_cons:
        lines.append("**Cross-Figure Consistency (Main Body):**")
        for cf in fl_cons:
            lines.append(f"- **`{cf['rule']}`** ({cf['severity']}): {cf['message']}")
        lines.append("")
    fl_figs = fl.get("figures", [])
    if fl_figs:
        lines.append("| Figure | Zone | Type | Loc | Width (in) | Font | Med/Min pt | Words | Nums | Dot-Abbrs | Outside | Status |")
        lines.append("|---|---|---|---|---:|---|---|---:|---:|---:|---:|---|")
        for fg in fl_figs:
            out_str = f"{fg.get('n_outside','?')}/{fg.get('n_total','?')}" if "n_outside" in fg else fg.get("error", "-")
            pt_str = f"{fg.get('font_med','-')}/{fg.get('font_min','-')}" if fg.get("font_med") else "-"
            da_cnt = len(fg.get("dot_abbrs", [])) if isinstance(fg.get("dot_abbrs"), list) else "-"
            sloc = f"`{fg['source_loc']}`" if fg.get("source_loc") else "-"
            lines.append(
                f"| `{fg['rel_path']}` | {fg['zone']} | {fg.get('ftype','-')} | {sloc} | {fg.get('width_in',0):.2f} "
                f"| `{fg.get('main_font', '-')}` | {pt_str} | {fg.get('n_words','-')} | {fg.get('n_numbers_total','-')} "
                f"| {da_cnt} | {out_str} | **{fg.get('status')}** |"
            )
        lines.append("")
        for fg in fl_figs:
            outs = fg.get("outside_metrics", [])
            zflags = fg.get("zlab_fig_flags", [])
            if outs or zflags or fg.get("error"):
                zone_note = " *(Appendix — INFO only, does not block pass gate)*" if fg.get("zone") == "appendix" else ""
                lines.append(f"- **`{fg['rel_path']}` ({fg.get('ftype','?')}, {fg.get('width_in','?')}in){zone_note}:**")
                if fg.get("error"):
                    lines.append(f"  - `[ERROR]` {fg['error']}")
                for zf in zflags:
                    lines.append(f"  - `[{zf['rule']}]` ({zf['severity']}) {zf['message']}")
                for o in outs:
                    lines.append(f"  - `[figlint/{o['dim']}]` {o['label']}: **{o['value']}** ({o['side']}, ref P10-P90=[{o['p10']}, {o['p90']}], P{o['pct']:.0f})")
        lines.append("")
    elif fl.get("status") != "SKIPPED":
        lines.append("No `\\includegraphics` figures audited (PDF-only mode or no included graphics).")
        lines.append("")

    # =======================================================
    # LAYER 2: Localized Actionable Writing Hotspots
    # =======================================================
    lines.append("## 2. Layer 2: Localized Writing Hotspots (Concrete Edit Targets)")
    lines.append("")
    sh_all = ev.get("sentence_hotspots", [])
    if sh_all:
        show_n = min(15, len(sh_all))
        lines.append(f"### 2.1 Top Overloaded / Defensive / Telegraphic Sentences (Showing {show_n} of {n_hot_s} total)")
        lines.append("")
        for sh in sh_all[:show_n]:
            lines.append(f"- **[{_loc_badge(sh)}]** `{' + '.join(sh['tags'])}` — Search: `\"{sh['quote']}\"`")
        lines.append("")

    if ev.get("comma_pivot_samples"):
        lines.append(f"### 2.2 Repetitive Mid-Sentence Contrastive Pivots (`, while / , whereas / , yet` — {len(ev['comma_pivot_samples'])} shown)")
        lines.append("")
        for cp in ev["comma_pivot_samples"][:8]:
            lines.append(f"- **[{_loc_badge(cp)}]** Search: `\"{cp['quote']}\"`")
        lines.append("")

    if ev.get("defensive_prose_samples") or ev.get("stat_clutter_sample"):
        lines.append("### 2.3 Main-Body Defensive & Statistical Clutter (Move CIs / P90 / Audits to Appendix)")
        lines.append("")
        for d in ev.get("defensive_prose_samples", [])[:8]:
            lines.append(f"- **[{_loc_badge(d)}]** cues=`{', '.join(d['cues'])}` — Search: `\"{d['quote']}\"`")
        if ev.get("stat_clutter_sample"):
            lines.append("- **Main-body CI/quantile/p-value tokens:** " + ", ".join(f"`{x}`" for x in ev["stat_clutter_sample"][:15]))
        lines.append("")

    if ev.get("high_entropy_paras") or ev.get("para_open_dump_samples"):
        lines.append("### 2.4 High Semantic-Entropy & Number-Front-Loaded Paragraphs")
        lines.append("")
        for p in ev.get("high_entropy_paras", [])[:8]:
            lines.append(f"- **[{_loc_badge(p)}]** **{p['n_dims']} dims (H={p['entropy']} bits)** — Search: `\"{p['quote']}\"`")
        for po in ev.get("para_open_dump_samples", [])[:6]:
            lines.append(f"- **[{_loc_badge(po)}]** **opening_sent_dump ({po['n_nums']} nums in 1st sentence)** — Search: `\"{po['quote']}\"`")
        lines.append("")

    if ev.get("caption_hotspots") or ev.get("table_hotspots") or ev.get("table_echo_sentences"):
        lines.append("### 2.5 Overloaded Captions, Tables & Verbatim Table-Echo Sentences")
        lines.append("")
        for ch in ev.get("caption_hotspots", []):
            lines.append(f"- **{ch['target']} ({_loc_badge(ch)})** `{', '.join(ch['tags'])}` — Search: `\"{ch['quote']}\"`")
        for th in ev.get("table_hotspots", []):
            lines.append(f"- **{th['target']} (p.{th['page']}, {th['shape']})** `{', '.join(th['tags'])}`")
        for te in ev.get("table_echo_sentences", [])[:6]:
            lines.append(f"- **Table-echo [{_loc_badge(te)}]** repeats `{', '.join(te['nums'])}` — Search: `\"{te['quote']}\"`")
        lines.append("")

    if ev.get("top_unseen_bigrams"):
        lines.append(
            f"**Implicit Novel 2-Word Compound Concepts (0% in {cov.get('baseline_n', 119)} pre-2022 papers — unpack or explain on 1st use):** "
            + ", ".join(f"`{x['phrase']}` ({x['count']}x)" for x in ev["top_unseen_bigrams"][:14])
        )
        lines.append("")
    if ev.get("top_rare_verb_adj_words") or ev.get("figurative_verb_top"):
        lines.append("**Unusual / Vivid Verbs & Modifiers (<5% pre-2022 DF — prefer plain abstract technical verbs):**")
        if ev.get("figurative_verb_top"):
            lines.append("- Figurative/vivid verbs: " + ", ".join(f"`{w}` ({c}x)" for w, c in ev["figurative_verb_top"][:12]))
        if ev.get("top_rare_verb_adj_words"):
            lines.append("- Corpus-rare verbs/modifiers: " + ", ".join(f"`{x['word']}` ({x['count']}x, DF={x['pre2022_df_pct']}%)" for x in ev["top_rare_verb_adj_words"][:12]))
        lines.append("")
    if ev.get("abs_concl_shared_numbers"):
        lines.append("**Abstract-to-Conclusion Repeated Exact Numbers:** " + ", ".join(f"`{x}`" for x in ev["abs_concl_shared_numbers"]))
        lines.append("")
    if ev.get("mono_tokens_sample") or ev.get("code_idents_sample"):
        lines.append("**Monospace / Code Primitives in Main Prose:**")
        if ev.get("mono_tokens_sample"):
            lines.append("- Monospace tokens: " + ", ".join(f"`{w}` ({c}x)" for w, c in ev["mono_tokens_sample"][:12]))
        if ev.get("code_idents_sample"):
            lines.append("- Code-style identifiers: " + ", ".join(f"`{w}` ({c}x)" for w, c in ev["code_idents_sample"][:12]))
        lines.append("")

    # =======================================================
    # LAYER 3: 9-Family Orthogonal Scorecard (No Collinear Noise Wall!)
    # =======================================================
    if ofam.get("families"):
        lines.append(f"## 3. Layer 3: 9-Family Orthogonal Writing Scorecard (`{ts.get('slice','all')}`, n={cov.get('slice_n',0)})")
        lines.append("")
        gcal = ts.get("ref_meta", {}).get("orthogonal_gate_calibration", {})
        pr2 = gcal.get("pass_rate_le2_families_fail_pct", 79.8)
        pr3 = gcal.get("pass_rate_le3_families_fail_pct", 92.4)
        bn = cov.get("baseline_n", gcal.get("n_papers", 119))
        lines.append(f"> Focus on the failing **families** below rather than chasing individual raw percentiles. Pass gate allows at most 2 failing orthogonal families (strict leave-one-out calibrated on {bn} pre-ChatGPT top-venue papers: {pr2:.1f}% pass <=2, {pr3:.1f}% pass <=3).")
        lines.append("")
        lines.append("| # | Orthogonal Family | Status | Failing Signals | Key Outlier(s) vs Pre-2022 P50 |")
        lines.append("|---:|---|---|---:|---|")
        for idx, fm in enumerate(ofam["families"], start=1):
            if fm["status"] == "NA" or fm["n_present"] == 0:
                detail_str = "Not applicable (insufficient data)"
            else:
                top_f = "; ".join(f"{x['label']}: **{x['value']:.2f}** (P50={x['p50']:.2f}, P{x['percentile']:.0f})" for x in fm["failing"][:2])
                detail_str = top_f or "Within pre-2022 range"
            lines.append(f"| {idx} | **{fm['name']}** | **{fm['status']}** | {fm['n_fail']}/{fm['n_present']} | {detail_str} |")
        lines.append("")
        for fm in ofam["families"]:
            if fm["status"] in ("FAIL", "WARN") and fm["failing"]:
                lines.append(f"- **{fm['name']} (`{fm['status']}`):** {fm['fix_hint']}")
                for x in fm["failing"]:
                    lines.append(f"  - {x['label']}: **{x['value']:.2f}** (pre-2022 P10={x['p10']:.2f}, P50={x['p50']:.2f}, P90={x['p90']:.2f}; P{x['percentile']:.0f})")
        lines.append("")

        if ts.get("comparisons"):
            lines.append(f"<details><summary>Full Pre-2022 Metric Comparison Table ({len(ts['comparisons'])} Metrics)</summary>")
            lines.append("")
            lines.append("| Group | Metric | Paper | P10 | P25 | P50 | P75 | P90 | Ref n | Pct | Status |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in ts["comparisons"]:
                lines.append(
                    f"| `{r['group']}` | {r['label']} | {r['value']:.2f} | {r['p10']:.2f} | {r['p25']:.2f} | {r['p50']:.2f} | {r['p75']:.2f} | {r['p90']:.2f} | {r.get('ref_n','-')} | P{r['percentile']:.0f} | {r['status']} |"
                )
            lines.append("")
            lines.append("</details>")
            lines.append("")

    # =======================================================
    # OPTIONAL LAYER 4: --llm Semantic Findings
    # =======================================================
    if llm and llm.get("enabled"):
        lines.append("## 4. Optional `--llm` Semantic Audit (Quote-Verified)")
        lines.append("")
        if llm.get("error"):
            lines.append(f"- **Error:** {llm['error']}")
        else:
            lcov = llm.get("coverage", {})
            lines.append(
                f"Models: `{', '.join(llm.get('models', []))}` | Batches: {llm.get('batches_ok')}/{llm.get('batches_total')} ok | "
                f"Coverage: {lcov.get('coverage_pct',0):.0f}% ({lcov.get('sections_included',0)} sections, {lcov.get('captions_included',0)} captions, {lcov.get('tables_included',0)} tables; images not audited visually) | "
                f"Dropped ungrounded quotes: {llm.get('dropped_ungrounded_quotes', 0)}"
            )
            lines.append("")
            for f in llm.get("findings", []):
                lines.append(
                    f"- **`{f.get('rule')}`** ({f.get('severity')}, {f.get('section')}, `{f.get('model')}`): "
                    f"{f.get('issue')} **Fix:** {f.get('suggestion')} — Search: `\"{f.get('search', '')[:140]}\"`"
                )
        lines.append("")

    return _clean_text("\n".join(lines))


def write_reports(result: dict[str, Any], out_md: Path, out_json: Path | None = None) -> None:
    clean = sanitize_for_json(result)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(clean), encoding="utf-8")
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
