"""Layered Markdown & strict-JSON report renderer for paper-lint (v1.2.0).

Diagnostic UX design:
  - Executive Verdict & Execution Coverage Contract at top (zero silent skips or hidden missing pillars).
  - Optional Iteration Delta when `--compare-prev` is supplied.
  - Layer 1: Deterministic Hard Fixes (`zlab_lint` + `figure_lint`) with `file.tex:line` locators.
  - Layer 2: Localized Actionable Writing Hotspots (never silently hides total counts; shows `file.tex:line`,
    concrete rare verbs, implicit novel 2-word compounds, comma-pivot examples, and table-echo sentences).
  - Layer 3: 8-Family Pure Two-Sided Distributional Fidelity Scorecard (`[P5, P95]` gate, `<=P2/>=P98` extreme spotlight, `P5-P10/P90-P95` warnings),
    with the full raw metric table collapsed inside `<details>`.
  - Optional Layer 4: `--llm` quote-verified semantic findings with coverage disclosure.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

GUIDANCE = "Use these diagnostics to improve clarity, visual quality and the natural flow of a 2020–2023 top-conference Oral paper. Never pad text, delete words mechanically or split sentences to change variance just to pass. If a warning does not fit the paper, tell the user which one and why, and leave the passage intact."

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


def _cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ")


def _measurement(x):
    value = x.get("value")
    ref = x.get("reference")
    if not ref:
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items())
        return f"{value} (no empirical rank)"
    if isinstance(value, dict):
        return "<br>".join(
            f"{key} {_measurement(dict(value=v, reference=ref[key], percentile=ref[key]['percentile']))}"
            for key, v in value.items()
        )
    bounds = ", ".join(f"{k.upper()}={ref[k]:.4g}" for k in ("p5", "p50", "p75", "p90", "p95") if k in ref)
    return f"{value:.5g} · P{x['percentile']:.3f} · {bounds}"


def _diagnostic_table(rows):
    lines = ["| Value & Percentile | Criterion | Why | Localization |", "|---|---|---|---|"]
    for x in rows:
        name = " + ".join(x["rules"]) if x.get("rules") else x.get("rule") or x["key"]
        loc = x["localization"]
        for b in x.get("boxes", []):
            loc += f" · {' '.join(b['labels'])} {b['radius']:.3f} at {[round(z, 1) for z in b['bbox']]}"
        for f in x.get("floats", []):
            if f.get("reference"):
                loc += f" · {f['id']} gap " + _measurement(
                    dict(value=f["distance"], reference=f["reference"], percentile=f["reference"]["percentile"])
                )
        cells = (
            f"`{name}` {_measurement(x)}",
            f"**{x['tier']}** · {x['slice']} · {x['criterion']}",
            x["why"],
            loc,
        )
        lines.append("| " + " | ".join(map(_cell, cells)) + " |")
    return lines + [""]


def _semantic_report(data):
    lines = ["## Optional local semantic diagnostics", ""]
    if data.get("error"):
        return lines + [data["error"], ""]
    lines += _diagnostic_table(data["comparisons"])
    if data["missing"]:
        lines.append("Insufficient observations for " + ", ".join(data["missing"]))
    lines.extend(
        [
            "### Top Surprising (subject, verb) Sentences",
            "",
            "Manual inspection only. No automatic replacement or authorship inference.",
            "",
        ]
    )
    for x in data["surprising"]:
        lines.append(f"- p.{x['p']} ({x['subject']}, {x['verb']}) · {x['surp']:.3f} nats · {x['s']}")
    lines += [
        "",
        "### Top 5 Non-Adjacent Near-Duplicate Sentence Pairs",
        "",
        "Retrieval aids only. Similar sentences can make opposite claims.",
        "",
    ]
    for pair in data["retrieval_only"]["pairs"]:
        lines.append(
            f"- {pair['cosine']:.4f} · "
            + " / ".join(f"p.{pair[k]['page']} {pair[k]['quote']}" for k in ("left", "right"))
        )
    lines += ["", "<details><summary>Shared-Head Recurring NP Index · retrieval aid only</summary>", ""]
    for head, variants in data["retrieval_only"]["shared_heads"].items():
        lines.append(
            f"- **{head}** · "
            + ", ".join(f"{v} (p.{occ[0]['page']}, sentence {occ[0]['sentence']})" for v, occ in variants.items())
        )
    return lines + ["", "</details>", ""]


def render_markdown_report(result: dict[str, Any]) -> str:
    meta = result["paper"]
    cov = result.get("coverage", {})
    verd = result.get("verdict", {})
    ts = result["text_stats"]
    zl = result["zlab"]
    fl = result["figlint"]
    llm = result.get("llm")
    diff = result.get("diff_prev")

    lines: list[str] = ["> " + GUIDANCE, ""]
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
            f"- **2020–2023 Baseline:** {cov['baseline_n']} papers (active slice: `{cov.get('slice', 'all')}`, n={cov.get('slice_n', '?')}; sha256 `{cov.get('baseline_sha256', '')}`)"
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
    n_fam_tot = ofam.get("n_families_total", 8)
    lines.append(
        f"| Layer 3: {n_fam_tot}-Family Fidelity (`{ts.get('slice','all')}`, n={cov.get('slice_n',0)}) | `{ts.get('status','OK')}` | {ofam.get('n_families_fail',0)}/{n_fam_tot} fam | {ofam.get('n_families_warn',0)}/{n_fam_tot} fam | {ofam.get('n_extreme_total',0)} ext "
        f"| {len(ts.get('comparisons',[]))} metrics (two-sided P5/P95 or upper-tail P90 gate) |"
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
    if any(x["tier"]=="WARN" for x in result.get("layout_findings",[])):
        lines += ["### Page, heading and figure diagnostics", ""]
        lines += _diagnostic_table([x for x in result["layout_findings"] if x["tier"] == "WARN"])
        lines += ["Additional descriptive measurements appear in the full diagnostic table below.", ""]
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

    if ev.get("top_surprising_sents"):
        lines.append(
            "### 2.6 Highest 2020–2023 Word-Bigram LM Surprisal Sentences (Zero-Blacklist Phrasing Audit)"
        )
        lines.append("")
        for ss in ev["top_surprising_sents"][:8]:
            bgs = (f" — odd pairs: `{', '.join(ss['odd_bigrams'])}`" if ss.get("odd_bigrams") else "")
            lines.append(f"- **[{_loc_badge(ss)}]** H2={ss['h2']} bits{bgs} — Search: `\"{ss['quote']}\"`")
        lines.append("")

    if ev.get("top_unseen_bigrams"):
        lines.append(
            f"**Implicit Novel 2-Word Compound Concepts (0% in {cov.get('baseline_n', 171)} 2020–2023 papers — unpack or explain on 1st use):** "
            + ", ".join(f"`{x['phrase']}` ({x['count']}x)" for x in ev["top_unseen_bigrams"][:14])
        )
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

    # 2.7 Post-lint rhythm flatness / over-sanitization & discourse diagnostics (advisory!)
    cmp_by_key = {c["key"]: c for c in ts.get("comparisons", [])}
    c_sl_std = cmp_by_key.get("sent_len_std")
    c_pw_std = cmp_by_key.get("para_words_std")
    c_long_s = cmp_by_key.get("long_sent_frac")
    c_latin = cmp_by_key.get("latin_abbr_sent_pct")
    c_without = cmp_by_key.get("without_sent_pct")
    c_because = cmp_by_key.get("because_open_pct")
    c_sp_frac = cmp_by_key.get("spelled_frac_per_1000w")

    flat_notes = []
    if c_sl_std and c_sl_std["percentile"] < 10.0:
        flat_notes.append(f"sentence-length std={c_sl_std['value']:.2f}w (P{c_sl_std['percentile']:.0f}, 2020–2023 P50={c_sl_std['p50']:.1f}w)")
    if c_pw_std and c_pw_std["percentile"] < 10.0:
        flat_notes.append(f"paragraph-length std={c_pw_std['value']:.1f}w (P{c_pw_std['percentile']:.0f}, 2020–2023 P50={c_pw_std['p50']:.1f}w)")
    if c_long_s and c_long_s["percentile"] < 10.0:
        flat_notes.append(f">35w analytical sentences={c_long_s['value']:.1f}% (P{c_long_s['percentile']:.0f}, 2020–2023 P50={c_long_s['p50']:.1f}%)")
    if c_latin and c_latin["value"] == 0.0:
        flat_notes.append(f"standard scholarly abbrs (e.g./i.e./etc./vs.)=0.0% (2020–2023 P50={c_latin['p50']:.1f}%)")
    if len(flat_notes) >= 2:
        lines.append("### 2.7 Post-Lint Rhythm Flatness / Over-Sanitization Check (Advisory)")
        lines.append("")
        lines.append(
            "- **Uniform/over-flattened cadence detected:** " + "; ".join(flat_notes) + ". "
            "Restore natural sentence-length variety (mix short punchy takeaways with occasional analytical 30-45w sentences and natural `e.g.`/`i.e.` usage) rather than chopping every sentence to ~18 words."
        )
        lines.append("")

    has_r4_loc = (
        (c_without and c_without["percentile"] >= 90.0 and ev.get("without_samples"))
        or (c_because and c_because["percentile"] >= 90.0 and ev.get("because_open_samples"))
        or (c_sp_frac and c_sp_frac["percentile"] >= 90.0 and ev.get("spelled_frac_sample"))
    )
    if has_r4_loc:
        lines.append("### 2.8 Repeated Negative Qualifiers, Formulaic `Because` Openers & Verbal Fractions (Advisory — Review Meaning, Do Not Swap Mechanically)")
        lines.append("")
        if c_without and c_without["percentile"] >= 90.0 and ev.get("without_samples"):
            lines.append(
                f"- **High `without <X>` qualifier rate ({c_without['value']:.2f}% of sents, P{c_without['percentile']:.0f}, 2020–2023 P50={c_without['p50']:.2f}%):** "
                "Check whether you are repeatedly restating the same limitation across sections:"
            )
            for item in ev["without_samples"][:6]:
                lines.append(f"  - [{_loc_badge(item)}] Search: `\"{item['quote']}\"`")
        if c_because and c_because["percentile"] >= 90.0 and ev.get("because_open_samples"):
            lines.append(
                f"- **High sentence-initial `Because ...` rate ({c_because['value']:.2f}% of sents, P{c_because['percentile']:.0f}, 2020–2023 P50={c_because['p50']:.2f}%):** "
                "Verify each causal claim strictly follows from its premise rather than overstating inferences:"
            )
            for item in ev["because_open_samples"][:6]:
                lines.append(f"  - [{_loc_badge(item)}] Search: `\"{item['quote']}\"`")
        if c_sp_frac and c_sp_frac["percentile"] >= 90.0 and ev.get("spelled_frac_sample"):
            lines.append(
                f"- **Spelled-out fractions/ratios ({c_sp_frac['value']:.2f}/1000w, P{c_sp_frac['percentile']:.0f}, 2020–2023 P50={c_sp_frac['p50']:.2f}):** "
                + ", ".join(f"`{w}` ({c}x)" for w, c in ev["spelled_frac_sample"][:10])
                + " — use plain percentages/numbers or qualitative trends rather than awkward verbal fractions to dodge digit counts."
            )
        lines.append("")

    if ev.get("core_term_variants") or ev.get("table_long_row_parens"):
        lines.append("### 2.9 Core-Concept Naming Consistency & Table Row-Label Qualifiers (Advisory)")
        lines.append("")
        if ev.get("core_term_variants"):
            lines.append("- **Paper-specific core nouns with >=4 distinct pre-modifiers** *(check whether any refer to the SAME component and should lock to one canonical name)*:")
            for cv in ev["core_term_variants"][:8]:
                lines.append(
                    f"  - **`{cv['head']}`** ({cv['unique_modifiers']} variants in {cv['total_modified']} modified uses): "
                    + ", ".join(f"`{v}`" for v in cv["variants"])
                )
        if ev.get("table_long_row_parens"):
            p90 = cmp_by_key.get("table_row_paren_max_words", {}).get("p90")
            baseline = f", 2020–2023 P90={p90:g}w" if p90 is not None else ""
            lines.append(f"- **Long parenthetical caveats inside table row labels / group headers (>=4 words{baseline})** *(move methodological caveats to caption or prose; short ablations like `(+skills)` are fine)*:")
            for lp in ev["table_long_row_parens"][:8]:
                lines.append(f"  - **{lp['table']} (p.{lp['page']}, {lp['paren_words']}w in parens):** `\"{lp['quote']}\"`")
        lines.append("")

    # =======================================================
    # LAYER 3: 8-Family Pure Two-Sided Distributional Fidelity Scorecard
    # =======================================================
    if ofam.get("families"):
        n_fam_tot = ofam.get("n_families_total", len(ofam["families"]))
        lines.append(f"## 3. Layer 3: {n_fam_tot}-Family 2020–2023 Distributional Fidelity (`{ts.get('slice','all')}`, n={cov.get('slice_n',0)})")
        lines.append("")
        gcal = ts.get("ref_meta", {}).get("orthogonal_gate_calibration", {})
        pr2 = gcal.get("pass_rate_le2_families_fail_pct", 85.0)
        cap = gcal["max_extreme_outliers"]
        bn = cov.get("baseline_n", gcal.get("n_papers", 171))
        lines.append(
            f"> 2020–2023 distributional fidelity. "
            f"**EXTREME** (`<=P2`/`>=P98` or outside 2020–2023 `[min, max]`), **FAIL** (`<P5`/`>P95`, or `>P90` when `P10=0`), **WARN** (`P5-P10`/`P90-P95`, or `>P75` through `P90` when `P10=0`). "
            f"**Joint writing gate: {'PASS' if ofam['joint_pass'] else 'FAIL'}**. "
            f"Failed families {ofam['n_families_fail']}/8 (limit 2), "
            f"EXTREME {ofam['n_extreme_total']} (limit {cap}, all active fidelity metrics). "
            f"Leave-one-out on the full corpus: {gcal['joint_pass_count']}/{bn} "
            f"({gcal['joint_pass_rate_pct']:.2f}%), compared with {pr2:.1f}% for families alone."
        )
        lines.append("")
        def boundaries(item, warning=False):
            row = cmp_by_key[item["key"]]
            if row["zero_inflated"]:
                return f"P75={row['p75']}, P90={row['p90']}"
            if warning:
                return f"P10={row['p10']}, P50={row['p50']}, P90={row['p90']}"
            return f"P5={row['p5']}, P50={row['p50']}, P95={row['p95']}"

        extremes = ofam.get("extreme_outliers", [])
        if extremes:
            lines.append(f"### 3.1 Extreme 2020–2023 Tail Outliers ({len(extremes)} metric(s) at `<=P2` or `>=P98` / outside 2020–2023 range)")
            lines.append("")
            for ex in extremes[:15]:
                tag = "EXTREME-LOW" if ex["side"] == "LOW" else "EXTREME-HIGH"
                lines.append(
                    f"- **`{tag}` (P{ex['percentile']:.0f})** {ex['label']}: **{ex['value']}** "
                    f"(2020–2023 min={ex['min']}, {boundaries(ex)}, max={ex['max']})"
                )
            lines.append("")

        lines.append(f"### 3.2 {n_fam_tot}-Family Orthogonal Scorecard")
        lines.append("")
        lines.append("| # | Orthogonal Family | Status | FAIL | WARN | Key Outlier(s) vs 2020–2023 P50 |")
        lines.append("|---:|---|---|---:|---:|---|")
        for idx, fm in enumerate(ofam["families"], start=1):
            if fm["status"] == "NA" or fm["n_present"] == 0:
                detail_str = "Not applicable (insufficient data)"
            else:
                shown = fm["failing"][:2] if fm["failing"] else fm.get("warning", [])[:2]
                top_f = "; ".join(
                    f"{x['label']}: **{x['value']}** ({x['side']} P{x['percentile']:.0f}, P50={x['p50']})"
                    for x in shown
                )
                detail_str = top_f or "Within reference thresholds"
            lines.append(f"| {idx} | **{fm['name']}** | **{fm['status']}** | {fm['n_fail']}/{fm['n_present']} | {fm['n_warn']}/{fm['n_present']} | {detail_str} |")
        lines.append("")
        for fm in ofam["families"]:
            if fm["status"] in ("FAIL", "WARN") or fm["failing"] or fm.get("warning"):
                lines.append(f"- **{fm['name']} (`{fm['status']}`):** {fm['fix_hint']}")
                for x in fm["failing"]:
                    ext_b = " [EXTREME]" if x.get("is_extreme") else ""
                    lines.append(
                        f"  - `[FAIL {x['side']}{ext_b}]` {x['label']}: **{x['value']}** "
                        f"(2020–2023 {boundaries(x)}; P{x['percentile']:.0f})"
                    )
                for x in fm.get("warning", []):
                    lines.append(
                        f"  - `[WARN {x['side']}]` {x['label']}: **{x['value']}** "
                        f"(2020–2023 {boundaries(x, warning=True)}; P{x['percentile']:.0f})"
                    )
        lines.append("")

        if ts.get("comparisons"):
            lines.append(f"<details><summary>Full 2020–2023 Metric Comparison Table ({len(ts['comparisons'])} Metrics)</summary>")
            lines.append("")
            lines.append("| Group | Metric | Paper | P5 | P10 | P50 | P75 | P90 | P95 | Ref n | Midrank | Side | Status |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for r in ts["comparisons"]:
                st_disp = f"{r['status']}*" if r.get("is_extreme") else r["status"]
                lines.append(
                    f"| `{r['group']}` | {r['label']} | {r['value']} | {r['p5']} | {r['p10']} | {r['p50']} | {r['p75']} | {r['p90']} | {r['p95']} | {r.get('ref_n','-')} | P{r['percentile']:.0f} | {r.get('side','-')} | {st_disp} |"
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

    if result.get("diagnostics"):
        lines += ["<details><summary>All diagnostics with reader rationale and evidence</summary>", ""]
        lines += _diagnostic_table(result["diagnostics"]) + ["</details>", ""]
    if result.get("semantic"):
        lines += _semantic_report(result["semantic"])
    return _clean_text("\n".join(lines))


def write_reports(result: dict[str, Any], out_md: Path, out_json: Path | None = None) -> None:
    clean = sanitize_for_json(result)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown_report(clean), encoding="utf-8")
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
