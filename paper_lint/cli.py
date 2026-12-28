"""Unified CLI entry point for paper-lint v1.2.0 (offline-first by default).

Aggregates:
  - figure_lint  (Pillar 1: 312-fig directional LOO style lint + anti-bypass + cross-fig consistency)
  - writing_lint (Pillar 2: 2020–2023 Oral/Spotlight pure two-sided distributional fidelity, word-bigram LM & 8-family scorecard)
  - zlab_lint    (Pillar 3: multi-file TeX/BibTeX/layout/typography + TeX<->PDF integrity)
  - llm_lint     (Optional `--llm` chunked, quote-verified semantic enhancer)

Exit codes:
  - Default mode: 0 on valid report generation; 2 on CLI/input/pillar execution errors.
  - `--strict` mode: 0 = PASS / PASS_WITH_WARNINGS; 1 = NEEDS_REVISION; 2 = INCOMPLETE / ERROR.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from .figure_lint import run_figlint_on_paper
from .llm_lint import run_llm_checks
from .pdf_parser import parse_paper_pdf
from .report import GUIDANCE, render_markdown_report, sanitize_for_json, write_reports
from .tex_utils import TexProject, load_tex_project
from .writing_lint import (
    compare_against_reference,
    evaluate_orthogonal_families,
    extract_text_metrics,
)
from .writing_lint.reference import add_corpus_metrics, joint_gate, load_baseline, pdf_digest
from .zlab_lint import run_zlab_checks

PKG_DATA_DIR = Path(__file__).resolve().parent / "data"
REPO_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ALL_PILLARS = ("figure", "writing", "zlab")


def resolve_inputs(
    target: Path,
    tex_arg: str | None,
    bib_arg: str | None,
) -> tuple[Path, Path | None, Path | None, str]:
    """Strictly resolve target PDF, TeX, and Bib inputs (never silently swallow missing explicit paths)."""
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")

    if tex_arg is not None:
        tex_p = Path(tex_arg)
        if not tex_p.is_file():
            raise FileNotFoundError(f"Explicit --tex file does not exist: {tex_arg}")
    else:
        tex_p = None

    if bib_arg is not None:
        bib_p = Path(bib_arg)
        if not bib_p.is_file():
            raise FileNotFoundError(f"Explicit --bib file does not exist: {bib_arg}")
    else:
        bib_p = None

    if target.is_dir():
        pdf = target / "main.pdf"
        if not pdf.is_file():
            if (target / "paper.pdf").is_file():
                pdf = target / "paper.pdf"
            else:
                # Exclude figures/ subdirs and pick unambiguous root manuscript PDF
                root_pdfs = sorted(p for p in target.glob("*.pdf") if p.is_file())
                if not root_pdfs:
                    raise FileNotFoundError(f"No compiled PDF found in {target}")
                if len(root_pdfs) > 1:
                    names = ", ".join(p.name for p in root_pdfs[:6])
                    raise ValueError(
                        f"Ambiguous directory {target}: multiple root PDFs found ({names}) and no main.pdf. "
                        "Pass the exact PDF path explicitly (e.g., paper-lint path/to/paper.pdf --tex path/to/main.tex)."
                    )
                pdf = root_pdfs[0]
        if tex_p is None:
            if (target / "main.tex").is_file():
                tex_p = target / "main.tex"
            else:
                for cand in sorted(target.glob("*.tex")):
                    if r"\begin{document}" in cand.read_text(encoding="utf-8", errors="ignore"):
                        tex_p = cand
                        break
        name = target.name
    else:
        pdf = target
        if tex_p is None and target.with_suffix(".tex").is_file():
            tex_p = target.with_suffix(".tex")
        name = target.stem

    return pdf, tex_p, bib_p, name


def compute_verdict(
    parsed: Any,
    coverage: dict[str, Any],
    zlab_res: dict[str, Any],
    fig_res: dict[str, Any],
    ts_block: dict[str, Any],
    llm_res: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute an explicit, transparent, LOO-calibrated overall verdict and blocker list."""
    blockers: list[str] = []
    warnings_list: list[str] = []

    # 1. Execution & integrity blockers
    if coverage["pillars_error"]:
        blockers.append(f"Pillar execution error: {', '.join(coverage['pillars_error'])}")
        if ts_block.get("error"):
            blockers.append(ts_block["error"])
    if not parsed.parse_integrity_ok:
        for e in parsed.parse_integrity_errors:
            blockers.append(f"Parse integrity failure: {e}")

    z_findings = zlab_res.get("findings", []) if zlab_res else []
    integrity_fails = [f for f in z_findings if f["rule"].startswith("IN.") and f["severity"] == "FAIL"]
    for inf in integrity_fails:
        blockers.append(f"[{inf['rule']}] {inf['message']}")

    # Degenerate prose / anti-gaming integrity guards (duplicate paragraphs, extreme boilerplate collapse, invalid cites)
    deg_flags = ts_block.get("evidence", {}).get("degenerate_prose_flags", []) if ts_block else []
    for df in deg_flags:
        if df.get("severity") == "FAIL":
            blockers.append(f"[{df['rule']}] {df['message']}")
        else:
            warnings_list.append(f"[{df['rule']}] {df['message']}")

    if blockers:
        return {
            "status": "INCOMPLETE",
            "exit_code_strict": 2,
            "blockers": blockers,
            "warnings": warnings_list,
            "caveat": "Fix integrity/execution errors before trusting any stylistic scores.",
        }

    # 2. Layer 1 hard deterministic blockers (zlab FAILs + main-body figure FAIL/MISSING/RASTER/ERROR)
    z_fails = [f for f in z_findings if f["severity"] == "FAIL"]
    if z_fails:
        rules_str = ", ".join(sorted({f["rule"] for f in z_fails}))
        blockers.append(f"Layer 1a (`zlab_lint`): {len(z_fails)} deterministic FAIL(s) ({rules_str}).")

    fig_counts = fig_res.get("counts", {}) if fig_res else {}
    if fig_counts.get("main_fail", 0) > 0:
        bad_names = [
            f"{fg['rel_path']} ({fg['status']})"
            for fg in fig_res.get("figures", [])
            if fg.get("zone") == "main" and fg.get("status") in ("FAIL", "RASTER_ONLY", "MISSING", "ERROR")
        ]
        blockers.append(f"Layer 1b (`figure_lint`): {fig_counts['main_fail']} main-body figure FAIL(s): {', '.join(bad_names[:5])}.")

    # 3. Layer 3 Orthogonal Family Pass Gate (pure two-sided [P5,P95] distributional fidelity, zero wordlists)
    fam_eval = ts_block.get("orthogonal_families", {})
    n_fam_fail = fam_eval.get("n_families_fail", 0)
    n_fam_tot = fam_eval.get("n_families_total", 8)
    if ts_block.get("enabled") and fam_eval.get("extreme_limit_exceeded"):
        blockers.append(
            f"Layer 3 EXTREME count {fam_eval['n_extreme_total']} exceeds the limit of "
            f"{fam_eval['max_extreme_outliers']} across all active fidelity metrics "
            f"(slice {ts_block['slice']}, {n_fam_fail}/{n_fam_tot} families failed)."
        )
    if ts_block.get("enabled") and n_fam_fail >= 3:
        bad_fams = [f["name"] for f in fam_eval.get("families", []) if f["status"] == "FAIL"]
        blockers.append(
            f"Layer 3 ({n_fam_tot}-Family Distributional Fidelity): {n_fam_fail}/{n_fam_tot} orthogonal families outside 2020–2023 thresholds "
            f"(gate allows <=2): {', '.join(bad_fams)}."
        )
    elif ts_block.get("enabled") and n_fam_fail > 0:
        bad_fams = [f["name"] for f in fam_eval.get("families", []) if f["status"] == "FAIL"]
        warnings_list.append(f"{n_fam_fail}/{n_fam_tot} writing families outside 2020–2023 thresholds: {', '.join(bad_fams)}.")

    if coverage["source_mode"] == "pdf_only":
        warnings_list.append("PDF-only run: LaTeX source, BibTeX, and single-figure vector checks were NOT run.")
    if coverage["pillars_skipped"]:
        warnings_list.append(f"Partial run: skipped pillar(s): {', '.join(coverage['pillars_skipped'])}.")
    for rw in (fig_res.get("pdf_reconciliation_warnings", []) if fig_res else []):
        warnings_list.append(f"Figure coverage: {rw}")
    if fig_counts.get("main_warn", 0) > 0:
        warnings_list.append(f"{fig_counts['main_warn']} main-body figure(s) have style/abbreviation warnings.")
    if zlab_res.get("summary", {}).get("WARN", 0) > 0:
        warnings_list.append(f"{zlab_res['summary']['WARN']} Layer 1a layout/format warning(s).")
    if llm_res and llm_res.get("enabled"):
        if llm_res.get("status") == "ERROR":
            warnings_list.append(f"Optional --llm failed: {llm_res.get('error', 'batch errors')}")
        elif llm_res.get("status") == "PARTIAL":
            warnings_list.append(
                f"Optional --llm partial coverage: only {llm_res.get('batches_ok', 0)}/{llm_res.get('batches_total', 0)} batches succeeded "
                f"({llm_res.get('coverage', {}).get('audited_coverage_pct', 0):.0f}% audited)."
            )
        if llm_res.get("status") in ("OK", "PARTIAL"):
            llm_fails = [f for f in llm_res.get("findings", []) if f.get("severity") == "FAIL"]
            if llm_fails:
                warnings_list.append(f"Optional --llm flagged {len(llm_fails)} semantic FAIL(s) to inspect.")

    if blockers:
        status = "NEEDS_REVISION"
        rc = 1
    elif warnings_list:
        status = "PASS_WITH_WARNINGS"
        rc = 0
    else:
        status = "PASS"
        rc = 0

    return {
        "status": status,
        "exit_code_strict": rc,
        "blockers": blockers,
        "warnings": warnings_list,
        "caveat": (
            "Offline deterministic mode verifies formatting, typography, figure style, and statistical prose naturalness. "
            "Deep narrative logic and claim-evidence alignment still require `--llm` or human review."
        ),
    }


def compute_diff_against_prev(cur: dict[str, Any], prev_path: Path) -> dict[str, Any] | None:
    """Compute a clean iteration delta against a previous paper-lint JSON output."""
    if not prev_path or not prev_path.is_file():
        return None
    prev = json.loads(prev_path.read_text(encoding="utf-8", errors="ignore"))
    cur_zl = cur.get("zlab", {}).get("summary", {})
    prv_zl = prev.get("zlab", {}).get("summary", {})
    cur_ev = cur.get("text_stats", {}).get("evidence", {})
    prv_ev = prev.get("text_stats", {}).get("evidence", {})
    cur_fams = {f["id"]: f["status"] for f in cur.get("text_stats", {}).get("orthogonal_families", {}).get("families", [])}
    prv_fams = {f["id"]: f["status"] for f in prev.get("text_stats", {}).get("orthogonal_families", {}).get("families", [])}

    rank = {"PASS": 0, "NA": 0, "WARN": 1, "FAIL": 2}
    improved_fams, regressed_fams = [], []
    for fid, cst in cur_fams.items():
        if fid in prv_fams:
            pst = prv_fams[fid]
            if rank.get(cst, 0) < rank.get(pst, 0):
                improved_fams.append(f"{fid} ({pst}->{cst})")
            elif rank.get(cst, 0) > rank.get(pst, 0):
                regressed_fams.append(f"{fid} ({pst}->{cst})")

    return {
        "prev_file": str(prev_path),
        "prev_verdict": prev.get("verdict", {}).get("status", "UNKNOWN"),
        "cur_verdict": cur.get("verdict", {}).get("status", "UNKNOWN"),
        "zlab_fail_delta": cur_zl.get("FAIL", 0) - prv_zl.get("FAIL", 0),
        "zlab_warn_delta": cur_zl.get("WARN", 0) - prv_zl.get("WARN", 0),
        "hotspot_sents_delta": cur_ev.get("n_sentence_hotspots_total", len(cur_ev.get("sentence_hotspots", []))) - prv_ev.get("n_sentence_hotspots_total", len(prv_ev.get("sentence_hotspots", []))),
        "families_fail_delta": cur.get("text_stats", {}).get("orthogonal_families", {}).get("n_families_fail", 0) - prev.get("text_stats", {}).get("orthogonal_families", {}).get("n_families_fail", 0),
        "improved_families": improved_fams,
        "regressed_families": regressed_fams,
    }


def lint_paper(
    target: str | Path,
    tex: str | None = None,
    bib: str | None = None,
    ref_slice: str = "all",
    name_override: str | None = None,
    pillars: set[str] | None = None,
    enable_llm: bool = False,
    llm_models: list[str] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    skip_figlint: bool = False,
    prev_json: str | None = None,
    semantic: bool = False,
) -> dict[str, Any]:
    active = set(pillars) if pillars is not None else set(ALL_PILLARS)
    if skip_figlint:
        active.discard("figure")
    if not active and not enable_llm:
        raise ValueError("No pillars enabled (empty check set). Remove conflicting --only / --no-figlint flags.")

    pdf_path, tex_path, bib_path, auto_name = resolve_inputs(Path(target), tex, bib)
    paper_name = name_override or auto_name

    tex_proj: TexProject | None = load_tex_project(tex_path, explicit_bib=bib_path, pdf_path=pdf_path) if tex_path else None
    parsed = parse_paper_pdf(pdf_path, tex_proj=tex_proj)

    pillars_ran: list[str] = []
    pillars_skipped: list[str] = [p for p in ALL_PILLARS if p not in active]
    pillars_error: list[str] = []

    ref_stats = None
    # Pillar 2: writing_lint
    ts_block: dict[str, Any] = {
        "enabled": "writing" in active,
        "status": "SKIPPED",
        "slice": ref_slice,
        "slice_n": 0,
        "ref_meta": {},
        "metrics": {},
        "comparisons": [],
        "orthogonal_families": {},
        "slice_comparisons": {},
        "evidence": {},
    }
    if "writing" in active:
        try:
            directory = PKG_DATA_DIR if PKG_DATA_DIR.is_dir() else REPO_DATA_DIR
            ref_stats, ref_vocab, ref_bigrams, lm = load_baseline(directory)
            if not ref_stats.get(ref_slice):
                raise ValueError(f"Missing or empty baseline slice: {ref_slice}")
        except ValueError as error:
            ts_block.update(status="ERROR", error=str(error))
            pillars_error.append("writing")
        if not parsed.parse_integrity_ok:
            if not ts_block.get("error"):
                ts_block.update(status="INVALID_PARSE", error="; ".join(parsed.parse_integrity_errors))
                pillars_error.append("writing")
        elif not ts_block.get("error"):
            ts_raw = extract_text_metrics(parsed, tex_proj=tex_proj)
            add_corpus_metrics(ts_raw["metrics"], ts_raw["evidence"], ref_vocab, ref_bigrams,
                               lm, pdf_digest(pdf_path))

            # Attach exact file.tex:line source locators to Layer 2 hotspots when TeX is available
            if tex_proj:
                for key_list in (
                    "sentence_hotspots", "defensive_prose_samples", "high_entropy_paras",
                    "para_open_dump_samples", "caption_hotspots", "table_echo_sentences",
                    "comma_pivot_samples", "without_samples", "because_open_samples",
                    "top_surprising_sents",
                ):
                    for item in ts_raw["evidence"].get(key_list, []):
                        q = item.get("quote", "")
                        if q:
                            sl, conf = tex_proj.locate_quote(q)
                            if sl:
                                item["source_loc"] = sl
                                item["source_conf"] = conf

            # Remove bulky internal frequency maps uniformly (for both MD+JSON and JSON-only modes!)
            ts_raw["evidence"].pop("lower_word_counts", None)
            ts_raw["evidence"].pop("content_bigram_counts", None)
            ts_raw["evidence"].pop("core_noun_mod_counts", None)
            ts_raw["evidence"].pop("core_noun_tf", None)
            ts_raw["evidence"].pop("lm_sent_records", None)

            comparisons = compare_against_reference(ts_raw["metrics"], ref_stats, group_key=ref_slice)
            ortho_fams = evaluate_orthogonal_families(comparisons)
            ortho_fams.update(joint_gate(ortho_fams, ref_stats))
            sub_comparisons = {}
            for sk in ("all", "ml_nlp", "systems_bench", "acl_award", "ml_oral_spotlight", "usenix_systems"):
                if sk in ref_stats:
                    sub_comparisons[sk] = compare_against_reference(ts_raw["metrics"], ref_stats, group_key=sk)

            ts_block.update({
                "status": "OK",
                "slice_n": ref_stats.get("meta", {}).get("slice_counts", {}).get(ref_slice, 0),
                "ref_meta": ref_stats.get("meta", {}),
                "metrics": ts_raw["metrics"],
                "comparisons": comparisons,
                "orthogonal_families": ortho_fams,
                "slice_comparisons": sub_comparisons,
                "evidence": ts_raw["evidence"],
            })
            if comparisons:
                pillars_ran.append("writing")
            else:
                ts_block.update(status="ERROR", error=f"No comparable writing metrics for {ref_slice}")
                pillars_error.append("writing")

    # Pillar 3: zlab_lint
    if "zlab" in active:
        zlab_res = run_zlab_checks(parsed, tex_path=tex_path, bib_path=bib_path, tex_proj=tex_proj)
        pillars_ran.append("zlab")
    else:
        zlab_res = {"status": "SKIPPED", "tex_files_checked": 0, "bib_files_checked": 0, "summary": {"FAIL": 0, "WARN": 0, "INFO": 0, "total": 0}, "findings": []}

    # Pillar 1: figure_lint
    if "figure" in active:
        fig_res = run_figlint_on_paper(tex_path, pdf_path, is_two_col=parsed.is_two_col, tex_proj=tex_proj, parsed=parsed)
        if fig_res.get("status") == "ERROR":
            pillars_error.append("figure")
        else:
            pillars_ran.append("figure")
    else:
        fig_res = {
            "status": "SKIPPED",
            "n_figures_checked": 0,
            "counts": {"total": 0, "main_total": 0, "main_fail": 0, "main_warn": 0, "main_pass": 0, "missing": 0, "error": 0, "appendix": 0, "pdf_main_captions": 0},
            "figures": [],
            "consistency_flags": [],
            "pdf_reconciliation_warnings": [],
        }

    layout = []
    if parsed.parse_integrity_ok and active.intersection({"zlab", "figure"}) and "writing" not in pillars_error:
        from .layout import layout_findings
        refs = ref_stats or load_baseline(PKG_DATA_DIR)[0]
        words = ts_block["metrics"].get("main_words") or extract_text_metrics(parsed)["metrics"]["main_words"]
        layout = layout_findings(parsed, words, refs["layout"], active, tex_proj)

    semantic_result = None
    if semantic:
        try:
            from .semantic_lint import run
            semantic_result = run(parsed, ref_slice)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
            semantic_result = {"status": "UNAVAILABLE", "error": (
                "Optional diagnostics unavailable. Run pip install 'paper-lint[semantic]' "
                "and install en_core_web_sm and the cached SciBERT files described in README. "
                f"({exc})"
            )}

    # Optional LLM semantic enhancer
    llm_res = None
    if enable_llm:
        llm_res = run_llm_checks(parsed, models=llm_models, api_key=api_key, base_url=base_url)

    coverage = {
        "source_mode": "full_project" if tex_proj else "pdf_only",
        "pillars_requested": sorted(active) + (["llm"] if enable_llm else []),
        "pillars_ran": pillars_ran + (["llm"] if (llm_res and llm_res.get("status") != "ERROR") else []),
        "pillars_skipped": pillars_skipped,
        "pillars_error": pillars_error + (["llm"] if (llm_res and llm_res.get("status") == "ERROR") else []),
        "parse_integrity_ok": parsed.parse_integrity_ok,
        "parse_integrity_errors": parsed.parse_integrity_errors,
        "tex_files_checked": len(tex_proj.source_files) if tex_proj else 0,
        "bib_files_checked": zlab_res.get("bib_files_checked", 0),
        "baseline_n": ts_block.get("ref_meta", {}).get("parsed_valid", 0),
        "slice": ref_slice,
        "slice_n": ts_block.get("slice_n", 0),
        "baseline_sha256": ts_block.get("ref_meta", {}).get("sha256_prefix", ""),
    }

    verdict = compute_verdict(parsed, coverage, zlab_res, fig_res, ts_block, llm_res)

    if any(f["tier"]=="WARN" for f in layout):
        verdict["warnings"].append("Review localized layout and figure warnings.")
        if verdict["status"] == "PASS":
            verdict["status"] = "PASS_WITH_WARNINGS"
    result = {
        "guidance": GUIDANCE,
        "semantic": semantic_result,
        "layout_findings": layout,
        "version": "1.2.0",
        "verdict": verdict,
        "coverage": coverage,
        "paper": {
            "name": paper_name,
            "pdf_path": str(pdf_path),
            "tex_path": str(tex_path) if tex_path else None,
            "bib_paths": [str(b) for b in tex_proj.bib_paths] if tex_proj else ([str(bib_path)] if bib_path else []),
            "n_pages": parsed.n_pages,
            "main_body_pages": parsed.main_body_pages,
            "main_core_end_page": parsed.main_core_end_page,
            "is_two_col": parsed.is_two_col,
            "body_size": parsed.body_size,
            "citation_style": parsed.citation_style,
            "n_references": parsed.n_references,
            "parse_warnings": parsed.parse_warnings,
        },
        "pillars_enabled": sorted(active),
        "figlint": fig_res,
        "zlab": zlab_res,
        "text_stats": ts_block,
        "llm": llm_res,
    }
    from .diagnostics import annotate
    annotate(result, parsed)
    if prev_json:
        result["diff_prev"] = compute_diff_against_prev(result, Path(prev_json))
    return sanitize_for_json(result)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="paper-lint",
        description="Offline-first academic paper linter v1.2.0: figure_lint + writing_lint (2020–2023 Orals) + zlab_lint + optional --llm.",
    )
    ap.add_argument("--version", action="version", version="%(prog)s 1.2.0")
    ap.add_argument("--semantic", action="store_true", help="Optional local spaCy/SciBERT diagnostics")
    ap.add_argument("target", help="Paper directory (containing main.pdf/main.tex) or compiled PDF path")
    ap.add_argument("--name", help="Display name for the paper in reports")
    ap.add_argument("--tex", help="Explicit path to root .tex file")
    ap.add_argument("--bib", help="Explicit path to .bib file")
    ap.add_argument("--only", help="Comma-separated subset of offline pillars: figure,writing,zlab")
    ap.add_argument(
        "--slice",
        default="all",
        choices=["all", "ml_nlp", "systems_bench", "acl_award", "ml_oral_spotlight", "usenix_systems"],
        help="2020–2023 reference subgroup for primary percentile comparison (default: all)",
    )
    ap.add_argument("--out", help="Write Markdown diagnostic report to this path")
    ap.add_argument("--json", dest="out_json", help="Write strict JSON report to this path")
    ap.add_argument("--compare-prev", dest="prev_json", help="Compare against a previous paper-lint JSON report to show iteration delta")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on NEEDS_REVISION and 2 on INCOMPLETE/ERROR (for CI/agent gates)")
    ap.add_argument("--no-figlint", action="store_true", help="Skip figure_lint checks")
    ap.add_argument("--llm", action="store_true", help="Enable optional semantic LLM checks (off by default)")
    ap.add_argument("--models", help="Comma-separated model IDs for --llm")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL for --llm")
    ap.add_argument("--api-key", help="API key for --llm")
    args = ap.parse_args(argv)

    pillars = None
    if args.only:
        pillars = {p.strip().lower() for p in args.only.split(",") if p.strip()}
        invalid = pillars - set(ALL_PILLARS)
        if invalid:
            ap.error(f"Unknown pillar(s) in --only: {sorted(invalid)}. Choose from {ALL_PILLARS}.")

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        res = lint_paper(
            args.target,
            tex=args.tex,
            bib=args.bib,
            ref_slice=args.slice,
            name_override=args.name,
            pillars=pillars,
            enable_llm=args.llm,
            semantic=args.semantic,
            llm_models=models,
            api_key=args.api_key,
            base_url=args.base_url,
            skip_figlint=args.no_figlint,
            prev_json=args.prev_json,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[paper-lint ERROR] {e}", file=sys.stderr)
        return 2

    if (res.get("semantic") or {}).get("error"):
        print(res["semantic"]["error"], file=sys.stderr)
    if res["text_stats"].get("status") == "ERROR":
        print(res["text_stats"]["error"], file=sys.stderr)
    if args.out or args.out_json:
        if args.out:
            write_reports(res, Path(args.out), Path(args.out_json) if args.out_json else None)
            print(f"Wrote Markdown report: {args.out}")
            if args.out_json:
                print(f"Wrote JSON report:     {args.out_json}")
        elif args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            print(f"Wrote JSON report:     {args.out_json}")
    else:
        print(render_markdown_report(res))

    v_st = res["verdict"]["status"]
    fc = res["figlint"].get("counts", {})
    zl = res["zlab"]["summary"]
    ev = res["text_stats"].get("evidence", {})
    n_hot_s = ev.get("n_sentence_hotspots_total", len(ev.get("sentence_hotspots", [])))
    n_hot_ct = len(ev.get("caption_hotspots", [])) + len(ev.get("table_hotspots", []))
    ofam = res["text_stats"].get("orthogonal_families", {})
    print(
        f"\n[paper-lint {v_st}: {res['paper']['name']}] "
        f"mode={res['coverage']['source_mode']} | "
        f"L1: main_fig={fc.get('main_fail',0)}F/{fc.get('main_warn',0)}W(of {fc.get('main_total',0)}) zlab={zl['FAIL']}F/{zl['WARN']}W | "
        f"L2: {n_hot_s} hotspot sents, {n_hot_ct} caps/tabs | "
        f"L3({args.slice}, n={res['coverage']['slice_n']}): {ofam.get('n_families_fail',0)}/{ofam.get('n_families_total',8)} families FAIL (extreme={ofam.get('n_extreme_total',0)}/{ofam.get('max_extreme_outliers','-')})",
        file=sys.stderr,
    )
    if args.strict:
        return int(res["verdict"]["exit_code_strict"])
    return 2 if v_st == "INCOMPLETE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
