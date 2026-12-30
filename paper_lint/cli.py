"""Offline-first paper checks and command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .checks import collect, summary
from .corpus import ML, NLP, VENUES
from .figure_lint import run_figlint_on_paper
from .llm_lint import run_llm_checks
from .pdf_parser import parse_paper_pdf
from .report import GUIDANCE, render_markdown_report, sanitize_for_json, write_reports
from .tex_utils import TexProject, check_tex_pdf_consistency, load_tex_project
from .writing_lint import (
    compare_against_reference,
    extract_text_metrics,
)
from .writing_lint.reference import (
    add_corpus_metrics,
    load_baseline,
    pdf_digest,
)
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


def compute_diff_against_prev(cur, path):
    prev = json.loads(path.read_text())
    old = prev.get("summary")
    now = cur["summary"]
    metrics = prev.get("raw_metrics", prev.get("text_stats", {}).get("metrics", {}))
    return {
        "counts": {k: now[k] - old[k] for k in now} if old else {},
        "metrics": {
            k: v - metrics[k]
            for k, v in cur["raw_metrics"].items()
            if isinstance(v, (float, int)) and isinstance(metrics.get(k), (float, int)) and v != metrics[k]
        },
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
    page_limit: int | None = None,
    venue: str | None = None,
    llm_supplement: bool = False,
) -> dict[str, Any]:
    active = set(pillars) if pillars is not None else set(ALL_PILLARS)
    if skip_figlint:
        active.discard("figure")
    if not active and not enable_llm:
        raise ValueError(
            "No pillars enabled (empty check set). Remove conflicting --only / --no-figlint flags."
        )

    pdf_path, tex_path, bib_path, auto_name = resolve_inputs(Path(target), tex, bib)
    paper_name = name_override or auto_name

    tex_proj: TexProject | None = (
        load_tex_project(tex_path, explicit_bib=bib_path, pdf_path=pdf_path) if tex_path else None
    )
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
            add_corpus_metrics(
                ts_raw["metrics"], ts_raw["evidence"], ref_vocab, ref_bigrams, lm, pdf_digest(pdf_path)
            )

            # Attach exact file.tex:line source locators to passages when TeX is available
            if tex_proj:
                for key_list in (
                    "sentence_hotspots",
                    "defensive_prose_samples",
                    "high_entropy_paras",
                    "para_open_dump_samples",
                    "caption_hotspots",
                    "table_echo_sentences",
                    "comma_pivot_samples",
                    "without_samples",
                    "because_open_samples",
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
            ts_block.update(
                {
                    "status": "OK",
                    "slice_n": ref_stats.get("meta", {}).get("slice_counts", {}).get(ref_slice, 0),
                    "ref_meta": ref_stats.get("meta", {}),
                    "metrics": ts_raw["metrics"],
                    "comparisons": comparisons,
                    "evidence": ts_raw["evidence"],
                }
            )
            if comparisons:
                pillars_ran.append("writing")
            else:
                ts_block.update(status="ERROR", error=f"No comparable writing metrics for {ref_slice}")
                pillars_error.append("writing")

    # Pillar 3: zlab_lint
    if "zlab" in active:
        zlab_res = run_zlab_checks(parsed, tex_path=tex_path, bib_path=bib_path, tex_proj=tex_proj,
                                   page_limit=page_limit)
        pillars_ran.append("zlab")
    else:
        zlab_res = {
            "status": "SKIPPED",
            "tex_files_checked": 0,
            "bib_files_checked": 0,
            "summary": {"FAIL": 0, "WARN": 0, "INFO": 0, "total": 0},
            "findings": [],
        }

    # Pillar 1: figure_lint
    if "figure" in active:
        fig_res = run_figlint_on_paper(
            tex_path, pdf_path, is_two_col=parsed.is_two_col, tex_proj=tex_proj, parsed=parsed
        )
        if fig_res.get("status") == "ERROR":
            pillars_error.append("figure")
        else:
            pillars_ran.append("figure")
    else:
        fig_res = {
            "status": "SKIPPED",
            "n_figures_checked": 0,
            "counts": {
                "total": 0,
                "main_total": 0,
                "missing": 0,
                "error": 0,
                "appendix": 0,
                "pdf_main_captions": 0,
            },
            "figures": [],
            "consistency_flags": [],
            "pdf_reconciliation_warnings": [],
        }

    layout = []
    if (
        parsed.parse_integrity_ok
        and active.intersection({"zlab", "figure"})
        and "writing" not in pillars_error
    ):
        from .layout import layout_findings

        ref_stats = ref_stats or load_baseline(PKG_DATA_DIR)[0]
        words = ts_block["metrics"].get("main_words") or extract_text_metrics(parsed)["metrics"]["main_words"]
        layout = layout_findings(parsed, words, ref_stats["layout"], active, tex_proj)

    semantic_result = None
    if parsed.parse_integrity_ok and ref_stats:
        from .semantic_lint import read_reference, run

        refs = read_reference(ref_slice, ref_stats["meta"]["slice_counts"][ref_slice])
        try:
            semantic_result = run(parsed, ref_slice, refs)
            pillars_ran.append("semantic")
        except (ImportError, OSError) as exc:
            pillars_error.append("semantic")
            semantic_result = {
                "status": "UNAVAILABLE",
                "error": (
                    "Required spaCy English pipeline unavailable. Reinstall paper-lint with its "
                    "dependencies or run python -m spacy download en_core_web_sm "
                    f"to restore the model ({exc})."
                ),
            }

    # Optional LLM semantic enhancer
    llm_res = None
    if enable_llm:
        llm_res = run_llm_checks(parsed, models=llm_models, api_key=api_key, base_url=base_url, supplement=llm_supplement)

    coverage = {
        "source_mode": "full_project" if tex_proj else "pdf_only",
        "pillars_requested": sorted(active) + ["semantic"] + (["llm"] if enable_llm else []),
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

    errors = list(parsed.parse_integrity_errors)
    if tex_proj:
        integrity = (zlab_res["findings"] if "zlab" in active
                     else check_tex_pdf_consistency(tex_proj, parsed, pdf_path))
        errors.extend(x["message"] for x in integrity if x["rule"] in {
            "IN.stale_pdf", "IN.unresolved_input", "IN.input_cycle", "IN.tex_pdf_mismatch",
        })
    if page_limit is not None and parsed.main_core_end_page > page_limit:
        zlab_res["findings"].append(dict(
            rule="IN.page_limit", category="Layout", severity="FAIL", confirmed=True,
            location=f"p.{parsed.main_core_end_page}",
            message=f"Main text reaches page {parsed.main_core_end_page}, limit {page_limit}.",
        ))
    if ts_block.get("error") and ts_block["status"] == "ERROR":
        errors.append(ts_block["error"])
    if fig_res.get("error"):
        errors.append(fig_res["error"])
    if ref_stats:
        coverage.update(
            slice_n=ref_stats["meta"]["slice_counts"][ref_slice], baseline_n=ref_stats["meta"]["parsed_valid"]
        )
    coverage["notes"] = list(fig_res.get("pdf_reconciliation_warnings", []))
    if semantic_result and semantic_result.get("error"):
        errors.append(semantic_result["error"])
    if semantic_result and semantic_result["status"] == "OK":
        ts_block["metrics"].update({x["key"]: x["value"] for x in semantic_result["comparisons"]})
    if llm_res and llm_res["status"] != "OK":
        errors.append(llm_res.get("error", "Partial LLM coverage"))
    result = {
        "guidance": GUIDANCE,
        "semantic": semantic_result,
        "layout_findings": layout,
        "version": __version__,
        "raw_metrics": dict(ts_block["metrics"]),
        "coverage": coverage,
        "paper": {
            "name": paper_name,
            "sha256": pdf_digest(pdf_path),
            "pdf_path": str(pdf_path),
            "tex_path": str(tex_path) if tex_path else None,
            "bib_paths": [str(b) for b in tex_proj.bib_paths]
            if tex_proj
            else ([str(bib_path)] if bib_path else []),
            "n_pages": parsed.n_pages,
            "main_body_pages": parsed.main_body_pages,
            "main_core_end_page": parsed.main_core_end_page,
            "is_two_col": parsed.is_two_col,
            "body_size": parsed.body_size,
            "citation_style": parsed.citation_style,
            "n_references": parsed.n_references,
            "parse_warnings": parsed.parse_warnings,
        },
        "pillars_enabled": sorted(active) + ["semantic"],
        "figlint": fig_res,
        "zlab": zlab_res,
        "text_stats": ts_block,
        "llm": llm_res,
    }
    result["checks"] = collect(result, parsed, ref_stats, venue, tex_proj) if not errors else []
    result["summary"] = summary(result["checks"])
    result["errors"] = errors
    ts_block.pop("ref_meta")
    ts_block.pop("metrics")
    if prev_json:
        result["diff_prev"] = compute_diff_against_prev(result, Path(prev_json))
    return sanitize_for_json(result)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="paper-lint",
        description="Offline writing, figure and layout checks for ML and NLP papers.",
    )
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__)
    ap.add_argument("--all", action="store_true", help="Compatibility flag. All checks are always visible.")
    ap.add_argument("--page-limit", type=int, help="Enforce the specified last page of main text")
    ap.add_argument("--venue", choices=ML + NLP, help="Compare printed type with this venue")
    ap.add_argument("--semantic", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("target", help="Paper directory (containing main.pdf/main.tex) or compiled PDF path")
    ap.add_argument("--name", help="Display name for the paper in reports")
    ap.add_argument("--tex", help="Explicit path to root .tex file")
    ap.add_argument("--bib", help="Explicit path to .bib file")
    ap.add_argument("--only", help="Choose figure,writing,zlab checks. Local spaCy checks always run.")
    ap.add_argument(
        "--slice", "--domain",
        default="all",
        choices=(*VENUES, "ai_ml"),
        help="2020–2023 reference subgroup for primary percentile comparison (default: all)",
    )
    ap.add_argument("--out", help="Write Markdown diagnostic report to this path")
    ap.add_argument("--json", dest="out_json", help="Write strict JSON report to this path")
    ap.add_argument(
        "--compare-prev",
        dest="prev_json",
        help="Compare against a previous paper-lint JSON report to show iteration delta",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 only on confirmed defects. Invalid inputs exit 2.",
    )
    ap.add_argument("--no-figlint", action="store_true", help="Skip figure_lint checks")
    ap.add_argument("--llm", action="store_true", help="Enable optional semantic LLM checks (off by default)")
    ap.add_argument("--llm-supplement", action="store_true", help="Include bounded post-conclusion and appendix evidence with --llm")
    ap.add_argument("--models", help="Comma-separated model IDs for --llm")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL for --llm")
    ap.add_argument("--api-key", help="API key for --llm")
    args = ap.parse_args(argv)
    if args.llm_supplement and not args.llm:
        ap.error("--llm-supplement requires --llm")
    if args.page_limit is not None and args.page_limit < 1:
        ap.error("--page-limit must be positive")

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
            ref_slice="all" if args.slice == "ai_ml" else args.slice,
            name_override=args.name,
            pillars=pillars,
            enable_llm=args.llm,
            llm_supplement=args.llm_supplement,
            page_limit=args.page_limit,
            venue=args.venue,
            llm_models=models,
            api_key=args.api_key,
            base_url=args.base_url,
            skip_figlint=args.no_figlint,
            prev_json=args.prev_json,
        )
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as e:
        path = Path(args.target)
        res = {
            "guidance": GUIDANCE,
            "summary": summary([]), "errors": [str(e)],
            "checks": [],
            "raw_metrics": {},
            "paper": {"name": path.name, "sha256": pdf_digest(path) if path.is_file() else "unavailable"},
            "coverage": {"slice": args.slice, "slice_n": 0, "source_mode": "incomplete"},
            "text_stats": {"error": str(e)},
        }

    if args.out or args.out_json:
        if args.out:
            write_reports(res, Path(args.out), Path(args.out_json) if args.out_json else None, args.all)
            print(f"Wrote Markdown report: {args.out}")
            if args.out_json:
                print(f"Wrote JSON report:     {args.out_json}")
        elif args.out_json:
            jp = Path(args.out_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            print(f"Wrote JSON report:     {args.out_json}")
    else:
        print(render_markdown_report(res, args.all))

    if res["errors"]:
        for error in res["errors"]:
            print(f"[paper-lint] {error}", file=sys.stderr)
        return 2
    counts = res["summary"]
    print(f"[paper-lint] {counts['high']} High Priority · {counts['mid']} Mid Priority · "
          f"{counts['good']} Good", file=sys.stderr)
    return int(args.strict and any(x["blocks_gate"] for x in res["checks"]))


if __name__ == "__main__":
    raise SystemExit(main())
