#!/usr/bin/env python3
"""Comprehensive unit & end-to-end regression tests for paper-lint v1.0.0."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.diagnostics import TIGHT
from paper_lint.figure_lint.checker import check_cross_figure_consistency, _infer_figure_type_from_geometry, extract_tex_figures
from paper_lint.pdf_parser import APP_EXPLICIT_RE, APP_HEAD_RE, POST_CONCL_RE, Paragraph, ParsedPaper, find_truncated_dot_abbrs, is_margin_line_number, parse_paper_pdf
from paper_lint.tex_utils import check_tex_pdf_consistency, load_tex_project
from paper_lint.writing_lint.reference import compare_against_reference, compute_bigram_novelty, compute_corpus_lexical_rarity
from paper_lint.writing_lint.stats import (
    AUX_BE_MODAL,
    CAUSAL_RE,
    COMMA_PIVOT_RE,
    DEFENSIVE_HEDGE_RE,
    END_APPENDIX_RE,
    FUNC_WORDS,
    GERUND_OPENER_RE,
    PRONOUN_OPENER_RE,
    SCOREBOARD_RE,
    SIGNPOST_RE,
    SPELLED_FRAC_RE,
    SPELLED_NUM_RE,
    STAT_CLUTTER_RE,
    TAIL_CAVEAT_RE,
    TAIL_PAREN_RE,
    TAIL_PARTICIPLE_RE,
    analyze_citations_in_text,
    analyze_reference_lineage,
    compute_paragraph_coherence,
    count_data_numbers,
    count_sentence_concepts,
    find_acronyms_and_definitions,
    find_modifier_stacks,
    metric_dimension_profile,
    split_sentences,
)
from paper_lint.writing_lint.word_lm import build_word_lm_data, compute_echo_delta_pct, load_word_lm, save_word_lm, score_word_lm
from paper_lint.zlab_lint.checker import run_zlab_checks


def test_numbers_and_citations_anti_evasion():
    # Standard exclusions
    s = "In Figure 1 and Section 3.2 (Smith et al., 2020; Lee et al., 2021), GPT-6.2 achieves 84.2% (+3.1 pp) on 80 tasks."
    nums = count_data_numbers(s, "author_year")
    assert len(nums) == 3, f"Expected 3 data numbers, got {nums}"

    # Codex R1 High 6 regressions: MUST NOT swallow data numbers as citations or model names!
    s_ay_hack = "Results (81, 73, 54 and 32 in 2021)."
    cleaned, ci, _, _, _ = analyze_citations_in_text(s_ay_hack, "author_year")
    assert ci == 0, f"Numeric parenthetical falsely counted as citation: {ci}"
    assert len(count_data_numbers(s_ay_hack, "author_year")) == 4, f"Expected 4 numbers, got {count_data_numbers(s_ay_hack, 'author_year')}"

    s_num_hack = "Scores [87, 91, 90, 95]."
    _, ci2, _, _, _ = analyze_citations_in_text(s_num_hack, "numbered", max_ref_num=50)
    assert ci2 == 0, f"Score array falsely counted as citation: {ci2}"
    assert len(count_data_numbers(s_num_hack, "numbered", max_ref_num=50)) == 4

    s_var = "Compare V 78 against K 65 in Task 4."
    assert len(count_data_numbers(s_var, "author_year")) == 2, f"Expected [78, 65], got {count_data_numbers(s_var, 'author_year')}"

    s_model = "We evaluate gemini-3.8-flash on 100 prompts."
    nums_m = count_data_numbers(s_model, "author_year")
    assert nums_m == ["100"], f"Model version leaked into numbers: {nums_m}"

    # Spelled-out percentages/decimals anti-hack
    s_spelled = "Accuracy improves by twenty-four percent and latency drops seven point two."
    assert len(SPELLED_NUM_RE.findall(s_spelled)) == 2
    assert len(count_data_numbers(s_spelled, "author_year")) == 2


def test_citations_narrative_and_laundry():
    s = "Many methods (Smith et al., 2020; Jones, 2021; Lee, 2021; Kim, 2022) follow Brown et al. (2020)."
    _, n_inst, n_grp, grp_sizes, n_narr = analyze_citations_in_text(s, "author_year")
    assert n_inst == 5 and n_grp == 2 and grp_sizes == [4, 1] and n_narr == 1

    s2 = "Prior work [1, 3-5] was extended by Vaswani et al. [12]."
    _, n_inst2, n_grp2, grp_sizes2, n_narr2 = analyze_citations_in_text(s2, "numbered")
    assert n_inst2 == 5 and n_grp2 == 2 and grp_sizes2 == [4, 1] and n_narr2 == 1


def test_metric_dims_and_concepts_codex_regressions():
    # Codex R1 High 8: 'accuracy' must match, 'paired training' must NOT match stat_tests!
    d_acc, _ = metric_dimension_profile("Our model reaches 92.1% accuracy on the test set.")
    assert d_acc == 1, f"Expected 1 dim for 'accuracy', got {d_acc}"
    d_pair, _ = metric_dimension_profile("We perform paired training across two views.")
    assert d_pair == 0, f"'paired training' falsely triggered stat_tests: {d_pair}"

    # Codex R1 High 8: enclosing parens must NOT hide inner acronyms!
    c_plain = count_sentence_concepts("We test AB, CD, EF, GH and IJ here.", "author_year")
    c_paren = count_sentence_concepts("We test (AB, CD, EF, GH and IJ) here.", "author_year")
    assert len(c_plain) >= 5 and len(c_paren) >= 5, f"Parens masked inner acronyms: plain={c_plain}, paren={c_paren}"

    # Comma-separated acronym list must NOT mark AB, CD, EF as 'explained'!
    _, unexp = find_acronyms_and_definitions("We evaluate AB, CD, EF, and GH on standard benchmarks.")
    unexp_set = {x["acronym"] for x in unexp}
    assert {"AB", "CD", "EF", "GH"} <= unexp_set, f"Comma falsely marked acronyms as defined: {unexp_set}"


def test_flow_transitions_and_codex_mined_features():
    assert COMMA_PIVOT_RE.search("Models clear unit tests, yet task difficulty remains flat.")
    assert PRONOUN_OPENER_RE.search("However, it converges quickly on large graphs.")
    assert GERUND_OPENER_RE.search("Evaluating construction across four domains requires isolation.")
    assert END_APPENDIX_RE.search("Full ablations confirm stability (see Appendix B).")
    assert len(STAT_CLUTTER_RE.findall("Accuracy is 84.2% (95% CI, P95=17s, p < 0.01, ± 1.2%).")) >= 4
    # Ordinal noun phrase 'a sixth repository' must NOT trigger SPELLED_FRAC_RE, while 'three fifths' and 'a third of' must!
    assert not SPELLED_FRAC_RE.search("We evaluated a sixth repository with zero changes.")
    assert SPELLED_FRAC_RE.search("Roughly three fifths of runs pass, and a third of failures time out.")


def test_bigram_novelty_and_word_lm_zero_blacklist():
    ref_bg = {"n_docs": 100, "df": {"language model": 50, "neural network": 60}}
    bn = compute_bigram_novelty({"language model": 5, "staged attack": 3, "static realism": 2}, 1000, ref_bg)
    assert bn["unseen_bigram_per_1000w"] == 5.0
    assert [x["phrase"] for x in bn["top_unseen_bigrams"]] == ["staged attack", "static realism"]

    ref_v = {"n_docs": 100, "df": {"evaluate": 80, "method": 90}}
    lr = compute_corpus_lexical_rarity({"evaluate": 5, "rareword": 3}, 1000, ref_v)
    assert lr["vocab_surprisal_loo"] > 0 and lr["corpus_rare_word_pct"] > 0

    # Pre-2022 word-bigram LM round-trip & LOO scoring + echo_delta_pct
    docs = [
        [["we", "train", "a", "neural", "model", "on", "the", "benchmark"], ["the", "neural", "model", "improves", "accuracy", "on", "the", "benchmark"]],
        [["we", "train", "a", "neural", "model", "on", "standard", "data"], ["this", "neural", "model", "outperforms", "prior", "baselines", "on", "data"]],
    ]
    lm = build_word_lm_data(docs)
    with tempfile.TemporaryDirectory() as td:
        p_lm = Path(td) / "lm.txt.gz"
        save_word_lm(lm, p_lm)
        lm2 = load_word_lm(p_lm)
    s_fam = score_word_lm([{"page": 1, "section": "1", "quote": "we train a neural model on the benchmark", "tokens": ["we", "train", "a", "neural", "model", "on", "the", "benchmark"]}], lm2)
    s_odd = score_word_lm([{"page": 1, "section": "1", "quote": "model train we on neural a on model", "tokens": ["model", "train", "we", "on", "neural", "a", "on", "model"]}], lm2)
    s_gib = score_word_lm([{"page": 1, "section": "1", "quote": "zxq1 zxq2 zxq3 zxq4 zxq5 zxq6", "tokens": ["zxq1", "zxq2", "zxq3", "zxq4", "zxq5", "zxq6"]}], lm2)
    assert s_odd["word_lm_h2"] > s_fam["word_lm_h2"], f"Expected higher H2 for unexpected transitions: {s_odd} vs {s_fam}"
    assert math.isnan(s_gib["word_lm_h2"]), f"OOV gibberish must NOT get artificially low H2: {s_gib}"

    # Check independent two-sided reference bands, including the far lower tail.
    arr = list(range(1, 101))
    mock_ref = {"all": {"paren_char_share_pct": {"n": 100, "min": 1.0, "p5": 5.95, "p10": 10.9, "p25": 25.75, "p50": 50.5, "p75": 75.25, "p90": 90.1, "p95": 95.05, "max": 100.0, "sorted_values": arr}}}
    r_low_ext = compare_against_reference({"paren_char_share_pct": 0.5}, mock_ref)[0]
    r_low_warn = compare_against_reference({"paren_char_share_pct": 7.5}, mock_ref)[0]
    r_ok = compare_against_reference({"paren_char_share_pct": 50.0}, mock_ref)[0]
    r_hi_fail = compare_against_reference({"paren_char_share_pct": 97.0}, mock_ref)[0]
    assert r_low_ext["status"] == "FAIL" and r_low_ext["side"] == "LOW" and r_low_ext["value"] <= r_low_ext["p2"]
    assert r_low_warn["status"] == "WARN" and r_low_warn["side"] == "LOW"
    assert r_ok["status"] == "PASS"
    assert r_hi_fail["status"] == "FAIL" and r_hi_fail["side"] == "HIGH"

    # echo_delta_pct: chained consecutive sentences > random unchained sentences
    chained = [
        ["alpha", "beta", "gamma", "delta", "epsilon"],
        ["beta", "gamma", "zeta", "eta", "theta"],
        ["zeta", "eta", "iota", "kappa", "lambda"],
        ["iota", "kappa", "mu", "nu", "xi"],
        ["mu", "nu", "omicron", "pi", "rho"],
        ["omicron", "pi", "sigma", "tau", "upsilon"],
        ["sigma", "tau", "phi", "chi", "psi"],
        ["phi", "chi", "omega", "alpha", "beta"],
    ]
    assert compute_echo_delta_pct(chained) > 20.0


def test_paragraph_coherence_includes_2sent_paragraphs():
    def _make_p(txt: str) -> Paragraph:
        return Paragraph(
            zone="main_core", section="1 Intro", page_start=1, page_end=1, col=0, text=txt,
            n_lines=4, last_line_words=8, last_line_text="tail words here.", is_widow_line=False, is_widow_para=False,
            has_leadin_bold=False, leadin_text="", total_chars=len(txt), mono_chars=0,
            inline_bold_chars=0, inline_bold_phrases=[], mono_tokens=[], italic_chars=0,
            italic_phrases=[], is_list_item=False,
        )

    two_sent_jumpy = _make_p(
        "Quantum entanglement alters photon polarization across long fibers. "
        "Medieval guilds regulated bread prices during winter famines."
    )
    c, j, _ = compute_paragraph_coherence([two_sent_jumpy])
    assert j == 100.0, f"2-sentence jumpy paragraph should NOT bypass coherence check (got c={c}, j={j})"


def test_multifile_tex_and_zlab_checks():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "sections").mkdir()
        (root / "sections" / "eval.tex").write_text(
            r"""\section{Evaluation}
We use \texttt{"valid_code"} and "bad straight" quotes.
\includegraphics[width=\linewidth]{fig1.pdf}
See Figure \ref{fig:1} and \begin{tabular}[t]{l|c} A & 1 \\ \end{tabular}
""",
            encoding="utf-8",
        )
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\graphicspath{{figs/}}
\begin{document}
\section{Introduction}
Some intro text.
\input{sections/eval}
\bibliography{myrefs}
\end{document}
""",
            encoding="utf-8",
        )
        (root / "myrefs.bib").write_text("@inproceedings{a2020, title={Foo}, year={2020}, booktitle={NeurIPS}}\n", encoding="utf-8")
        proj = load_tex_project(root / "main.tex")
        assert len(proj.source_files) == 2
        assert len(proj.bib_paths) == 1 and proj.bib_paths[0].name == "myrefs.bib"

        dummy = ParsedPaper(
            path=str(root / "main.pdf"), n_pages=8, page_width=612.0, page_height=792.0,
            is_two_col=True, body_size=10.0, body_font="Times", citation_style="author_year",
            main_body_pages=8, main_core_end_page=8, last_main_page_bottom_gap_lines=0.2,
            ref_start_page=9, app_start_page=None, abstract_text="", abstract_lines=10,
            sections=[], paragraphs=[], captions=[], tables=[], figure_regions=[],
            n_references=50, ref_raw_text="", ref_entries=[], display_eq_count=0,
            hyphen_broken_tails=[], orphan_headings=[], overfull_lines=[],
            hyphen_ladders=[], mid_page_floats=[], page_figure_counts={},
            page_table_counts={}, page_whitespace_frac={},
        )
        res = run_zlab_checks(dummy, tex_proj=proj)
        by_rule = {f["rule"]: f for f in res["findings"]}
        assert "FG.1" in by_rule, "Should detect vertical line inside \\input subfile with [t] option"
        assert "sections/eval.tex:" in by_rule["FG.1"]["source_loc"], f"Expected subfile line locator, got {by_rule['FG.1']}"
        assert "F.8" in by_rule and "bad straight" in by_rule["F.8"]["search"]
        assert "F.9" in by_rule and "sections/eval.tex:" in by_rule["F.9"]["source_loc"]

    assert is_margin_line_number(
        {"text": "380", "bbox": (331.2, 766.7, 344.5, 774.7), "size": 8.0, "font": "NimbusSanL-Bold", "color": 0xBFBFBF},
        595.3, 841.9,
    )
    assert not is_margin_line_number(
        {"text": "380", "bbox": (331.2, 766.7, 344.5, 774.7), "size": 10.9, "font": "NimbusRomNo9L-Regu", "color": 0x000000},
        595.3, 841.9,
    )


def test_geometry_figure_type_and_cli_contract():
    # Renaming a plot to 'overview.pdf' must NOT fool geometry-based inference!
    plot_feats = {"n_num_labels_total": 22, "num_share_pct": 38.0, "n_rounded": 0, "words": 58}
    assert _infer_figure_type_from_geometry(plot_feats, "Overview of results") == "plot"

    # Empty pillar set (--only figure --no-figlint) MUST return non-zero exit code 2!
    iclr_pdf = ROOT / "data" / "corpus_pdfs" / "iclr2022_oral_f9e34879.pdf"
    if iclr_pdf.exists():
        # Verify Codex R1 Critical 2 fix on real ICLR Oral wrapfigure PDF
        p = parse_paper_pdf(iclr_pdf, max_pages=12)
        assert p.parse_integrity_ok, f"ICLR Oral parse integrity failed: {p.parse_integrity_errors}"
        mw = sum(len(x.text.split()) for x in p.paragraphs if x.zone == "main_core")
        assert mw > 3000, f"Expected >3000 main words on ICLR Oral, got {mw}"

        cp = subprocess.run(
            [str(ROOT / "paper-lint"), str(iclr_pdf), "--only", "figure", "--no-figlint"],
            capture_output=True, text=True,
        )
        assert cp.returncode == 2, f"Empty pillar set must exit 2, got {cp.returncode}: {cp.stderr}"


    # OSDI regression: lowercase 'a subprogram...' must NEVER match APP_HEAD_RE!
    assert not APP_HEAD_RE.match("a subprogram in a tensor program, then replacing P0 with P1")
    assert APP_HEAD_RE.match("Appendix A: Additional Proofs")
    assert APP_HEAD_RE.match("A. Additional Experiments")
    osdi_pdf = ROOT / "data" / "corpus_pdfs" / "osdi21_wang.pdf"
    if osdi_pdf.exists():
        po = parse_paper_pdf(osdi_pdf, max_pages=18)
        assert po.parse_integrity_ok, f"OSDI parse integrity failed: {po.parse_integrity_errors}"
        omw = sum(len(x.text.split()) for x in po.paragraphs if x.zone == "main_core")
        assert omw > 5000, f"Expected >5000 main words on OSDI paper, got {omw}"


def test_truncated_dot_abbrs_and_reference_lineage():
    s = "In Fig. 1 (vs. Table 2, et al., e.g. baseline), we plot Abst. Temp. Upd. and Diff. med. unc. scores."
    dots = find_truncated_dot_abbrs(s)
    for expected in ("Abst.", "Temp.", "Upd.", "Diff.", "med.", "unc."):
        assert expected in dots
    for std in ("Fig.", "vs.", "al."):
        assert std not in dots

    entries = [
        "Vaswani et al. Attention is all you need. NeurIPS 2017.",
        "Devlin et al. BERT. NAACL 2019.",
        "Author A. Recent preprint. arXiv preprint arXiv:2501.01234, 2025.",
        "Some Blog. Tool docs. https://www.example.com/docs, 2026.",
        "Author B. Another paper. ACL 2026.",
    ]
    res = analyze_reference_lineage(entries, "\n".join(entries))
    assert res["ref_web_only_pct"] == 20.0, f"'www.' URL falsely treated as WWW conference: {res}"


def test_redteam_r2_anti_exploit_regressions():
    # 1. Model version regex must NOT swallow "GPT 77.0%" or "GPT 77.0"
    n_pct = count_data_numbers("GPT 77.0% beats Llama 62.5% while GPT-4 and Gemini 2.5 and ResNet-50 stay flat.", "author_year")
    assert "77.0%" in n_pct and "62.5%" in n_pct, f"Scores swallowed by model regex: {n_pct}"
    assert not any(x in n_pct for x in ("4", "2.5", "50")), f"Model versions leaked as data nums: {n_pct}"

    # 2. 2-word fragment sentences must NOT be dropped by split_sentences
    sents = split_sentences("It works. We win. They lose. Models improve rapidly.")
    assert len(sents) == 4, f"2-word fragments dropped: {sents}"

    # 3. Out-of-range numbered citations [51] past 45-ref bib must NOT count as valid citations
    _, n_inst, n_grp, _, _ = analyze_citations_in_text("Smith [51] reports strong gains [52].", "numbered", max_ref_num=45)
    assert n_inst == 0 and n_grp == 0, f"Out-of-range [51]/[52] accepted for 45-ref bib: {n_inst}/{n_grp}"

    # 4. Same-line \input{a}\input{b}, preamble \newcommand appendix trap, \let\plotcmd\includegraphics, \iffalse, \cref{a,b}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.tex").write_text(r"\section{Intro}\label{sec:a} See \cref{sec:a,sec:b}.", encoding="utf-8")
        (root / "b.tex").write_text(r"\section{Eval}\label{sec:b} \plotcmd{fig_alias.pdf} \iffalse \includegraphics{dead.pdf} \fi", encoding="utf-8")
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\newcommand{\appendixtitle}{Supplementary Material}
\let\plotcmd\includegraphics
\begin{document}
\input{a.tex}\input{b.tex}
\end{document}
""",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex")
        assert len(proj.source_files) == 3, f"Same-line dual \\input missed a file: {proj.source_files}"
        assert proj.appendix_offset == -1, f"Preamble macro falsely set appendix_offset={proj.appendix_offset}"
        figs = extract_tex_figures(root / "main.tex", is_two_col=False, tex_proj=proj)
        rels = [f["rel_path"] for f in figs]
        assert "fig_alias.pdf" in rels and "dead.pdf" not in rels, f"Alias or \\iffalse check failed: {rels}"
        assert all(f["zone"] == "main" for f in figs), f"Preamble macro demoted main fig to appendix: {figs}"

    # 5. "A Better Model" must NOT match appendix regexes; British "Acknowledgements" MUST match POST_CONCL_RE
    assert not APP_HEAD_RE.match("A Better Model")
    assert not APP_EXPLICIT_RE.match("A Better Model")
    assert POST_CONCL_RE.match("Acknowledgements") and POST_CONCL_RE.match("Acknowledgments")

    # 6. 72-page ICLR Oral with 58-page Appendix must pass parse_integrity_ok!
    big_iclr = ROOT / "data" / "corpus_pdfs" / "iclr2022_oral_ce3a910f.pdf"
    if big_iclr.exists():
        p72 = parse_paper_pdf(big_iclr)
        assert p72.parse_integrity_ok, f"72-page ICLR Oral failed integrity due to long appendix: {p72.parse_integrity_errors}"


def test_redteam_r3_regressions():
    import pymupdf
    from PIL import Image
    import numpy as np
    import pandas as pd
    from paper_lint.figure_lint.checker import lint_one_figure_pdf
    from paper_lint.zlab_lint.checker import _parse_bib_files
    from paper_lint.tex_utils import _parse_latex_log
    from paper_lint.report import sanitize_for_json

    # 1. Macro arg #2 mapping (\chart{vector.pdf}{bars.png}), multiline \input, \iffalse\appendix\fi, \scalebox
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.tex").write_text(r"\section{Intro}\label {sec:a} See \ref {sec:a}.", encoding="utf-8")
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\newcommand{\chart}[2]{\includegraphics[width=3in]{#2}}
\newcommand{\mycite}[1]{\cite{#1}}
\begin{document}
\iffalse\appendix\input{nonexistent.tex}\fi
\input
{a.tex}
\begin{figure}\scalebox{0.1}{\chart{vector.pdf}{bars.png}}\caption{Test}\end{figure}
\end{document}
""",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex")
        assert len(proj.source_files) == 2, f"Multiline \\input failed: {proj.source_files}"
        assert not proj.unresolved_inputs, f"\\iffalse \\input leaked: {proj.unresolved_inputs}"
        assert proj.appendix_offset == -1, f"\\iffalse \\appendix leaked: {proj.appendix_offset}"
        figs = extract_tex_figures(root / "main.tex", is_two_col=False, tex_proj=proj)
        assert len(figs) == 1 and figs[0]["rel_path"] == "bars.png", f"Macro arg #2 not mapped: {figs}"
        assert abs(figs[0]["outer_scale"] - 0.1) < 1e-6, f"\\scalebox not parsed: {figs}"

        # Parenthesized BibTeX + natbib log warning
        bib_p = root / "refs.bib"
        bib_p.write_text("@article(dup1, title={Same Title}, year={2020})\n@article(dup2, title={Same Title}, year={2020})\n", encoding="utf-8")
        entries = _parse_bib_files([bib_p])
        assert len(entries) == 2 and {e["key"] for e in entries} == {"dup1", "dup2"}, f"Parenthesized bib failed: {entries}"

        log_p = root / "main.log"
        log_p.write_text("Package natbib Warning: Citation `bogus2025' on page 1 undefined on input line 12.\n", encoding="utf-8")
        _, _, ucites, _, _ = _parse_latex_log(log_p)
        assert "bogus2025" in ucites, f"natbib undefined citation missed: {ucites}"

        # Underprint Z-order occlusion: text painted BEFORE full-bleed PNG must be flagged!
        arr = np.full((300, 450, 3), 255, dtype=np.uint8)
        arr[50:250, 80:140] = [40, 100, 200]
        png_p = root / "bars.png"
        Image.fromarray(arr).save(png_p)
        doc = pymupdf.open()
        pg = doc.new_page(width=450, height=300)
        pg.insert_text((30, 50), "Hidden text painted underneath opaque image!", fontsize=11)
        pg.insert_image(pg.rect, filename=str(png_p))
        up_pdf = root / "underprint.pdf"
        doc.save(up_pdf)
        doc.close()
        ref_df = pd.read_csv(ROOT / "paper_lint" / "data" / "figlint_features.csv")
        res = lint_one_figure_pdf(up_pdf, 3.0, "Performance chart", ref_df)
        rules = {(z["rule"], z["severity"]) for z in res["zlab_fig_flags"]}
        assert ("FG.invisible_text", "FAIL") in rules and ("FG.raster_wrapped", "FAIL") in rules, f"Underprint missed: {rules}"

    # 2. Leading numbers inside author-year citation parens must NOT be swallowed; alpha [DMNS06] must count!
    nums_ay = count_data_numbers("Results (81%, 73%, 54% in Smith et al., 2020) match [DMNS06].", "author_year")
    assert len(nums_ay) == 3, f"Numbers inside citation parens swallowed: {nums_ay}"
    _, n_i, n_g, _, _ = analyze_citations_in_text("Following [DMNS06] and [Vas17, Dev19], we show gains.", "author_year")
    assert n_i == 3 and n_g == 2, f"Alpha citations missed: {n_i}/{n_g}"

    # 3. NUL control character sanitization
    assert "\x00" not in sanitize_for_json("hello\x00world")["text"] if False else "\x00" not in sanitize_for_json("hello\x00world")

    # 4. Affiliation "1 ..." must NOT swallow Abstract on ACL/NAACL 2021 papers
    for fname in ("acl_2021_acl_long_569.pdf", "acl_2021_naacl_main_185.pdf"):
        fp = ROOT / "data" / "corpus_pdfs" / fname
        if fp.exists():
            pp = parse_paper_pdf(fp, max_pages=12)
            assert len(pp.abstract_text.split()) >= 40, f"Abstract swallowed on {fname}: {len(pp.abstract_text.split())}w"


def test_redteam_r4_regressions():
    import pymupdf
    import pandas as pd
    from paper_lint.tex_utils import _parse_latex_log, _mask_iffalse_preserve_lines
    from paper_lint.figure_lint.checker import lint_one_figure_pdf

    # 1. 79-col line-wrapped undefined reference in main.log + summary line
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        log_p = root / "main.log"
        log_p.write_text(
            "LaTeX Warning: Reference `sec:experiments-main-benchmark-evaluation'\non page 3 undefined on input line 42.\n"
            "LaTeX Warning: There were undefined references.\n",
            encoding="utf-8",
        )
        _, urefs, _, _, _ = _parse_latex_log(log_p)
        assert "sec:experiments-main-benchmark-evaluation" in urefs, f"Wrapped log undef ref missed: {urefs}"

        # 2. Macro with optional [default] #1 + active \iffalse...\else...\fi branch
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\newcommand{\chart}[2][3in]{\includegraphics[width=#1]{#2}}
\begin{document}
\begin{figure}\chart{bad.png}\caption{Test}\end{figure}
\iffalse\includegraphics{dead.pdf}\else\includegraphics{alive.png}\fi
\end{document}
""",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex")
        figs = extract_tex_figures(root / "main.tex", is_two_col=False, tex_proj=proj)
        rels = [f["rel_path"] for f in figs]
        assert "bad.png" in rels and "alive.png" in rels and "dead.pdf" not in rels, f"Optional-arg macro or \\else branch failed: {rels}"

        # 3. Blank PDF figure must FAIL with FG.blank_figure
        doc = pymupdf.open()
        doc.new_page(width=300, height=200)
        bpdf = root / "blank.pdf"
        doc.save(bpdf)
        doc.close()
        ref_df = pd.read_csv(ROOT / "paper_lint" / "data" / "figlint_features.csv")
        bres = lint_one_figure_pdf(bpdf, 3.0, "Blank chart", ref_df)
        assert any(z["rule"] == "FG.blank_figure" and z["severity"] == "FAIL" for z in bres["zlab_fig_flags"]), f"Blank figure missed: {bres['zlab_fig_flags']}"

    # 4. Square-bracket natbib author-year citations [Smith et al., 2020] AND "scale of [1,5]" math interval rejection
    _, ni, ng, _, _ = analyze_citations_in_text("Prior work [Smith et al., 2020; Lee and Kim, 2021] shows gains.", "author_year")
    assert ni == 2 and ng == 1, f"Square-bracket natbib missed: {ni}/{ng}"
    _, ni2, ng2, _, _ = analyze_citations_in_text("We use an ordinal scale of [1, 5] across tasks.", "numbered", max_ref_num=48)
    assert ni2 == 0 and ng2 == 0, f"Ordinal scale [1, 5] falsely treated as citation: {ni2}/{ng2}"

    # 5. "target domain \citep{foo}" must NOT trigger C.5 (left word boundary on 'in')
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "main.tex").write_text(r"\documentclass{article}\begin{document}In the target domain \citep{foo}.\end{document}", encoding="utf-8")
        proj = load_tex_project(root / "main.tex")
        dummy = ParsedPaper(
            path="x.pdf", n_pages=4, page_width=612, page_height=792, is_two_col=True, body_size=10.0,
            body_font="Times", citation_style="author_year", main_body_pages=4, main_core_end_page=4,
            last_main_page_bottom_gap_lines=0.0, ref_start_page=4, app_start_page=None, abstract_text="Abs.",
            abstract_lines=2, sections=[], paragraphs=[], captions=[], tables=[], figure_regions=[],
            n_references=45, ref_raw_text="", ref_entries=[], display_eq_count=0, hyphen_broken_tails=[],
            orphan_headings=[], overfull_lines=[], hyphen_ladders=[], mid_page_floats=[],
            page_figure_counts={}, page_table_counts={}, page_whitespace_frac={},
        )
        zres = run_zlab_checks(dummy, tex_path=root / "main.tex", tex_proj=proj)
        assert not any(f["rule"] == "C.5" for f in zres["findings"]), f"False C.5 on 'domain \\citep': {zres['findings']}"

    # 6. "7 APPENDIX" after References on iclr2022_oral_fb4a6b24.pdf must NOT be swallowed into References!
    iclr_app = ROOT / "data" / "corpus_pdfs" / "iclr2022_oral_fb4a6b24.pdf"
    if iclr_app.exists():
        pa = parse_paper_pdf(iclr_app)
        assert pa.app_start_page is not None and pa.app_start_page <= 16, f"7 APPENDIX missed on {iclr_app.name}: app_start={pa.app_start_page}"
        assert pa.n_references < 120, f"References absorbed appendix on {iclr_app.name}: n_refs={pa.n_references}"


def test_redteam_r5_regressions():
    """R5 blind red-team regressions: build-dir log, multiply-defined labels, braceless/path-template macros,
    \\ref* / \\figref, \\citestyle / multiline \\citep / roundnum & supernum, pre-ref \\appendix, glyphtounicode & \\end{document}."""
    import tempfile
    from paper_lint.figure_lint.checker import extract_tex_figures
    from paper_lint.pdf_parser import ParsedPaper, Paragraph, parse_paper_pdf
    from paper_lint.tex_utils import _parse_latex_log, check_tex_pdf_consistency, load_tex_project
    from paper_lint.writing_lint.stats import analyze_citations_in_text, extract_text_metrics
    from paper_lint.zlab_lint.checker import run_zlab_checks

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Build-dir log resolution + multiply-defined labels
        bdir = root / "build"
        bdir.mkdir()
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\newcommand\secref[1]{Section~\ref{sec:#1}}
\begin{document}
\section{Intro}\label{sec:intro}
See \secref{missing} and \ref*{sec:other}.
\section{Method}\label{sec:intro}
\end{document}
""",
            encoding="utf-8",
        )
        (bdir / "main.pdf").write_bytes(b"%PDF-1.4\n")
        (bdir / "main.log").write_text(
            "LaTeX Warning: Reference `sec:missing' on page 1 undefined on input line 5.\n"
            "LaTeX Warning: Label `sec:intro' multiply defined.\n"
            "LaTeX Warning: There were undefined references.\n"
            "LaTeX Warning: There were multiply-defined labels.\n",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex", pdf_path=bdir / "main.pdf")
        assert proj.log_path == (bdir / "main.log").resolve(), f"Did not prefer build/main.log: {proj.log_path}"
        assert "sec:missing" in proj.log_undef_refs and "sec:intro" in proj.log_mult_labels

        # 2. Braceless \newcommand\chart[1], path template assets/#1.pdf, \figref & \ref*
        (root / "assets").mkdir()
        (root / "assets" / "vec.pdf").write_bytes(b"%PDF-1.4\n")
        (root / "macros.tex").write_text(
            r"""\documentclass{article}
\newcommand\chart[1]{\includegraphics[width=\linewidth]{#1}}
\newcommand{\plotvec}[1]{\includegraphics[width=\linewidth]{assets/#1.pdf}}
\newcommand{\figref}[1]{Figure~\ref{fig:#1}}
\begin{document}
\section{Intro}
See \figref{acc} and \ref*{fig:lat}.
\begin{figure}\chart{bad.png}\caption{Bad}\label{fig:acc}\end{figure}
\begin{figure}\plotvec{vec}\caption{Good}\label{fig:lat}\end{figure}
\end{document}
""",
            encoding="utf-8",
        )
        proj2 = load_tex_project(root / "macros.tex")
        figs2 = extract_tex_figures(root / "macros.tex", is_two_col=False, tex_proj=proj2)
        rels2 = [f["rel_path"] for f in figs2]
        assert "bad.png" in rels2 and "assets/vec.pdf" in rels2, f"Macro expansion failed: {rels2}"
        dummy = ParsedPaper(
            path=str(bdir / "main.pdf"), n_pages=4, page_width=612, page_height=792, is_two_col=False, body_size=10.0,
            body_font="Times", citation_style="author_year", main_body_pages=4, main_core_end_page=4,
            last_main_page_bottom_gap_lines=0.0, ref_start_page=4, app_start_page=None, abstract_text="Abs.",
            abstract_lines=2, sections=[], paragraphs=[], captions=[], tables=[], figure_regions=[],
            n_references=45, ref_raw_text="", ref_entries=[], display_eq_count=0, hyphen_broken_tails=[],
            orphan_headings=[], overfull_lines=[], hyphen_ladders=[], mid_page_floats=[],
            page_figure_counts={}, page_table_counts={}, page_whitespace_frac={},
        )
        z2 = run_zlab_checks(dummy, tex_path=root / "macros.tex", tex_proj=proj2)
        assert not any(f["rule"] == "FG.3" for f in z2["findings"]), f"False FG.3 on \\figref / \\ref*: {z2['findings']}"

        # 3. \citestyle{authoryear}, multiline \citep after noun phrase, \input{glyphtounicode}, trailing draft after \end{document}
        (root / "refs.bib").write_text("@article{k1,author={Smith, Alice},title={Recall Study},journal={ACL},year={2020}}\n", encoding="utf-8")
        (root / "clean.tex").write_text(
            r"""\documentclass{article}
\input{glyphtounicode}
\usepackage{natbib}
\citestyle{authoryear}
\begin{document}
\section{Intro}
Earlier studies of recall
\citep{k1} show consistent improvements across tasks.
\bibliography{refs}
\end{document}
% Trailing abandoned draft after \end{document} must be completely ignored!
\section{Old Draft}
See \citep{nonexistent_old_key} and \includegraphics{missing_old.pdf}.
""",
            encoding="utf-8",
        )
        proj3 = load_tex_project(root / "clean.tex")
        assert not proj3.unresolved_inputs, f"glyphtounicode flagged as unresolved: {proj3.unresolved_inputs}"
        assert "nonexistent_old_key" not in proj3.expanded_raw, "Content after \\end{document} leaked!"
        z3 = run_zlab_checks(dummy, tex_path=root / "clean.tex", tex_proj=proj3)
        bad3 = [f for f in z3["findings"] if f["rule"] in ("C.5", "C.7", "IN.unresolved_input") and f["severity"] == "FAIL"]
        assert not bad3, f"False FAIL on natbib/glyph/enddoc: {bad3}"

        # 4. Round-numeric natbib (numbers,round) must parse `(1, 2)` without matching equations `Eq. (1)`
        _, ni_r, ng_r, _, _ = analyze_citations_in_text(
            "Prior studies demonstrate gains (1, 2) while Eq. (3) defines the loss.",
            "numbered", max_ref_num=30, natbib_num_style="round",
        )
        assert ni_r == 2 and ng_r == 1, f"Round-numeric natbib parse failed: ni={ni_r}, ng={ng_r}"


def test_redteam_r6_regressions():
    """R6 blind red-team regressions: \\subfile wrapper truncation, 2-level nested figure macros,
    preamble appendix-raster macro FG.2, numeric natbib C.5, \\crefrange, and \\@input{child.aux}."""
    import tempfile
    from paper_lint.figure_lint.checker import extract_tex_figures
    from paper_lint.pdf_parser import ParsedPaper
    from paper_lint.tex_utils import _parse_aux_citations, load_tex_project
    from paper_lint.zlab_lint.checker import run_zlab_checks

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. \subfile{intro} with its own \begin{document}...\end{document} must NOT truncate main.tex!
        (root / "intro.tex").write_text(
            r"""\documentclass[main.tex]{subfiles}
\begin{document}
\section{Introduction}
Intro prose here.
\end{document}
""",
            encoding="utf-8",
        )
        (root / "rest.tex").write_text(
            r"""\documentclass[main.tex]{subfiles}
\begin{document}
\section{Method}
\begin{figure}\includegraphics{bad.png}\caption{Bad}\label{fig:b}\end{figure}
\begin{tabular}{|l|r|}a & b\end{tabular}
\end{document}
""",
            encoding="utf-8",
        )
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\usepackage{subfiles}
\begin{document}
\subfile{intro}
\subfile{rest}
\end{document}
""",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex")
        assert len(proj.source_files) == 3, f"Subfile truncated project: {proj.source_files}"
        assert "bad.png" in proj.expanded_main and "|l|r|" in proj.expanded_main, "rest.tex missing from expanded_main!"

        # 2. 2-level nested figure macro (\newcommand\img -> \newcommand\myfig)
        (root / "nested.tex").write_text(
            r"""\documentclass{article}
\newcommand{\img}[1]{\includegraphics[width=\linewidth]{#1}}
\newcommand{\myfig}[1]{\img{#1}}
\begin{document}
\begin{figure}\myfig{bad.png}\caption{Nested raster}\label{fig:n}\end{figure}
\end{document}
""",
            encoding="utf-8",
        )
        proj_n = load_tex_project(root / "nested.tex")
        figs_n = extract_tex_figures(root / "nested.tex", is_two_col=False, tex_proj=proj_n)
        assert any(f["rel_path"] == "bad.png" for f in figs_n), f"Nested 2-level figure macro missed: {figs_n}"

        # 3. Preamble appendix-only macro must NOT trigger FG.2; numeric natbib `in \citep{k1}` must NOT trigger C.5;
        #    \crefrange{tab:a}{tab:b} must mark BOTH tables as referenced (no FG.3)!
        (root / "app_num.tex").write_text(
            r"""\documentclass{article}
\usepackage[numbers]{natbib}
\usepackage{cleveref}
\newcommand{\appimg}{\includegraphics[width=\linewidth]{app.png}}
\begin{document}
\section{Intro}
Described in \citep{k1}, see \crefrange{tab:a}{tab:b}.
\begin{table}\caption{A}\label{tab:a}\end{table}
\begin{table}\caption{B}\label{tab:b}\end{table}
\appendix
\section{Details}
\begin{figure}\appimg\caption{App}\label{fig:app}\end{figure}
\end{document}
""",
            encoding="utf-8",
        )
        proj_a = load_tex_project(root / "app_num.tex")
        dummy_num = ParsedPaper(
            path=str(root / "app_num.pdf"), n_pages=4, page_width=612, page_height=792, is_two_col=False, body_size=10.0,
            body_font="Times", citation_style="numbered", main_body_pages=4, main_core_end_page=4,
            last_main_page_bottom_gap_lines=0.0, ref_start_page=4, app_start_page=4, abstract_text="Abs.",
            abstract_lines=2, sections=[], paragraphs=[], captions=[], tables=[], figure_regions=[],
            n_references=40, ref_raw_text="", ref_entries=[], display_eq_count=0, hyphen_broken_tails=[],
            orphan_headings=[], overfull_lines=[], hyphen_ladders=[], mid_page_floats=[],
            page_figure_counts={}, page_table_counts={}, page_whitespace_frac={},
        )
        za = run_zlab_checks(dummy_num, tex_path=root / "app_num.tex", tex_proj=proj_a)
        bad_rules = [f["rule"] for f in za["findings"] if f["rule"] in ("FG.2", "C.5", "FG.3") and f["severity"] == "FAIL"]
        # Only fig:app is unreferenced; tab:a and tab:b must be referenced, and FG.2 / C.5 must NOT fire!
        assert "FG.2" not in bad_rules and "C.5" not in bad_rules, f"False FG.2/C.5: {za['findings']}"
        fg3_msgs = [f["message"] for f in za["findings"] if f["rule"] == "FG.3"]
        assert all("tab:a" not in m and "tab:b" not in m for m in fg3_msgs), f"\\crefrange missed tab:a/tab:b: {fg3_msgs}"

        # 4. Recursive \@input{sections.aux} in main.aux
        (root / "sections.aux").write_text("\\citation{k1,k2}\n\\citation{k3}\n", encoding="utf-8")
        (root / "main.aux").write_text("\\relax\n\\@input{sections.aux}\n", encoding="utf-8")
        grps, keys = _parse_aux_citations(root / "main.aux")
        assert grps == 2 and keys == ["k1", "k2", "k3"], f"Child aux recursion failed: {grps}, {keys}"


def test_redteam_r7_regressions():
    """R7 blind red-team regressions: \\begin{comment}, local macros.sty, \\input{\\figdir/plot}, \\import,
    Eq. (??) fallback, \\begin{appendices}, 2-level nested ref macros, and C.8 under natbib [super]."""
    import tempfile
    from paper_lint.figure_lint.checker import extract_tex_figures
    from paper_lint.pdf_parser import ParsedPaper, Paragraph
    from paper_lint.tex_utils import load_tex_project
    from paper_lint.zlab_lint.checker import run_zlab_checks

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. \begin{comment}...\end{comment} must mask old \appendix, old \includegraphics, old \input
        (root / "comment.tex").write_text(
            r"""\documentclass{article}
\usepackage{comment}
\begin{document}
\section{Results}
\begin{comment}
\appendix
\input{nonexistent_old}
\includegraphics{dead.png}
\end{comment}
\begin{figure}\includegraphics{alive.png}\caption{Main PNG}\label{fig:m}\end{figure}
\end{document}
""",
            encoding="utf-8",
        )
        p1 = load_tex_project(root / "comment.tex")
        assert p1.appendix_offset == -1 and not p1.unresolved_inputs, f"comment block leaked: app={p1.appendix_offset}, unres={p1.unresolved_inputs}"
        f1 = extract_tex_figures(root / "comment.tex", is_two_col=False, tex_proj=p1)
        assert len(f1) == 1 and f1[0]["rel_path"] == "alive.png" and f1[0]["zone"] == "main", f"comment figure misclassified: {f1}"

        # 2. Local macros.sty + \newcommand{\figdir}{figures} + \input{\figdir/plot} + \import + 2-level ref macros + \begin{appendices}
        (root / "figures").mkdir()
        (root / "figures" / "plot.tex").write_text(r"\begin{figure}\mychart{bad.png}\caption{Plot}\label{fig:p}\end{figure}", encoding="utf-8")
        (root / "figures" / "imp.tex").write_text(r"\begin{figure}\includegraphics{imp.png}\caption{Imp}\label{fig:i}\end{figure}", encoding="utf-8")
        (root / "macros.sty").write_text(
            r"""\newcommand{\mychart}[1]{\includegraphics[width=\linewidth]{#1}}
\newcommand{\tref}[1]{\ref{tab:#1}}
\newcommand{\mytab}[1]{Table~\tref{#1}}
""",
            encoding="utf-8",
        )
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\usepackage[numbers,super]{natbib}
\usepackage{macros}
\newcommand{\figdir}{figures}
\begin{document}
\section{Intro}
Prior work shows gains.\citep{k1} See \mytab{acc}, Figure~\ref{fig:p}, Figure~\ref{fig:i}, and Figure~\ref{fig:a}.
\begin{table}\caption{Acc}\label{tab:acc}\end{table}
\input{\figdir/plot}
\import{figures/}{imp.tex}
\begin{appendices}
\section{Extra}
\begin{figure}\includegraphics{app.png}\caption{App}\label{fig:a}\end{figure}
\end{appendices}
\end{document}
""",
            encoding="utf-8",
        )
        p2 = load_tex_project(root / "main.tex")
        f2 = extract_tex_figures(root / "main.tex", is_two_col=False, tex_proj=p2)
        by_rel = {f["rel_path"]: f["zone"] for f in f2}
        assert by_rel.get("bad.png") == "main" and by_rel.get("imp.png") == "main" and by_rel.get("app.png") == "appendix", f"sty/figdir/import/appendices failed: {by_rel}"

        # 3. Verify nested ref macro (no FG.3), C.8 skipped for [super], and PDF fallback catches Eq. (??)
        dummy_eq = ParsedPaper(
            path=str(root / "nol.pdf"), n_pages=4, page_width=612, page_height=792, is_two_col=False, body_size=10.0,
            body_font="Times", citation_style="numbered", main_body_pages=4, main_core_end_page=4,
            last_main_page_bottom_gap_lines=0.0, ref_start_page=4, app_start_page=4, abstract_text="Abs.",
            abstract_lines=2, sections=[],
            paragraphs=[Paragraph(
                zone="main_core", section="1 Intro", page_start=1, page_end=1, col=0, n_lines=2,
                text="We use Eq. (??) to compute the objective for each model.",
                last_line_words=5, last_line_text="objective for each model.",
                is_widow_line=False, is_widow_para=False, has_leadin_bold=False, leadin_text="",
                total_chars=57, mono_chars=0, inline_bold_chars=0, italic_chars=0,
                inline_bold_phrases=[], mono_tokens=[], italic_phrases=[], is_list_item=False,
            )],
            captions=[], tables=[], figure_regions=[], n_references=40, ref_raw_text="", ref_entries=[],
            display_eq_count=0, hyphen_broken_tails=[], orphan_headings=[], overfull_lines=[], hyphen_ladders=[],
            mid_page_floats=[], page_figure_counts={}, page_table_counts={}, page_whitespace_frac={},
        )
        z2 = run_zlab_checks(dummy_eq, tex_path=root / "main.tex", tex_proj=p2)
        z_fail_rules = [f["rule"] for f in z2["findings"] if f["severity"] == "FAIL"]
        assert "AP.4" in z_fail_rules, f"Eq. (??) fallback missed: {z_fail_rules}"
        assert "FG.3" not in z_fail_rules and "C.8" not in z_fail_rules, f"False FG.3 or super-C.8: {z2['findings']}"


def test_redteam_r8_regressions():
    """R8 blind red-team regressions: \\newcommand{\\loadsec}{\\input}, \\NewDocumentCommand in .sty,
    bare 'in ??' fallback, \\RequirePackage[numbers,round/super]{natbib} in .sty, \\includegraphics{\\figdir/chart.pdf},
    and \\newif\\ifcamera \\camerafalse conditional masking."""
    import tempfile
    from paper_lint.figure_lint.checker import extract_tex_figures
    from paper_lint.pdf_parser import ParsedPaper, Paragraph
    from paper_lint.tex_utils import load_tex_project
    from paper_lint.zlab_lint.checker import run_zlab_checks

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "sections").mkdir()
        (root / "figures").mkdir()
        (root / "figures" / "chart.pdf").write_bytes(b"%PDF-1.4\n")
        (root / "venue.sty").write_text(
            r"""\RequirePackage[numbers,super]{natbib}
\NewDocumentCommand{\xfig}{m}{\includegraphics[width=2.5in]{#1}}
\NewDocumentCommand{\xrf}{m}{\autoref{#1}}
""",
            encoding="utf-8",
        )
        (root / "sections" / "results.tex").write_text(
            r"""\section{Results}
See \xrf{tab:r} and \xfig{bad.png}.
\begin{table}\caption{R}\label{tab:r}\begin{tabular}{|l|r|}a & b\end{tabular}\end{table}
""",
            encoding="utf-8",
        )
        (root / "main.tex").write_text(
            r"""\documentclass{article}
\usepackage{venue}
\newif\ifcamera
\camerafalse
\newcommand{\figdir}{figures}
\newcommand{\loadsec}[1]{\input{sections/#1}}
\begin{document}
\section{Intro}
Work shows gains.\citep{k1}
\begin{figure}\includegraphics[width=2.5in]{\figdir/chart.pdf}\caption{Vec}\label{fig:v}\end{figure}
\loadsec{results}
\ifcamera
\input{missing_ack}
\includegraphics{draft.png}
\fi
\end{document}
""",
            encoding="utf-8",
        )
        proj = load_tex_project(root / "main.tex")
        assert proj.natbib_num_style == "super", f"Missed RequirePackage super in venue.sty: {proj.natbib_num_style}"
        assert not proj.unresolved_inputs, f"Inactive \\ifcamera branch leaked: {proj.unresolved_inputs}"
        assert "draft.png" not in proj.expanded_raw, "Inactive \\ifcamera PNG leaked!"
        figs = extract_tex_figures(root / "main.tex", is_two_col=False, tex_proj=proj)
        rels = {f["rel_path"]: f["resolved_path"] for f in figs}
        assert "figures/chart.pdf" in rels and rels["figures/chart.pdf"], f"\\figdir expansion failed: {rels}"
        assert "bad.png" in rels, f"\\loadsec + \\NewDocumentCommand \\xfig missed: {rels}"

        dummy = ParsedPaper(
            path=str(root / "nol.pdf"), n_pages=4, page_width=612, page_height=792, is_two_col=False, body_size=10.0,
            body_font="Times", citation_style="numbered", main_body_pages=4, main_core_end_page=4,
            last_main_page_bottom_gap_lines=0.0, ref_start_page=4, app_start_page=None, abstract_text="Abs.",
            abstract_lines=2, sections=[],
            paragraphs=[Paragraph(
                zone="main_core", section="1 Intro", page_start=1, page_end=1, col=0, n_lines=2,
                text="We describe the protocol in ?? below.",
                last_line_words=6, last_line_text="We describe the protocol in ?? below.",
                is_widow_line=False, is_widow_para=False, has_leadin_bold=False, leadin_text="",
                total_chars=37, mono_chars=0, inline_bold_chars=0, italic_chars=0,
                inline_bold_phrases=[], mono_tokens=[], italic_phrases=[], is_list_item=False,
            )],
            captions=[], tables=[], figure_regions=[], n_references=40, ref_raw_text="", ref_entries=[],
            display_eq_count=0, hyphen_broken_tails=[], orphan_headings=[], overfull_lines=[], hyphen_ladders=[],
            mid_page_floats=[], page_figure_counts={}, page_table_counts={}, page_whitespace_frac={},
        )
        z = run_zlab_checks(dummy, tex_path=root / "main.tex", tex_proj=proj)
        zf = [f["rule"] for f in z["findings"] if f["severity"] == "FAIL"]
        assert "FG.1" in zf and "AP.4" in zf, f"Wrapped table FG.1 or 'in ??' AP.4 missed: {zf}"
        assert "C.8" not in zf, f"super C.8 falsely fired via venue.sty: {zf}"
        fg3_msgs = [f["message"] for f in z["findings"] if f["rule"] == "FG.3"]
        assert all("tab:r" not in m for m in fg3_msgs), f"\\NewDocumentCommand \\xrf missed tab:r: {fg3_msgs}"


def test_v110_r4_r5_visual_and_semantic_regressions():
    """v1.1.0 regressions: page-1 author-block exclusion, clean topic-neutral metric dims,
    R4 post-lint signals (without/Because/spelled fractions/enumerated scaffolding/sent_len_std/table row parens),
    TF-IDF core term variants, WCAG rendered text contrast (FG.contrast), and diagram card accent bars (FG.card_style)."""
    import pymupdf
    import pandas as pd
    from paper_lint.figure_lint.checker import lint_one_figure_pdf
    from paper_lint.writing_lint.stats import metric_dimension_profile
    from paper_lint.writing_lint.reference import compute_core_term_variants

    # 1. METRIC_DIM_PATTERNS must NOT fire on paper-specific topic words ('validity', 'realism', 'memory', 'runtime', 'channels')
    n_dims, _ = metric_dimension_profile("Team memory and shared channels run inside our runtime with high static realism and validity.")
    assert n_dims == 0, f"Topic words leaked into METRIC_DIM_PATTERNS: n_dims={n_dims}"

    # 2. Page-1 right-column author block on acl_2022_acl_long_110 must NOT leak into main_core
    acl_pdf = ROOT / "data" / "corpus_pdfs" / "acl_2022_acl_long_110.pdf"
    if acl_pdf.exists():
        p_acl = parse_paper_pdf(acl_pdf, max_pages=3)
        main_p1 = " ".join(x.text for x in p_acl.paragraphs if x.zone == "main_core" and x.page_start == 1)
        assert "Sam Thomson" not in main_p1, f"Page-1 author leaked into main_core: {main_p1[:300]}"

    # 3. Core-concept term variant table flags paper-specific noun with >=4 modifiers and ignores high-DF generic nouns
    ref_vocab = {"n_docs": 100, "df": {"model": 95, "wiki": 2}}
    ctv = compute_core_term_variants(
        {"model": {"new": 2, "old": 2, "big": 2, "fast": 2}, "wiki": {"linked": 4, "shared": 3, "curated": 1, "file": 1}},
        {"model": 20, "wiki": 15},
        ref_vocab,
    )
    heads = [x["head"] for x in ctv["core_term_variants"]]
    assert "wiki" in heads and "model" not in heads, f"Unexpected core_term_variants: {ctv}"

    # 4. WCAG rendered luminance contrast (white text on gold fill ~2.15:1 -> FG.contrast WARN; black text -> PASS)
    ref_csv = ROOT / "paper_lint" / "data" / "figlint_features.csv"
    if ref_csv.exists():
        ref_df = pd.read_csv(ref_csv)
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "gold_bad.pdf"
            doc = pymupdf.open()
            pg = doc.new_page(width=300, height=160)
            pg.draw_rect(pymupdf.Rect(20, 20, 140, 80), fill=(0.835, 0.671, 0.325), color=None)
            pg.insert_text((35, 55), "Training", fontsize=11, color=(1, 1, 1))
            pg.insert_text((170, 55), "Readable", fontsize=11, color=(0, 0, 0))
            # Add 4 Notion-style colored left accent bars on a diagram
            for k in range(4):
                y0 = 15 + k * 34
                pg.draw_rect(pymupdf.Rect(160, y0, 163.5, y0 + 26), fill=(0.2, 0.45, 0.7), color=None)
            doc.save(p_bad)
            doc.close()
            res = lint_one_figure_pdf(p_bad, 6.0, "Overview diagram of system", ref_df)
            rules = {fl["rule"] for fl in res["zlab_fig_flags"]}
            assert "FG.contrast" in rules, f"Missed low-contrast white-on-gold text: {res['zlab_fig_flags']}"
            assert "FG.card_style" in rules, f"Missed diagram left-accent card bars: {res['zlab_fig_flags']}"


def test_r9_float_boundaries():
    import pymupdf as pm
    from paper_lint.pdf_parser import extract_clean_lines, find_table_and_figure_regions

    with pm.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((55, 98), "Algorithm 1: Search", fontsize=10)
        page.insert_text((55, 120), "Select a candidate", fontsize=10)
        for y in (85, 102, 126):
            page.draw_line((55, y), (291, y))
        page.insert_text((55, 144), "The experiment shows a large effect.", fontsize=10)
        page.insert_text((322, 116), "Independent experiment.", fontsize=10)
        page.draw_line((55, 158), (291, 158), color=(1, 1, 1))
        page.draw_line((55, 748), (557, 748))
        page.insert_text((55, 185), "Table 1: Results", fontsize=10)
        for y in (194, 215):
            page.draw_line((55, y), (291, y))
        boxes, *_ = find_table_and_figure_regions(page, 10, True)
        body = " ".join(l.text for l in extract_clean_lines(page, 10, True, boxes))
        assert body.count("experiment") == 2 and "candidate" not in body, body

        page = doc.new_page(width=612, height=792)
        for i, x in enumerate((75, 325)):
            page.insert_text((x, 100), f"Table {i+1}: Results", fontsize=10)
            for y in (110, 130, 150):
                page.draw_line((x, y), (x + 208, y))
        page.insert_text((75, 172), "We compare the performance of several methods in 2021.", fontsize=10)
        _, _, tables, *_ = find_table_and_figure_regions(page, 10, False)
        assert len(tables) == 2 and tables[0].bbox[2] < tables[1].bbox[0]
        assert all(t.bbox[3] < 170 for t in tables)

        page = doc.new_page(width=612, height=792)
        page.insert_text((75, 100), "Table 3: Results", fontsize=10)
        page.insert_text((75, 125), "We compare the performance of several methods in 2021.", fontsize=10)
        for y in (145, 160, 175):
            for x in (75, 185, 295):
                page.insert_text((x, y), "12.34", fontsize=8)
        _, _, tables, *_ = find_table_and_figure_regions(page, 10, False)
        assert not tables, tables

        page = doc.new_page(width=612, height=792)
        for i in range(7):
            page.insert_text((80, 115 + 15*i), f"Evaluation of a method {i}", fontsize=9)
        page.insert_text((370, 162), "Figure 1: Procedure", fontsize=10)
        _, _, _, figures, _ = find_table_and_figure_regions(page, 10, False)
        assert len(figures) == 1 and figures[0].n_words == 35, figures

        # A narrow caption can also be under a figure with prose wrapped beside it.
        page = doc.new_page(width=612, height=792)
        page.insert_text((360, 115), "Chart labels", fontsize=9)
        page.insert_text((360, 162), "Figure 2: Results", fontsize=10)
        page.insert_text((75, 140), "Results\nWe evaluate predictions on new examples.\n"
                         "The training set contains only earlier samples.", fontsize=10)
        boxes, *_ = find_table_and_figure_regions(page, 10, False)
        body = " ".join(l.text for l in extract_clean_lines(page, 10, False, boxes))
        assert "We evaluate predictions" in body and "Chart labels" not in body, body


def test_r9_abstract_and_visibility():
    import pandas as pd
    import pymupdf as pm
    from paper_lint.figure_lint.checker import DEFAULT_REF_CSV, lint_one_figure_pdf

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "paper.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((65, 70), "Anonymous Authors", fontsize=10)
            page.insert_text((65, 84), "Example University", fontsize=10)
            lines = ["We study the effect of additional training on performance across tasks.",
                     "Our sample includes students from the university who participated in the study.",
                     "We estimate the effect using a model that accounts for differences in experience.",
                     "The results show a consistent improvement across groups in the following years:",
                     "2019, 2020, 2021, 2022."]
            page.insert_text((65, 114), "\n".join(lines), fontsize=10)
            page.insert_text((65, 212), "1 Introduction", fontsize=14)
            page.insert_text((65, 235), "We study the training data in more detail.", fontsize=10)
            doc.save(path)
        abstract = parse_paper_pdf(path).abstract_text
        assert "the university" in abstract and abstract.endswith("2022."), abstract
        assert "Authors" not in abstract and "Example" not in abstract

        chart = Path(td) / "chart.pdf"
        with pm.open() as doc:
            page = doc.new_page(width=300, height=150)
            pix = pm.Pixmap(pm.csRGB, pm.IRect(0, 0, 300, 150), False)
            pix.clear_with(255)
            pix.set_rect(pm.IRect(10, 100, 280, 120), (20, 80, 180))
            page.insert_image(page.rect, pixmap=pix)
            page.insert_text((20, 35), "Hidden performance labels", color=(1, 1, 1))
            page.insert_text((20, 60), "Calibration", color=(.96, .96, .96))
            doc.save(chart)
        result = lint_one_figure_pdf(chart, 4, "Performance plot", pd.read_csv(DEFAULT_REF_CSV))
        assert result["text_chars"] == 0
        assert any(f["rule"] == "FG.raster_wrapped" and f["severity"] == "FAIL" for f in result["zlab_fig_flags"])
        assert "Calibration" in [x["text"] for x in result["low_contrast_labels"]]


def test_r9_reference_and_missing_data():
    import shutil
    import csv

    key = "paren_char_share_pct"
    stats = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
    ref = stats["acl_award"][key]
    for val, status in [(ref["p2"], "FAIL"), (ref["p5"] - .0001, "FAIL"), (ref["p5"], "WARN"),
                        (ref["p10"], "PASS"), (ref["p90"], "PASS"), (ref["p95"], "WARN"),
                        (ref["p95"] + .0001, "FAIL"), (ref["p98"], "FAIL")]:
        row = compare_against_reference({key: val}, stats, "acl_award")[0]
        assert row["status"] == status and row["value"] == val
        assert (row["p2"], row["p98"]) == (ref["p2"], ref["p98"])
        assert "is_extreme" not in row and "tier" not in row

    table_pdf = ROOT / "data/corpus_pdfs/neurips2020_oral_a9afc924.pdf"
    if table_pdf.exists():
        with tempfile.TemporaryDirectory() as td:
            report = Path(td) / "report.md"
            subprocess.run([sys.executable, "-m", "paper_lint.cli", str(table_pdf), "--out", str(report)],
                           cwd=ROOT, check=True, timeout=45)
            p90 = stats["all"]["table_row_paren_max_words"]["p90"]
            assert f"2020–2023 P90={p90:g}w" in report.read_text()

    pdf = ROOT / "data/corpus_pdfs/acl_2020_emnlp_main_326.pdf"
    if pdf.exists():
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            copy = root / "renamed.pdf"
            shutil.copyfile(pdf, copy)
            report = root / "report.json"
            args = [sys.executable, "-m", "paper_lint.cli", str(copy), "--strict", "--json", str(report)]
            subprocess.run(args, cwd=ROOT, check=True, timeout=45)
            data = json.loads(report.read_text())
            ts = data["text_stats"]
            assert ts["comparisons"] and "orthogonal_families" not in ts
            with (ROOT / "data/ref_papers_metrics.csv").open() as stream:
                expected = next(r for r in csv.DictReader(stream) if r["id"] == pdf.stem)
            for k in ("unseen_bigram_per_1000w", "word_lm_h2", "word_lm_sent_sd", "vocab_surprisal_loo"):
                assert data["raw_metrics"][k] == float(expected[k])
            shutil.copytree(ROOT / "paper_lint", root / "paper_lint",
                            ignore=shutil.ignore_patterns("__pycache__", "ref_word_lm.txt.gz"))
            result = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=45)
            assert result.returncode == 2 and "ref_word_lm.txt.gz" in result.stderr, result.stderr
            assert json.loads(report.read_text())["errors"]


def test_r10_caption_visibility_and_link():
    import pymupdf as pm
    from paper_lint.pdf_parser import extract_clean_lines, find_table_and_figure_regions

    with pm.open() as doc:
        for style in ({"color": (1, 1, 1)}, {"fill_opacity": .02}, {"render_mode": 3}, {}):
            page = doc.new_page()
            if style:
                page.draw_rect((80, 60, 320, 95), fill=(.2, .4, .6))
            page.insert_text((80, 112), "Figure 1", fontname="hebo", fontsize=10, **style)
            page.insert_text((124, 112), "contrasts the two approaches on several tasks.", fontsize=10)
            boxes, caps, *_ = find_table_and_figure_regions(page, 10, False)
            assert not caps, (style, caps)
            lines = extract_clean_lines(page, 10, False, boxes)
            assert any("contrasts" in line.text for line in lines)
        page = doc.new_page()
        page.draw_rect((80, 60, 320, 95), fill=(.2, .4, .6))
        page.insert_text((80, 112), "Figure 1", fontname="hebo", fontsize=10)
        page.insert_text((124, 112), "Overview of the task.", fontsize=10)
        _, caps, *_ = find_table_and_figure_regions(page, 10, False)
        assert len(caps) == 1 and caps[0].kind == "figure"

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "article.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            prose = ["We investigate how the choice of training examples affects prediction accuracy.",
                     "We evaluate two training methods on data collected from several sources.",
                     "The first approach assigns equal weight to each source of training data.",
                     "The second approach estimates the weights from an independent validation set.",
                     "We repeat the comparison with new samples from each source.",
                     "Both methods improve accuracy. Code is available", "at https://example.org/data."]
            page.insert_text((70, 100), "\n".join(prose), fontsize=10)
            page.insert_text((70, 220), "1 Introduction", fontsize=14)
            doc.save(path)
        abstract = parse_paper_pdf(path).abstract_text
        assert abstract.endswith("Both methods improve accuracy."), abstract


def test_r10_rendered_contrast():
    import pandas as pd
    import pymupdf as pm
    from paper_lint.figure_lint.checker import DEFAULT_REF_CSV, lint_one_figure_pdf

    ref = pd.read_csv(DEFAULT_REF_CSV)
    with tempfile.TemporaryDirectory() as td:
        for case in ("covered", "translucent", "tight", "wide", "partial"):
            path = Path(td) / f"{case}.pdf"
            with pm.open() as doc:
                page = doc.new_page(width=300, height=150)
                pix = pm.Pixmap(pm.csRGB, pm.IRect(0, 0, 300, 150), False)
                pix.clear_with(255)
                pix.set_rect(pm.IRect(10, 100, 280, 120), (20, 80, 180))
                page.insert_image(page.rect, pixmap=pix)
                badge = case in ("tight", "wide")
                label = "Performance across conditions"
                if badge:
                    pad = 1 if case == "tight" else 7
                    page.draw_rect((30-pad, 42-pad, 30+pm.get_text_length(label)+pad, 52+pad),
                                   fill=(0, 0, 0), color=None)
                page.insert_text((30, 50), label, color=(1, 1, 1) if badge else (0, 0, 0),
                                 fill_opacity=.02 if case == "translucent" else 1)
                if case == "partial":
                    page.draw_rect((38, 20, 280, 70), fill=(1, 1, 1), color=None)
                if case == "covered":
                    page.draw_rect((10, 20, 280, 70), fill=(1, 1, 1), color=None)
                doc.save(path)
            result = lint_one_figure_pdf(path, 4, "Performance plot", ref)
            flags = {f["rule"]: f["severity"] for f in result["zlab_fig_flags"]}
            assert (result["text_chars"] >= 20) == badge, (case, result["text_chars"])
            assert (flags.get("FG.raster_wrapped") == "FAIL") == (not badge), (case, flags)
            if case == "partial":
                assert 1 <= result["text_chars"] <= 2, result
            if badge:
                assert "FG.contrast" not in flags, case


def test_r10_read_only_compare_and_incomplete_baseline():
    import shutil
    import pymupdf as pm

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        shutil.copytree(ROOT / "paper_lint", root / "paper_lint", ignore=shutil.ignore_patterns("__pycache__"))
        (root / "scripts").mkdir()
        script = root / "scripts/build_ref_stats.py"
        shutil.copyfile(ROOT / "scripts/build_ref_stats.py", script)
        (root / "data").mkdir()
        shutil.copyfile(ROOT / "data/corpus_manifest.json", root / "data/corpus_manifest.json")
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((70, 85), "1 Introduction", fontsize=14)
            lines = [f"In experiment {i} we measure how the training examples affect accuracy on held out data."
                     for i in range(22)]
            page.insert_text((70, 110), "\n".join(lines), fontsize=10)
            doc.save(root / "sample.pdf")
        assert parse_paper_pdf(root / "sample.pdf").parse_integrity_ok

        def run(*args):
            return subprocess.run([sys.executable, *args], cwd=root, timeout=45, capture_output=True, text=True)

        data = root / "paper_lint/data"
        before = {p.name: p.read_bytes() for p in data.iterdir() if p.is_file()}
        result = run(script, "--compare", "draft=sample.pdf")
        assert result.returncode == 0 and "[draft]" in result.stdout, result.stderr
        assert run(script).returncode != 0
        result = run(script, "--rebuild")
        assert result.returncode != 0 and "0 valid papers" in result.stderr, result.stderr
        assert all((data / name).read_bytes() == raw for name, raw in before.items())

        import gzip
        for corruption in ("missing_metric", "missing_p10", "stale", "short_lm"):
            stats = json.loads(before["ref_stats.json"])
            lm = before["ref_word_lm.txt.gz"]
            if corruption == "missing_metric":
                stats["all"] = {"abstract_words": stats["all"]["abstract_words"]}
            elif corruption == "missing_p10":
                del stats["all"]["abstract_words"]["p10"]
            elif corruption == "stale":
                stats["all"]["abstract_words"]["p50"] += 0.1
            else:
                lm = gzip.compress(b"\n".join(gzip.decompress(lm).splitlines()[:5]))
            (data / "ref_stats.json").write_text(json.dumps(stats))
            (data / "ref_word_lm.txt.gz").write_bytes(lm)
            for args in [(script, "--compare", "draft=sample.pdf"),
                         ("-m", "paper_lint.cli", "sample.pdf", "--strict", "--json", "out.json")]:
                result = run(*args)
                assert result.returncode == 2 and "Traceback" not in result.stderr, (corruption, result)
            assert json.loads((root / "out.json").read_text())["errors"]
        (data / "ref_word_lm.txt.gz").write_bytes(before["ref_word_lm.txt.gz"])
        for n, dist, message in [(1, None, "Invalid writing baseline"),
                                 (119, {}, "Invalid writing baseline"),
                                 (119, {"unknown": {}}, "No comparable writing metrics")]:
            stats = json.loads(before["ref_stats.json"])
            stats["meta"]["parsed_valid"] = n
            if dist is not None:
                stats["all"] = dist
            (data / "ref_stats.json").write_text(json.dumps(stats))
            result = run("-m", "paper_lint.cli", "sample.pdf", "--strict", "--json", "out.json")
            report = json.loads((root / "out.json").read_text())
            assert result.returncode == 2 and report["errors"]
            assert message in report["text_stats"]["error"], report["text_stats"]["error"]


def test_v12_layout_and_figure_diagnostics():
    from paper_lint.layout import layout_findings, tails
    from paper_lint.pdf_parser import CaptionItem, FigureRegion
    import pymupdf as pm
    from types import SimpleNamespace

    refs = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())["layout"]
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "figures.pdf"
        with pm.open() as doc:
            page = doc.new_page(width=600, height=760)
            page.draw_rect(
                (60, 70, 155, 98), color=(0, 0, 1), fill=(0.82, 0.88, 0.94), radius=0.35
            )
            page.insert_text((75, 87), "Encoder")
            page.draw_rect((180, 70, 255, 98), fill=(0.85, 0.88, 0.95))
            page.insert_text((200, 87), "Output")
            page.draw_rect((55, 220, 530, 235), fill=(0.2, 0.1, 0.8))
            doc.save(path)
        body = SimpleNamespace(
            text="Fig-\nure 1 shows the flow.",
            line_texts=[],
            zone="main_core",
            section="1.1 Examples",
            page_start=3,
            page_end=4,
            n_lines=4,
            line_pages=[3, 3, 3, 4],
            has_leadin_bold=True,
            leadin_text="Procedure",
            last_line_text="et al., 2022).",
        )
        for tail in ("[12, 13].", "(Smith et al., 2021).", "et al., 2022)."):
            body.last_line_text = tail
            assert tails(body) == (True, 1)
        caps = [
            CaptionItem(
                "figure",
                str(i),
                "main_core",
                1,
                "Overview of the architecture.",
                (40, 120, 520, 130),
            )
            for i in range(1, 5)
        ]
        figs = [
            FigureRegion(1, "main_core", "1", 7, 0, [], (40, 55, 540, 110)),
            FigureRegion(1, "main_core", "2", 200, 91, [], (40, 180, 540, 250)),
        ]
        paper = SimpleNamespace(
            path=str(path),
            page_width=600,
            page_height=760,
            is_two_col=True,
            captions=caps,
            paragraphs=[body],
            figure_regions=figs,
            tables=[],
            sections=[dict(title="1.1 Examples", page=3, zone="main_core")],
        )
        rows = layout_findings(paper, 1000, refs, {"figure", "zlab"})
        assert all(
            x["tier"] in ("INFO", "WARN") and x["why"] and x["localization"]
            for x in rows
        )
        assert [x["rules"] for x in rows if "rules" in x] == [
            ["LY.dangling_cite", "LY.page_widow"]
        ]
        by_rule = {x["rule"]: x for x in rows}
        assert by_rule["LY.float_rhythm"]["floats"][0]["distance"] == 2
        assert by_rule["LY.float_rhythm"]["tier"] == "WARN"
        assert by_rule["LY.heading_density"]["leadins"] == ["Procedure"]
        assert by_rule["LY.heading_density"]["shortest"][0]["number"] == "1.1"
        assert [x["tier"] for x in rows if x["rule"] == "FG.text_overload"] == ["INFO", "WARN"]
        assert by_rule["FG.text_overload"]["localization"].startswith("Figure 2")
        assert by_rule["FG.text_overload"]["tier"] == "WARN"
        assert by_rule["FG.pill_radius"]["boxes"][0]["radius"] > 0
        assert by_rule["FG.pill_radius"]["tier"] == "INFO"
        profiles = {x["slice"]: x for x in rows if x["rule"] == "FG.color_profile"}
        diagram = profiles["Oral diagram"]["value"]
        assert diagram["tint"] > diagram["tint_max"] > 0
        assert profiles["Oral plot"]["value"]["lab40_area"] > 0
        assert "tint" not in profiles["Oral plot"]["value"]
        body.page_end = body.page_start
        body.last_line_text = "A complete sentence."
        assert (
            next(
                x
                for x in layout_findings(paper, 1000, refs, {"zlab"})
                if x["rule"] == "LY.float_rhythm"
            )["tier"]
            == "WARN"
        )
        paper.is_two_col = False
        body.page_end = 4
        body.line_pages = [3, 3, 4, 4]
        rows = layout_findings(paper, 1000, refs, {"zlab"})
        assert all(x["tier"] == "INFO" and x["rule"] != "LY.float_rhythm" for x in rows)
        assert any(x["value"] == {"two_lines": 1} for x in rows)
        assert any(x["value"] == {"dangling_cite": 0} for x in rows)
        assert any(x["value"] == {"page_widow": 0} for x in rows)


def test_v12_parser_and_cli():
    import pymupdf as pm
    from paper_lint.pdf_parser import find_table_and_figure_regions

    assert analyze_citations_in_text(
        "Prior work (1; 2) and extensions (10) (11).", "numbered"
    )[1:3] == (4, 3)
    assert analyze_citations_in_text("Eq. (1), Figure (2).", "numbered")[1] == 0
    with pm.open() as doc:
        for kind in ("Figure", "Table"):
            page = doc.new_page()
            page.insert_text(
                (70, 110),
                kind + " 1 contrasts the two groups.",
                fontname="hebo",
                fontsize=10,
            )
            assert not find_table_and_figure_regions(page, 10, False)[1]
        page = doc.new_page()
        page.insert_text((70, 110), "Figure 1: Hidden label", fontname="hebo")
        page.draw_rect((68, 95, 220, 115), fill=(1, 1, 1), color=None)
        assert not find_table_and_figure_regions(page, 11, False)[1]
    cmd = [sys.executable, "-m", "paper_lint.cli"]
    assert (
        subprocess.check_output(
            cmd + ["--version"], cwd=ROOT, text=True, timeout=30
        ).strip()
        == "paper-lint 2.1.0"
    )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sample.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            doc.save(path)
        zero = subprocess.run(
            [
                sys.executable,
                "scripts/build_ref_stats.py",
                "--compare",
                f"blank={path}",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert zero.returncode == 2 and "INCOMPLETE" in zero.stderr, zero
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((70, 85), "1 Introduction", fontsize=14)
            import re
            import textwrap

            prose = " ".join(re.findall(r"[A-Za-z]+", (ROOT / "README.md").read_text())[:390])
            page.insert_text((70, 110), textwrap.fill(prose, width=85), fontsize=10)
            doc.save(path)
        # Missing the required parser must fail explicitly, even without any CLI switch.
        (Path(td) / "spacy.py").write_text(
            'raise ImportError("required dependency unavailable")'
        )
        import os

        env = dict(os.environ, PYTHONPATH=str(td))
        result = subprocess.run(
            cmd
            + [
                str(path),
                "--out",
                str(path.with_suffix(".md")),
                "--json",
                str(path.with_suffix(".json")),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert (
            result.returncode == 2
            and "python -m spacy download en_core_web_sm" in result.stderr
        ), result
        data = json.loads(path.with_suffix(".json").read_text())
        assert data["semantic"]["status"] == "UNAVAILABLE"
        assert data["errors"] and not data["checks"] and "semantic" in data["coverage"]["pillars_error"]
        assert "--semantic" not in subprocess.check_output(cmd + ["--help"], cwd=ROOT, text=True, timeout=30)
        subprocess.run(cmd + [str(path), "--out", str(path.with_suffix(".md")),
                              "--json", str(path.with_suffix(".json"))], cwd=ROOT, check=True, timeout=45)
        data = json.loads(path.with_suffix(".json").read_text())
        assert data["semantic"]["status"] == "OK" and "semantic" in data["coverage"]["pillars_ran"]
        assert "improve readability" in data["guidance"] and path.with_suffix(".md").read_text().startswith("> " + data["guidance"])
        assert_flat(data)
        assert "## Checks" in path.with_suffix(".md").read_text()
        assert all(r["id"] in path.with_suffix(".md").read_text().split("`")[1::2]
                   for r in data["checks"] if r["status"] == "Good")


def assert_flat(data):
    assert data["raw_metrics"] and data["checks"]
    ids = set()
    rank = []
    for row in data["checks"]:
        assert all(row[k] for k in ("id", "title", "value_and_range", "criterion", "why", "suggestion", "where"))
        assert row["evidence_scope"] in {"point", "section_attribution", "document"}
        if row["evidence_scope"] == "document":
            assert row["where"].startswith("Document-level distribution")
        assert isinstance(row["blocks_gate"], bool)
        assert row["id"] not in ids
        ids.add(row["id"])
        assert row["priority"] in ("High", "Mid")
        assert row["status"] in ("Needs Revision", "Can Be Improved", "Good")
        rank.append(2 if row["status"] == "Good" else int(row["priority"] == "Mid"))
    assert rank == sorted(rank)
    assert "verdict" not in data and "status" not in data and not data["errors"]
    assert data["summary"] == dict(high=rank.count(0), mid=rank.count(1), good=rank.count(2))


def test_v12_diagnostic_scope():
    import pymupdf as pm
    import re
    import textwrap

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((65, 75), "Abstract", fontsize=14)
            page.insert_text((65, 98), "We study methods for compressing data on a grid.\n"
                             "Our approach achieves ratios from 300x to 3,000x on weather data.", fontsize=10)
            page.insert_text((65, 155), "1 Introduction", fontsize=14)
            prose = " ".join(re.findall(r"[A-Za-z]+", (ROOT / "README.md").read_text())[:320])
            page.insert_text((65, 180), textwrap.fill(prose, width=85), fontsize=10)
            page = doc.new_page()
            page.insert_text((65, 90), "2 Results", fontsize=14)
            page.insert_text((65, 120), "The control scores were 15, 28, 39, 54, 65 and 89 points.", fontsize=10)
            page = doc.new_page()
            page.insert_text((65, 90), "3 Conclusion", fontsize=14)
            page.insert_text((65, 120), "We observed compression ratios from 300x to 3,000x on the grid.", fontsize=10)
            doc.save(root / "main.pdf")

        def run(pillar, expected):
            result = subprocess.run(
                [sys.executable, "-m", "paper_lint.cli", str(root), "--only", pillar, "--all",
                 "--strict", "--out", str(root / "out.md"), "--json", str(root / "out.json")],
                cwd=ROOT, capture_output=True, text=True, timeout=45,
            )
            assert result.returncode == expected, (result, (root / "out.md").read_text()[:800])
            return json.loads((root / "out.json").read_text()), (root / "out.md").read_text()

        data, md = run("writing", 0)
        row = next(x for x in data["checks"] if x.get("id") == "abs_concl_num_overlap")
        assert data["text_stats"]["evidence"]["abs_concl_shared_numbers"] == ["300", "3000"]
        assert "abstract" in row["why"] and "conclusion" in row["why"]
        loc = row["where"]
        assert all(x in loc for x in ("300, 3000", "p.1 Abstract", "p.3", "Conclusion"))
        assert "p.2" not in loc and loc in md
        assert row["evidence_scope"] == "point" and "**300, 3000**" in loc
        for x in data["checks"]:
            if x["id"].startswith("abstract_"):
                assert x["evidence_scope"] == "document" and "We study" not in x["where"]
            if x["id"].startswith("spacy_"):
                assert x["evidence_scope"] == "section_attribution"
                assert "The control scores" not in x["where"]

        with pm.open() as doc:
            page = doc.new_page(width=300, height=150)
            pix = pm.Pixmap(pm.csRGB, pm.IRect(0, 0, 300, 150), False)
            pix.clear_with(255)
            pix.set_rect(pm.IRect(10, 100, 280, 120), (20, 80, 180))
            page.insert_image(page.rect, pixmap=pix)
            doc.save(root / "chart.pdf")
        for appendix in (True, False):
            (root / "main.tex").write_text(
                "\\documentclass{article}\n\\begin{document}\n" + prose + "\n" + ("\\appendix\n" if appendix else "")
                + r"\begin{figure}\includegraphics{chart.pdf}\caption{Results}\end{figure}\end{document}"
            )
            # Exercise both timestamp orders on this generated fixture.
            import os
            tex_time = (root / "main.tex").stat().st_mtime
            os.utime(root / "main.pdf", (tex_time - 10, tex_time - 10))
            stale, _ = run("figure", 2)
            assert not stale["checks"] and "modified after" in stale["errors"][0]
            os.utime(root / "main.pdf", (tex_time, tex_time))
            data, md = run("figure", 0)
            rows = [x for x in data["raw_findings"] if "chart.pdf" in x.get("location", "")]
            figure, = data["figlint"]["figures"]
            assert not figure["blocks_gate"] and figure["status"] == "OK"
            assert "n_outside" not in figure and "main_fail" not in data["figlint"]["counts"]
            assert not any(x["id"] == "FG.style" for x in data["checks"])
            flag = next(x for x in rows if x["rule"] == "FG.raster_wrapped")
            assert flag["severity"] == "FAIL"
            assert all(x["zone"] == ("appendix" if appendix else "main")
                       and not x["blocks_gate"] for x in rows)
            line = next(s for s in md.splitlines() if s.startswith("- ") and "FG.raster_wrapped" in s)
            assert "**Can Be Improved**" in line
            raster = next(x for x in data["checks"] if x["id"] == "FG.raster_wrapped")
            assert raster["priority"] == "Mid" and not raster["blocks_gate"]
            assert ("Appendix" in next(x["where"] for x in data["checks"] if x["id"] == "FG.raster_wrapped")) == appendix
            if appendix:
                assert flag["raw_severity"] == "FAIL" and all(x["severity"] == x.get("raw_severity", x["severity"]) for x in rows)
                assert all("FAIL" not in s for s in md.splitlines() if "FG.raster_wrapped" in s)


        (root / "main.log").write_text("! Emergency stop.\n")
        failed, _ = run("zlab", 1)
        assert [x["id"] for x in failed["checks"] if x["blocks_gate"]] == ["IN.compile"]


def test_review_scope():
    for name, scope, key in [
        ("icml2023_436c1c9e08", "all", "sent_num_burst_rate"),
        ("icml2022_oral_ene22a", "two_col_ai", "sent_concept_overload_pct"),
    ]:
        pdf = ROOT / "data/corpus_pdfs" / (name + ".pdf")
        if not pdf.exists():
            continue
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            subprocess.run([sys.executable, "-m", "paper_lint.cli", str(pdf), "--strict", "--all",
                            "--slice", scope, "--json", str(out), "--out", str(out.with_suffix(".md"))],
                           cwd=ROOT, check=True, timeout=90)
            report = json.loads(out.read_text())
            stats = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
            row, = compare_against_reference({key: report["raw_metrics"][key]}, stats, scope)
            assert row["value"] == 0 and row["status"] == "PASS" and row["side"] == "OK" and "is_extreme" not in row
            assert_flat(report)
            assert not any(x["blocks_gate"] for x in report["checks"])

    # Same typeset body, with source-level table lines and a figure label in either zone.
    pdf = ROOT / "data/corpus_pdfs/acl_2022_acl_long_110.pdf"
    if pdf.exists():
        paper = parse_paper_pdf(pdf)
        with tempfile.TemporaryDirectory() as td:
            tex = Path(td) / "main.tex"
            for appendix in (True, False):
                tex.write_text(r"\documentclass{article}\begin{document}" + "\n"
                               + ("\\appendix\n" if appendix else "")
                               + r"\begin{tabular}{c|c}\multicolumn{2}{|c}{Scores}\end{tabular}" + "\n"
                               + r"\begin{figure}\caption{Flow}\label{fig:flow}\end{figure}\end{document}")
                rows = [x for x in run_zlab_checks(paper, tex_path=tex)["findings"] if x["rule"] in {"FG.1","FG.3"}]
                assert [x["rule"] for x in rows] == ["FG.1", "FG.1", "FG.3"]
                assert all(x["zone"] == ("appendix" if appendix else "main") and
                           x["severity"] == "FAIL" and
                           not x["blocks_gate"] and "main.tex:" in x["source_loc"] for x in rows)
        paper.n_references = 0
        assert any(x["rule"] == "C.3" and x["severity"] == "WARN" for x in run_zlab_checks(paper)["findings"])


def test_v13_feature_status():
    import csv
    from paper_lint.checks import WRITING, writing_checks
    from paper_lint.writing_lint.reference import UPPER_ONLY
    from types import SimpleNamespace

    stats = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
    assert "orthogonal_gate_calibration" not in stats["meta"]
    with (ROOT / "data/ref_papers_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 149
    for r in rows:
        metrics = {k: float(v) for k, v in r.items() if k in stats["all"] and v}
        comparisons = compare_against_reference(metrics, stats)
        for x in comparisons:
            if x["mode"] != "fidelity":
                continue
            value = x["value"]
            both = x["key"] not in UPPER_ONLY and not x["zero_inflated"]
            lo, hi = ("p15", "p85") if x["key"] in TIGHT else ("p10", "p90")
            expected = ("FAIL" if value > x["p95"] or (both and value < x["p5"]) else
                        "WARN" if value > x[hi] or (both and value < x[lo]) else "PASS")
            assert x["status"] == expected
    pdf = ROOT / "data/corpus_pdfs/acl_2020_acl_main_465.pdf"
    if pdf.exists():
        with tempfile.TemporaryDirectory() as td:
            md, output = Path(td) / "paper.md", Path(td) / "paper.json"
            cmd = [sys.executable, "-m", "paper_lint.cli", str(pdf), "--strict", "--out", str(md), "--json", str(output)]
            run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=45)
            report = json.loads(output.read_text())
            assert_flat(report)
            # Even a paper beyond the former tail-count cap must pass strict.
            assert sum(x["status"] == "FAIL" and (x["value"] <= x["p2"] or x["value"] >= x["p98"])
                       for x in report["text_stats"]["comparisons"]) > 9
            assert run.returncode == 0 and not any(x["blocks_gate"] for x in report["checks"]), run
            assert "n=149" in md.read_text() and "Verdict" not in md.read_text()
            run = subprocess.run(cmd + ["--page-limit", "1"], cwd=ROOT, capture_output=True, text=True, timeout=45)
            hard = [x for x in json.loads(output.read_text())["checks"] if x["blocks_gate"]]
            assert run.returncode == 1 and len(hard) == 1 and hard[0]["id"] == "IN.page_limit"
            assert hard[0]["status"] == "Needs Revision" and hard[0]["priority"] == "High"


def test_v13_tail_policy():
    from paper_lint.checks import GOOD, IMPROVE, REVISION, writing_checks
    from paper_lint.writing_lint.reference import UPPER_ONLY

    stats = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
    pdf = ROOT / "data/corpus_pdfs/acl_2022_acl_long_110.pdf"
    assert {"sent_num_burst_rate", "sent_concept_overload_pct", "contrastive_frame_per_1000w"} <= UPPER_ONLY
    for key in UPPER_ONLY:
        low, = compare_against_reference({key: 0}, stats)
        assert low["status"] in {"PASS", "INFO"} and low["side"] == "OK" and "is_extreme" not in low, key
    if pdf.exists():
        paper = parse_paper_pdf(pdf)
        assert paper.is_two_col
        para = next(p for p in paper.paragraphs if p.zone == "main_core" and not p.is_list_item)
        paper.paragraphs = [para]
        for n in (18, 19, 24, 25):
            para.n_lines = n
            hits = [x for x in run_zlab_checks(paper)["findings"] if x["rule"] == "S.2"]
            assert bool(hits) == (n > 24), hits

        def feature(key, value):
            comparisons = compare_against_reference({key:value}, stats)
            row, = writing_checks(paper, dict(comparisons=comparisons, evidence={}))
            assert not row["blocks_gate"]
            return row

        for key in UPPER_ONLY - {"unexplained_acronym_rate"}:
            row = feature(key, 0)
            assert row["status"] == GOOD and ("≤P85" if key in TIGHT else "≤P90") in row["criterion"]
            assert feature(key, stats["all"][key]["max"] + 1)["status"] == REVISION
        for key in ("para_words_std", "sent_len_std", "mattr_100", "word_lm_h2", "para_local_coherence"):
            edge = IMPROVE if key == "para_local_coherence" else GOOD
            for q, status in [(5, IMPROVE), (10, edge), (15, GOOD), (85, GOOD), (90, edge), (95, IMPROVE)]:
                assert feature(key, stats["all"][key][f"p{q}"])["status"] == status
            assert feature(key, stats["all"][key]["min"] - 1)["status"] == REVISION


def assert_evidence(rows, data, markdown):
    import re

    def evidence(key, scope):
        row = rows[key]
        assert row["evidence_scope"] == scope, row
        assert row["where"] in markdown, row
        return row["where"]

    pairs = evidence("unseen_bigram_per_1000w", "section_attribution")
    assert "latency reduction (9)" in pairs and len(pairs.split(", ")) == 8
    for key, phrase in [
        ("spacy_inanim_trans_pct", "approaches → achieve (2)"),
        ("spacy_passive_pct", "executed (7)"),
        ("spacy_verb_mattr50", "lemmas used once"),
        ("echo_delta_pct", "Lowest TF-IDF cohesion"),
        ("aux_modal_alpha_pct", "Section values farthest from overall"),
    ]:
        where = evidence(key, "section_attribution")
        assert "§" in where and phrase in where, where
    assert re.search(r"§[.0-9]+ p\.\d+ ¶\d+", rows["echo_delta_pct"]["where"])
    for x in data["semantic"]["comparisons"]:
        assert x["localization"] == rows[x["key"]]["where"]
        assert all(v["s"] not in x["localization"] for v in x["examples"])
    entropy = evidence("word_lm_h2", "document")
    assert "§" in entropy and "Document-level distribution" in entropy
    for item in data["text_stats"]["evidence"]["top_surprising_sents"]:
        assert item["quote"] not in entropy
    for key in ("abstract_words", "SEC.balance", "SEC.footnotes", "SEC.conclusion"):
        assert "“" not in evidence(key, "document")
    for key in ("contrastive_frame_per_1000w", "modifier_stack_per_1000w", "L.9"):
        where = evidence(key, "point")
        expected = sum(f["rule"] == key for f in data["raw_findings"]) if key == "L.9" else 6
        assert expected >= 6 and where.count("p.") == expected and where.count("**") == 2 * expected, where
    assert "**Action-level probability calibration plot**" in evidence("semantic_caption_noun_stack", "point")
    assert "**due to the fact that**" in evidence("L.1", "point")


def test_v13_corpus_and_checks():
    import hashlib
    import csv
    from paper_lint.checks import WRITING, GOOD, IMPROVE, HIGH_FEATURES
    from paper_lint.writing_lint import METRIC_SPECS

    specs = " ".join(WRITING.values()).split()
    assert len(specs) == len(set(specs))
    assert set(specs) == {k for k, _, _, mode in METRIC_SPECS if mode == "fidelity"}
    stats = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
    meta = stats["meta"]
    assert meta["slice_counts"] == dict(all=149, ml=115, nlp=34, acl_award=34, iclr_oral=28, two_col_ai=71, systems=22, all_venues=171)
    assert meta["dropped_parse"] == 0 and meta["parsed_valid"] == 149
    assert len(stats["local"]["two_word_share"]) == 149
    from paper_lint.semantic_lint import read_reference
    for scope, n in meta["slice_counts"].items():
        assert set(read_reference(scope, n)) == {
            "spacy_inanim_trans_pct", "spacy_verb_mattr50", "spacy_passive_pct"
        }
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    manifest = [p for p in papers if p["venue"] not in {"OSDI","NSDI"}]
    systems = [p for p in papers if p["venue"] in {"OSDI","NSDI"}]
    assert len(papers) == 171 and len(systems) == 22
    with (ROOT / "data/ref_semantic_systems.csv").open() as stream:
        assert [r["id"] for r in csv.DictReader(stream)] == [p["id"] for p in systems]
    assert len(manifest) == 149 and all(p["venue"] not in {"OSDI","NSDI"} for p in manifest)
    with (ROOT / "data/ref_papers_metrics.csv").open() as stream:
        assert [r["id"] for r in csv.DictReader(stream)] == [p["id"] for p in manifest]
    with (ROOT / "data/ref_semantic_metrics.csv").open() as stream:
        assert [r["id"] for r in csv.DictReader(stream)] == [p["id"] for p in manifest]
    counts = stats["local"]["phrase_papers"]
    assert len(counts) == 105 and counts["of the"] == 135 and counts["in the"] == 106
    assert counts.get("so that", 0) == 0 and len(HIGH_FEATURES) == 14
    pdf = ROOT / "data/corpus_pdfs/acl_2022_acl_long_110.pdf"
    if pdf.exists():
        with tempfile.TemporaryDirectory() as td:
            md, out = Path(td) / "paper.md", Path(td) / "paper.json"
            cmd = [sys.executable, "-m", "paper_lint.cli", str(pdf), "--out", str(md), "--json", str(out)]
            subprocess.run(cmd + ["--strict"], cwd=ROOT, check=True, timeout=90)
            data = json.loads(out.read_text())
            assert_flat(data)
            added = {"LA.1b", "SEC.balance","SEC.conclusion","SEC.rw_distinct_cites","SEC.footnotes",
                     "LEX.pre2023_missing","LEX.modern_overused","LEX.abstract_framing",
                     "SEC.heading_style","FG.full_width_only","TB.multi_theme","TB.layout_density","FG.covered"}
            rows = {x["id"]: x for x in data["checks"]}
            from paper_lint.patterns import DESCRIPTIONS
            patterns = DESCRIPTIONS.keys() - {"click.main_leak"}
            assert rows.keys() & DESCRIPTIONS.keys() == patterns
            assert all(not rows[k]["blocks_gate"] and rows[k]["where"] in md.read_text() for k in patterns)
            from markdown_it import MarkdownIt
            rendered = MarkdownIt().render(md.read_text())
            assert "**" not in rendered
            assert "p.3 <strong>as the user utters it, so" in rendered
            assert "10/462 extracted caption tokens" in rows["capvoice.both_reference_rate"]["where"]
            assert "7/184" in rows["reader_cue_sent_pct"]["where"]
            assert "74/259" in rows["spacy_noun_subject_verb_pct"]["where"]
            assert "10 explicit + 2 inline" in rows["explicit_example_share"]["where"]
            from paper_lint.visual_checks import RULES
            assert len(RULES) == 27 and RULES.keys() <= rows.keys()
            assert all(not rows[k]["blocks_gate"] for k in RULES)
            from paper_lint.extensions import TEXT, VISUAL
            extra = TEXT.keys() | VISUAL.keys()
            assert len(extra) == 13
            assert rows.keys() & extra == extra - {"review.collision"}
            assert "Appendix" in rows["TB.narrow_fill"]["where"]
            assert "0/2 wraps" in rows["route.third"]["where"]
            assert all(not rows[k]["blocks_gate"] for k in rows.keys() & extra)
            assert rows["body_nn100"]["evidence_scope"] == "document"
            assert rows["distinct_hyp2"]["evidence_scope"] == "point"
            assert rows["FG.covered"]["status"] == IMPROVE
            assert "Fig. 6, p.8" in rows["FG.covered"]["where"]
            assert "prefix with full-to-graph marker" in rows["FG.covered"]["where"]
            expanded = {"FG.4", "FG.6", "FG.8", "LA.4", "F.4"}
            assert expanded <= rows.keys()
            assert len(rows.keys() - extra - added - patterns - RULES.keys() - expanded) == 60 and data["summary"]["high"] > 0
            assert all(not rows[k]["blocks_gate"] for k in added)
            assert all(rows[k]["priority"] == "Mid" for k in added - {"LA.1b"})
            assert rows["LA.1b"]["priority"] == "High" and rows["LA.1b"]["status"] == "Needs Revision"
            assert_evidence(rows, data, md.read_text())
            layout = rows["TB.layout_density"]
            assert layout["status"] == IMPROVE and "first p.3 (Δ+4)" in layout["where"]
            table, *appendix_tables = data["raw_metrics"]["table_layout"]
            assert table["zone"] == "main_core"
            assert [(t["number"], t["first_page"], t["zone"]) for t in appendix_tables] == [
                ("2", 13, "appendix"), ("3", 13, "appendix"), ("4", 16, "appendix")]
            assert table["page"] == 7 and table["numbers"] == 12 and "Table 1" in table["quote"]
            assert table["columns"] == "single" and 0 < table["ink_pct"] < 100
            assert table["reference"]["ink_pct"]["n"] == sum(map(len, stats["table_layout"].values())) - 1
            assert layout["where"].replace("\n", "  \n  ") in md.read_text()
            assert "utter- / ance." in rows["LA.1b"]["where"]
            assert "Ta- / ble 2." in rows["LA.1b"]["where"]
            assert "16 marked notes" in rows["SEC.footnotes"]["value_and_range"]
            assert "9 distinct works" in rows["SEC.rw_distinct_cites"]["value_and_range"]
            assert "115 words" in rows["SEC.conclusion"]["value_and_range"]
            assert "3/9 full" in rows["FG.full_width_only"]["value_and_range"]
            assert rows["LEX.abstract_framing"]["status"] == IMPROVE
            assert "TERM.label_consistency" not in rows
            assert data["semantic"]["status"] == "OK" and not data["semantic"]["missing"]
            assert data["semantic"]["caption_hits"] == ["Figure 8 p.9 “Action-level probability calibration plot”",
                    "Appendix · Figure 11 p.15 “Utterance word voice duration distribution”"]
            assert {c["id"]: c["priority"] for c in data["checks"]
                    if c["id"].startswith(("spacy_", "semantic_"))} == {
                "spacy_inanim_trans_pct": "High", "spacy_verb_mattr50": "Mid",
                "spacy_passive_pct": "Mid", "semantic_caption_noun_stack": "Mid",
                "spacy_noun_subject_verb_pct": "High",
            }
            assert next(x for x in data["checks"] if x["id"] == "table_row_parens")["status"] == GOOD
            assert data["paper"]["sha256"] == hashlib.sha256(pdf.read_bytes()).hexdigest()
            assert "Layer" not in md.read_text() and "**Good**" in md.read_text()
            checks = {x["id"]:x for x in data["checks"]}
            assert checks["FG.shadow_gradient"]["status"] in {GOOD, IMPROVE}
            assert "ACL P" in checks["FG.font_size"]["value_and_range"]
            assert "Figure" in checks["FG.font_size"]["where"] and data["raw_metrics"]["figure_fonts"]
            assert "naming_two_word_share" in checks and "bits" in checks["naming_rarest_labels"]["where"]
            assert "p." in checks["local_phrase_burst"]["where"]
            assert not any(x["blocks_gate"] for x in checks.values())
            assert checks["FG.font_size"]["priority"] == "High"
            assert checks["local_phrase_burst"]["priority"] == "Mid"
            assert all(counts.get(q[1], 0) < .05 * 149 for q in data["raw_metrics"]["local_phrase_burst"])
            assert all(x["priority"] == "High" for x in checks.values() if x["title"] in HIGH_FEATURES)
            run = subprocess.run(cmd + ["--all", "--semantic", "--compare-prev", str(out)], cwd=ROOT, timeout=90)
            assert run.returncode == 0
            text = md.read_text()
            assert "<details>" not in text and "P15–P85" not in text and "Verdict" not in text
            result = json.loads(out.read_text())
            assert result["diff_prev"] == {"metrics": {}, "counts": dict(high=0, mid=0, good=0)}
            assert result["checks"] == data["checks"]
            for row in data["checks"]:
                assert row["criterion"] in text and row["suggestion"] in text


def test_v13_pdf_localization():
    import pymupdf as pm
    from paper_lint.figure_lint.profile import effects
    from paper_lint.local import phrase_bursts, naming_stats, measure_labels
    from paper_lint.pdf_parser import FigureRegion, TableItem
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "paper.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((30,40),"Sample")
            resources = int(doc.xref_get_key(page.xref, "Resources")[1].split()[0])
            doc.xref_set_key(resources, "Shading", "<< /G << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 200 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >> /Extend [true true] >> >>")
            doc.update_stream(page.get_contents()[0], b"q 10 650 150 100 re W n /G sh Q")
            page.draw_rect((202,92,302,132), fill=(0,0,0), fill_opacity=.4)
            page.draw_rect((200,90,300,130), fill=(1,1,1))
            page.insert_text((210,105),"Encoder",fontsize=8)
            page.insert_text((210,118),"Tiny",fontsize=4)
            doc.save(path)
        with pm.open(path) as doc:
            page = doc[0]
            paths = page.get_drawings()
            assert effects(page, pm.Rect(0,70,170,210), paths) == ["gradient"]
            assert effects(page, pm.Rect(180,70,320,210), paths) == ["offset shadow"]
            assert not effects(page, pm.Rect(350,70,450,210), paths)
        para = SimpleNamespace(zone="main_core", section="Setup", page_start=1, page_end=2,
                               leadin_text="First step", inline_bold_phrases=["First step"],
                               italic_phrases=["Another term"], text="", line_pages=[1]*4+[2]*3,
                               line_texts=["We also compare Smith et al. (In the year, 2021)."]*7)
        paper = SimpleNamespace(path=path, body_size=10, paragraphs=[para],
                                sections=[dict(title="1 Setup", zone="main_core", page=1)],
                                tables=[TableItem(1,"main_core",2,2,4,2,(0,0,1,1),"2",row_labels=["Our model"])],
                                figure_regions=[FigureRegion(1,"main_core","3",2,0,[],(180,70,320,210))])
        labels, fonts = measure_labels(paper)
        assert set(labels) == {"setup","first step","another term","our model","encoder","tiny"}
        assert fonts[0]["ratio"] == .8 and fonts[0]["text"] == "Tiny" and fonts[0]["minimum"] == 4
        assert [x[:3] for x in phrase_bursts(paper)] == [(1,"we also",4)]
        para.line_texts = ["For example, one observation is useful. In Section 3 we compare approaches."] * 7
        assert [x[:3] for x in phrase_bursts(paper)] == [(1,"for example",4)]
        own = {w:1 for k in labels for w in k.split()}
        share, scores = naming_stats(labels, dict(own, encoder=10), True)
        assert share == 50 and scores == naming_stats(labels, {"encoder":9}, False)[1]
        assert "Encoder" in scores[-1][1]


def semantic_regressions():
    from paper_lint.semantic_lint.model import nlp, measure, verb_evidence
    from paper_lint.semantic_lint.captions import caption_hits
    from paper_lint.pdf_parser import CaptionItem
    from types import SimpleNamespace

    sentences = [f"We compare the data from all {i} models on this task." for i in range(410)]
    paras = [("Method", 1, sentences, " ".join(sentences))]
    first = measure(paras)
    assert first == measure(paras)
    assert {v["i"] for v in first[1]} == set(range(410))
    assert [v["lemma"] for v in first[1]] == ["compare"] * 410
    assert math.isclose(first[0]["spacy_verb_mattr50"], 1 / 50, rel_tol=1e-15)
    assert first[0]["spacy_passive_pct"] == 0
    assert verb_evidence(first[1])["spacy_inanim_trans_pct"] == []
    acl = ROOT / "data/corpus_pdfs/acl_2022_acl_long_110.pdf"
    if acl.exists():
        paper = parse_paper_pdf(acl)
        assert caption_hits(paper, nlp) == ["Figure 8 p.9 “Action-level probability calibration plot”",
                    "Appendix · Figure 11 p.15 “Utterance word voice duration distribution”"]
        split = [c for c in paper.captions if "P REFIX T O G RAPH" in c.text]
        assert len(split) >= 3 and all("PREFIXTOGRAPH" in c.semantic_text for c in split)
    text = ["The model predicts the next token from its context.",
            "We compare the measured scores across the two tasks.",
            "The estimates converge slowly as the sample size increases.",
            "The samples were collected from the same two sites."]
    metrics, verbs = measure([("Results", 1, text, " ".join(text))])
    e = verb_evidence(verbs)
    assert e["spacy_inanim_trans_pct"] and e["spacy_passive_pct"]
    assert all(v["inanim"] and v["trans"] for v in e["spacy_inanim_trans_pct"])
    assert all(v["passive"] and v["s"] == text[-1] for v in e["spacy_passive_pct"])
    assert metrics["spacy_passive_pct"] == 100 / len(verbs)
    assert len(e["spacy_verb_mattr50"]) == 2
    caps = [CaptionItem(kind, "4", "main_core", 2, "Startup rule-following pilot.", (1,1,2,2))
            for kind in ("figure","table")]
    assert caption_hits(SimpleNamespace(captions=caps), nlp) == [
        f"{kind} 4 p.2 “Startup rule-following pilot”" for kind in ("Figure","Table")]


def test_section_and_framing_rules():
    from paper_lint.checks import framing_checks, section_checks, GOOD, IMPROVE, REVISION
    from paper_lint.sections import role, citation_keys
    from paper_lint.visuals import themes, label_differences

    from paper_lint.sections import balance_sample, imbalance
    from paper_lint.pdf_parser import CaptionItem

    baseline = json.loads((ROOT / "paper_lint/data/ref_stats.json").read_text())
    stats = baseline["all"]
    table_ref = baseline["local"]["table_performance"]
    assert table_ref == {"present": 32, "n": 76}
    assert POST_CONCL_RE.match("Acknowledgments and Disclosure of Funding")
    assert POST_CONCL_RE.match("Acknowledgements and Funding Transparency Statement")
    assert balance_sample([{"Method": 1}, {"Method": 2}, {"Method": 3}]) == [4.2857, 0, 4.2857]
    for name in baseline["meta"]["slice_counts"]:
        group = baseline[name]
        assert 0 < group["section_imbalance"]["p85"] < group["section_imbalance"]["p95"]
        assert imbalance({"Introduction": 100}, group) > group["section_imbalance"]["p95"]
    assert stats["section_imbalance"]["n"] == 149
    values = {"Conclusion": stats["Conclusion"]["p50"], "conclusion_words": 999, "conclusion_paragraphs": 99}
    conclusion, = section_checks(values, {"Conclusion": "Conclusion"}, stats)
    assert conclusion["id"] == "SEC.conclusion" and conclusion["status"] == GOOD
    values.update(Introduction=stats["Introduction"]["p50"], Conclusion=100)
    balance, conclusion = section_checks(values, {"Conclusion":"Conclusion", "Introduction":"Intro"}, stats)
    assert balance["status"] == GOOD and "Conclusion" not in balance["where"]
    assert conclusion["status"] == REVISION
    sample = ROOT / "data/corpus_pdfs/neurips2022_spotlight_31c5c1bb.pdf"
    if sample.exists():
        from paper_lint.sections import measure_sections

        parsed = parse_paper_pdf(sample)
        measured, _ = measure_sections(parsed)
        assert measured["conclusion_words"] == 125 and measured["conclusion_paragraphs"] == 2
        assert measured["Conclusion"] == round(12500 / 3794, 4)
        assert any(p.zone == "post_conclusion" and "would like to thank" in p.text for p in parsed.paragraphs)
    assert role("2.1 Prior Work") == "Related Work"
    assert role("3. Methods") == "Method" and role("4. Experiments") == "Experiments"
    assert role("Background") is None
    assert list(section_checks({}, {}, stats)) == []
    values = {"footnote_count": 0, "footnote_share": 0}
    assert next(section_checks(values, {"notes": "Main"}, stats))["status"] == GOOD
    for q, status in [("p85", GOOD), ("p95", IMPROVE), ("max", REVISION)]:
        (row,) = section_checks(
            {"rw_distinct": stats["rw_distinct"][q]}, {"rw": "PDF", "Related Work": "2"}, stats
        )
        assert row["status"] == status and "≤P85" in row["criterion"]
    assert themes(["Accuracy % Wall (s) Cost ($)"])
    assert themes(["Model Accuracy", "A 1", "B 2", "Model Accuracy"])
    assert themes(["(a) Timing", "Data", "(b) Costs"])
    assert themes(["Setup Accuracy", "A 1", "B 2", "Setup Time"])
    assert not themes(["(a) 1.3", "(b) 4.3", "(c) 3.1"])
    assert not themes(["Model Accuracy", "A 1", "B 2", "C 3"])
    assert list(label_differences(["Test case failures"], "Test case counts by system"))
    assert not list(label_differences(["Test case failures"], "Test case failure by system"))
    assert not list(label_differences(["All tasks scores"], "All tasks passing the test"))
    pdf = ROOT / "data/corpus_pdfs/acl_2022_acl_long_110.pdf"
    if pdf.exists():
        paper = parse_paper_pdf(pdf)
        import pymupdf as pm
        from paper_lint.checks import visual_checks

        # Insert distinct budget spellings into printed regions of a real paper.
        with tempfile.TemporaryDirectory() as td, pm.open(pdf) as doc:
            table, figure = paper.tables[0], paper.figure_regions[0]
            for region, label in [(table, "Task review (/10)"), (figure, "Task reviewing (10)")]:
                x, y, _, _ = region.bbox
                doc[region.page - 1].insert_text((x + 5, y + 12), label, fontsize=8)
            path = Path(td) / "labels.pdf"
            doc.save(path)
            paper.path = str(path)
            labels = [x for x in visual_checks(paper) if x["id"] == "TERM.label_consistency"]
            assert len(labels) == 1 and "Task review (/10)" in labels[0]["where"]
            assert "Task reviewing (10)" in labels[0]["where"] and not labels[0]["blocks_gate"]
        paper.citation_style = "numbered"
        assert citation_keys(paper, "[1, 3–5] and [3]") == {1, 3, 4, 5}
        p = next(p for p in paper.paragraphs if p.zone == "main_core")
        paper.paragraphs = [p]
        p.text = "The container builds cleanly. We discuss performance respectively."
        paper.sections = [dict(page=4, title="4 Discussion and Conclusions", zone="main_core")]
        paper.abstract_text = "We evaluate a model. It reaches 90%."
        paper.captions = [CaptionItem("table","1","main_core",1,"Table 1: Results",(0,0,10,10))]
        rows = {x["id"]: x for x in framing_checks(paper, table_ref)}
        assert len(rows) == 4 and all(x["status"] == IMPROVE for x in rows.values())
        assert "44/76" in rows["LEX.pre2023_missing"]["value_and_range"]
        assert "The container builds cleanly." in rows["LEX.modern_overused"]["where"]
        assert "90%" in rows["LEX.abstract_framing"]["where"]
        p.text = "Results for performance and differences appear in the container."
        assert all(x["status"] == GOOD for x in list(framing_checks(paper, table_ref))[:2])


def test_measured_bottom_gap():
    import pymupdf as pm
    from paper_lint.zlab_lint import run_zlab_checks

    with tempfile.TemporaryDirectory() as td:
        for gap in (0, 2.4, 2.5, 3.7):
            path = Path(td) / f"columns-{gap}.pdf"
            with pm.open() as doc:
                for i in range(1, 5):
                    page = doc.new_page(width=595, height=842)
                    if i == 1:
                        page.insert_text((60, 70), "Abstract", fontsize=14)
                        page.insert_text((60, 90), "We study language modeling.", fontsize=11)
                        page.insert_text((60, 125), "1 Introduction", fontsize=14)
                    # The last baseline fits but the text box extends below 92% of page height.
                    for x in (60, 315):
                        last = 773 - (gap * 14 if i == 4 and x == 315 else 0)
                        for j in range(20):
                            page.insert_text((x, last - 14 * (19 - j)),
                                             f"Experiment {i}.{j} shows how the model learns.", fontsize=11)
                page = doc.new_page(width=595, height=842)
                page.insert_text((60, 75), "References", fontsize=14)
                page.insert_text((60, 95), "[1] A paper on language modeling.", fontsize=11)
                doc.save(path)
            paper = parse_paper_pdf(path)
            assert paper.is_two_col and paper.parse_integrity_ok and paper.main_core_end_page == 4
            assert paper.last_main_page_bottom_gap_lines == gap
            warnings = [x for x in run_zlab_checks(paper)["findings"] if x["rule"] == "SUB.1"]
            assert bool(warnings) == (gap >= 2.5)


def test_spelled_fold():
    import pymupdf as pm
    from paper_lint.checks import framing_checks

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "multipliers.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((60, 70), "Abstract", fontsize=14)
            page.insert_text((60, 90), "Scores improved fivefold. We used five-fold cross-validation.", fontsize=11)
            page.insert_text((60, 125), "1 Introduction", fontsize=14)
            page.insert_text((60, 155), "Our contributions are twofold, threefold or four-fold. We use k-fold CV.\n"
                             "We tested six-fold, sevenfold, eightfold, nine-fold and tenfold increases.\n"
                             "The protocol uses tenfold CV and five-fold stratified cross validation.", fontsize=11)
            page = doc.new_page()
            page.insert_text((60, 70), "References", fontsize=14)
            page.insert_text((60, 100), "[1] Fivefold improvement in machine learning.", fontsize=11)
            doc.save(path)
        paper = parse_paper_pdf(path)
        fold, = [r for r in framing_checks(paper, {}) if r["id"] == "LEX.spelled_fold"]
        assert fold["priority"] == "Mid" and fold["status"] == "Can Be Improved"
        assert fold["evidence_scope"] == "point" and not fold["blocks_gate"]
        assert "p.1 Abstract" in fold["where"] and "1 Introduction" in fold["where"]
        assert fold["value_and_range"] == "6 multipliers"
        for word in ("fivefold", "six-fold", "sevenfold", "eightfold", "nine-fold", "tenfold"):
            assert fold["where"].count(f"**{word}**") == 1
        assert "5×" in fold["suggestion"] and "10×" in fold["suggestion"]


def test_split_table_mentions():
    from dataclasses import replace
    from paper_lint.layout import first_mentions
    from paper_lint.table_layout import measure_tables

    for name, page, gap in [("acl_2022_naacl_main_10", 4, 0), ("neurips2023_5a5a2f338b", 5, 1)]:
        pdf = ROOT / "data/corpus_pdfs" / (name + ".pdf")
        if pdf.exists():
            paper = parse_paper_pdf(pdf)
            table = next(t for t in measure_tables(paper) if t["number"] == "2")
            assert (table["first_page"], table["offset"]) == (page, gap), table
            assert "Table 2." in table["quote"]
            a, b = next((a, b) for a, b in zip(paper.paragraphs, paper.paragraphs[1:])
                        if a.text.endswith("in Table") and b.text.startswith("2."))
            key = ("table", "2")
            assert first_mentions([replace(a, text="See Tab."), b])[key][0] == page
            assert key not in first_mentions([a, replace(b, section="Next section")])
            assert key not in first_mentions([a, replace(b, page_start=page + 1, page_end=page + 1)])


def test_table_layout_density():
    import pymupdf as pm
    from paper_lint.pdf_parser import find_table_and_figure_regions
    from paper_lint.checks import GOOD, IMPROVE, table_layout_check
    from paper_lint.layout import collect_mentions

    mentions = {}
    collect_mentions(mentions, 3, "See Ta- bles 1–3, 5 and 7 for scores.")
    collect_mentions(mentions, 6, "See Table 2.")
    assert set(mentions) == {("table", str(i)) for i in (1, 2, 3, 5, 7)}
    assert mentions["table", "2"] == (3, "See Tables 1–3, 5 and 7 for scores.")

    with pm.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((75, 100), "Table 1: Scores", fontsize=10)
        for x, name, value in [(80, "Method", "Baseline"), (180, "Score", "1.3")]:
            page.insert_text((x, 120), name, fontsize=9)
            page.insert_text((x, 143), value, fontsize=9)
        for y in (124, 126, 153):
            page.draw_line((75, y), (291, y))
        for y in (180, 251):
            page.draw_line((95, y), (282, y))
        page.insert_text((75, 270), "Figure 1: Plot", fontsize=10)
        table, = find_table_and_figure_regions(page, 10, True)[2]
        assert "Method Score" in table.header_text and table.number_count == 1
        assert table.bbox[1] < 120 and table.bbox[3] == 153

    # Exercise the actual two-column and single-column PDFs if installed.
    for suffix, page, two, num, top, bottom in [
        ("icml2023_44d8281512", 7, True, "3", 119, 481),
        ("neurips2022_spotlight_d1f0994a", 10, False, "2", 95, 248),
        ("acl2023_7f18b86976", 7, True, "3", 70, 129),
        ("neurips2022_spotlight_78fd3495", 7, False, "1", 521, 538),
        ("iclr2023_923424a492", 7, False, "8", 117, 218),
        ("iclr2021_oral_50d95850", 9, False, "2", 158, 708),
    ]:
        path = ROOT / "data/corpus_pdfs" / (suffix + ".pdf")
        if path.exists():
            with pm.open(path) as doc:
                tables = find_table_and_figure_regions(doc[page - 1], 11 if suffix.startswith("acl") else 10, two)[2]
                box = next(t.bbox for t in tables if t.caption_num == num)
                assert abs(box[1] - top) < 2 and abs(box[3] - bottom) < 2, (suffix, box)

    reference = {"other": [dict(height_pct=i, area_pct=i, ink_pct=i) for i in range(101)]}
    sample = dict(number="1", page=2, first_page=3, offset=-1, quote="See Table 1.",
                  height_pct=10, width_pct=45, area_pct=5, ink_pct=99, columns="single", numbers=0)
    reference["self"] = [sample] * 3
    for changes, status in [
        ({}, GOOD), (dict(first_page=None, offset=None, quote=""), GOOD),
        (dict(offset=-2, first_page=4), IMPROVE), (dict(offset=2, first_page=1, page=3), IMPROVE),
        (dict(height_pct=96, area_pct=95, ink_pct=95), GOOD),
        (dict(height_pct=96, area_pct=96, ink_pct=10), IMPROVE),
        (dict(area_pct=75), GOOD), (dict(area_pct=76), IMPROVE),
    ]:
        t = dict(sample, **changes)
        check = table_layout_check([t], reference, "self")
        assert check["status"] == status and check["priority"] == "Mid" and not check["blocks_gate"]
        assert t["reference"]["area_pct"]["n"] == 101
        assert "0 numbers" in check["where"] and "ink" in check["where"]


def test_v15_measurements():
    from types import SimpleNamespace as Item
    from paper_lint.patterns import (
        COMMON, CUES, DESCRIPTIONS, EVENTS, LOW, Prose, evaluate, missing, numeric_table,
        overlap, panels, short_versions, structure, visuals,
    )
    from paper_lint.semantic_lint.model import measure
    import pymupdf as pm

    for key in DESCRIPTIONS:
        sample = list(range(101))
        if key in EVENTS:
            assert evaluate(key, 0, sample)[0] == "PASS"
            assert evaluate(key, 1, sample)[0] == "WARN"
        else:
            values = [10, 9, 5, 4, 100] if key in LOW else [90, 91, 95, 96, 0]
            assert [evaluate(key, v, sample)[0] for v in values] == ["PASS", "WARN", "WARN", "FAIL", "PASS"]
    from paper_lint.patterns import so_location

    assert Prose([]).results() == {}
    q = Item(zone="main_core", page_start=1, page_end=2, line_pages=[1, 2],
             line_texts=["As the project grows,", "so the same four operations can run."])
    sentence = " ".join(q.line_texts)
    across = Prose([("1", 1, [sentence], sentence)], Item(paragraphs=[q]))
    where = across.results()["comma_so_pct"][1]
    assert where == "p.2 “as the project grows, so the same four operations can”"
    q.line_texts = ["The project grows, so it changes.", "The project grows, so it expands."]
    assert so_location(q, ["project", "grows"]) == "pp.1–2"
    q.line_texts = []
    assert so_location(q, ["project", "grows"]) == "pp.1–2"
    sentences = [
        "Note that we can see the curves in Figure 1.",
        "For example, the models predict labels such as cats, so we check them.",
        "We use features that are easy to measure and which we can verify.",
    ]
    paras = [("1.1 Method", 2, sentences, " ".join(sentences))]
    prose = Prose(paras)
    measure(paras, prose.observe)
    values = prose.results()
    assert values["reader_cue_sent_pct"][0] == 200/3
    assert all(k in values["reader_cue_sent_pct"][1] for k in CUES)
    assert values["explicit_example_share"][0] == .5
    assert values["clause_openers"][0] == 3
    assert values["comma_so_pct"][0] == 100/3
    assert "models → predict" in values["spacy_noun_subject_verb_pct"][1]
    assert "§1 p.2" in values["explicit_example_share"][1]
    assert "explicit_example_share" not in Prose([("2", 2, ["https://example.org/e.g."], "")]).results()
    assert len(COMMON) == 160 and not COMMON.intersection({"performance", "result", "results", "model"})
    assert missing(["a"], 2) is None
    words = ["a", "a", "the", "x", "x", "a"]
    assert missing(words, 2)[0] == sum(len(COMMON - set(words[i:i+2])) for i in range(5))/5

    q = Item(text="Our contributions are threefold: (1) we build, (2) we run and (3) we test.",
             zone="main_core", page_start=1, page_end=2, section="1 Introduction", italic_chars=4, total_chars=80)
    paper = Item(paragraphs=[q], captions=[], main_core_end_page=8)
    assert structure(paper) == {"formula.all3": (1, "§1 · (1) we … (2) we … (3) we")}
    q.text = q.text.replace("(2) we", "(2) they") + " word" * 60
    paper.captions = [Item(zone="main_core", kind="figure", text="Our test", page=p) for p in (1, 7)]
    metrics = structure(paper)
    assert metrics["formula.all3"][0] == 0
    assert metrics["type.italic_peak60"][0] == .05
    assert "pp.1–2" in metrics["type.italic_peak60"][1]
    assert "2 detected caption blocks" in metrics["capvoice.both_reference_rate"][1]
    assert metrics["rh.spread_fig"][0] == .375
    assert metrics["capvoice.both_reference_rate"][0] == 50
    paper.captions[1].zone = "appendix"
    paper.captions[0].text = "Test"
    assert "rh.spread_fig" not in structure(paper)
    assert structure(paper)["capvoice.both_reference_rate"][0] == 0

    assert not short_versions(["A-1.1", "A-1.2", "A"])
    assert not short_versions(["Base-1.1", "Base-1.1", "Base"])
    assert short_versions(["1.1-Base", "1.2-Base", "Base"]) == ["Base (1.1, 1.2)"]
    assert numeric_table([["x", "1/2", "(3)"], ["y", "1", "4"]]) == ([], False)
    hits, multiple = numeric_table([["a", "1/2 (3/4)", "2"], ["b", "4", "5"]])
    assert multiple and hits == ["row 1 “1/2 (3/4)”"]
    assert numeric_table([["1", "1"], ["2", "1"]]) == ([], False)
    rect = pm.Rect(30, 30, 180, 120)
    items = [(1, pm.Rect(30, 700, 60, 710), 6), (2, rect, 6), (2, pm.Rect(30, 121, 60, 132), 6)]
    floats = {2: [("Table 3 p.2", rect)]}
    assert list(overlap({"cite.test": items}, floats, 10)) == ["Table 3 p.2 · 100.0% of box → cite.test p.6"]
    for bad in (items[1:], items[:2], [items[0], (2, pm.Rect(30, 30, 90, 120), 6), items[2]]):
        assert not list(overlap({"cite.test": bad}, floats, 10))

    with tempfile.TemporaryDirectory() as td, pm.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 45), "(a) First")
        assert not panels(page, rect, 10)
        page.insert_text((110, 45), "(b) Second")
        assert panels(page, rect, 10) == ["(a) First", "(b) Second"]
        page.insert_text((40, 160), "Abstract")
        page = doc.new_page()
        page.draw_rect((40, 33, 150, 80))
        page.insert_text((40, 105), "(a) First")
        page.insert_text((110, 105), "(b) Second")
        assert not panels(page, rect, 10)
        paper.path = str(Path(td) / "plot.pdf")
        doc.save(paper.path)
        paper.tables, paper.figure_regions = [], []
        paper.is_two_col, paper.abstract_text = True, "Sample abstract"
        paper.captions = [Item(num="1", kind="figure", zone="main_core", page=1, bbox=tuple(rect))]
        assert visuals(paper)["p1.above_abs"][0] == 1
        paper.captions[0].bbox = (30, 180, 180, 200)
        assert visuals(paper)["p1.above_abs"][0] == 0
        paper.is_two_col = False
        assert "p1.above_abs" not in visuals(paper)


def test_v15_reference():
    from paper_lint.patterns import DESCRIPTIONS, reference
    rows = reference("all", 149)
    assert len(reference("systems", 22)) == 22 and len(reference("all_venues", 171)) == 171
    assert sum(r["year"] < 2023 for r in rows) == 102
    assert set.union(*(set(r["values"]) for r in rows)) == DESCRIPTIONS.keys()
    assert all(sum(r["values"].get(k, 0) for r in rows) > 0 for k in (
        "panel.native_headed_count", "tbl.multiple_markbold", "click.main_leak"))
    assert sum(r["values"].get("panel.native_headed_count", 0) for r in rows if r["year"] < 2023) == 2
    assert sum(r["values"].get("click.main_leak", 0) for r in rows) == 1

    # The ACL control has no named citations. Also render a real link overlap.
    from markdown_it import MarkdownIt
    pdf = ROOT / "data/corpus_pdfs/icml2023_cc640555fc.pdf"
    if pdf.exists():
        md = subprocess.check_output([sys.executable, "-m", "paper_lint.cli", str(pdf)],
                                     cwd=ROOT, text=True, timeout=90)
        link = next(block for block in md.split("\n\n") if "`click.main_leak`" in block)
        assert "Table 1 p.6" in link and "**" not in MarkdownIt().render(link)


def test_v16_discourse():
    from types import SimpleNamespace as Item
    from markdown_it import MarkdownIt
    from paper_lint.discourse import (
        arc_comparison, comparison, location, profile, quote, results_placement,
    )
    from paper_lint.patterns import Prose, NEW
    from paper_lint.semantic_lint.model import measure, paragraphs

    from paper_lint.evidence import scope
    assert len(NEW) == 14
    assert {k for k in NEW if scope(k) == "point"} == {
        "call.double", "chapter1.name_para_k", "joint.sub_subject_every", "label.app_local",
        "eqfull.nocall_multi", "tvec.both_same_rounded_any", "bsig.dup_arxiv",
    }
    assert {k for k in NEW if scope(k) == "section_attribution"} == {
        "cover.eval_absent", "capref.figure_all_initial",
    }
    assert profile(["a"]*999) == {}
    assert profile(["a", "b", "b", "c"], 2) == {"a": 1/3, "b": 1, "c": 1/3}
    (gap, detail), sample = arc_comparison({"a": 1}, [{"a": 1, "b": 1}, {"a": 1}])
    assert math.isclose(gap, 100/3) and detail.endswith("b") and sample == [0, 50]
    assert comparison("Following previous work, we repeat the test.")
    assert comparison("Similar to their protocol, this test is blind.")
    assert not comparison("As shown in Figure 1, we do the following steps.")
    assert not comparison("The cases are as follows:")
    assert "**" not in MarkdownIt().render(quote("  two full words  "))

    def para(title, *lines):
        return Item(zone="main_core", text=" ".join(lines), section=title,
                    page_start=2, page_end=1+len(lines), line_texts=lines,
                    line_pages=list(range(2, 2+len(lines))))

    opening = para("1 Introduction", "Small classi- fiers have several advantages for testing new examples in our study.")
    examples = para("2 Experiments", "Figure 1 shows the same result as before, based on earlier work.",
                    "Every model predicts the next token with high confidence. "
                    "The model predicts a token from the same input. "
                    "Smith (Smith, 2022) may report a likely gain in Figure 2. "
                    "Appendix A provides the data. We cannot verify this.")
    paper = Item(citation_style="author_year", ref_numbers=set(), ref_raw_text="",
                 paragraphs=[opening, examples], sections=[{"zone": "appendix", "title": "A Details"}],
                 abstract_text="Small classifiers have several advantages for this task.")

    def run():
        paras = paragraphs(paper)
        prose = Prose(paras, paper)
        measure(paras, prose.observe)
        return prose.extended(paper)[0]

    values = run()
    assert values["chapter1.name_para_k"] == (6, "Abstract and 1 Introduction p.2 · **Small classifiers have several advantages for**")
    assert values["port.cli_syn_hv"][0] > 0
    assert values["cover.eval_absent"][0] == 0
    assert values["capref.figure_all_initial"][0] == .5
    assert values["compare.recovered_notheory_any"][0] > 0
    assert values["mark.body_possible"][0] > 0
    share, detail = values["choice.Body.literal.mw"]
    assert share == .5 and "can=1" in detail and "may=1" in detail and "would=0" in detail
    assert "p.3 **Every model predicts" in values["joint.sub_subject_every"][1]
    assert values["call.double"] == (1, "p.3 **Smith (Smith, 2022)**")
    assert "p.3 **Appendix A provides**" in values["label.app_local"][1]
    assert "3 sentences in 2 Experiments pp.2–3" in values["spacy_noun_subject_verb_pct"][1]
    assert "evaluation prose: 1, elsewhere: 0" in results_placement(paper)
    assert location(examples, "before. Every model") == "pp.2–3"
    assert location(examples, "missing text") == "pp.2–3"
    paper.sections.clear()
    assert "label.app_local" not in run()
    paper.paragraphs = [para("1 Introduction", "Smith (2022) has already shown the accuracy of this test for every model.")]
    values = run()
    assert values["port.cli_syn_hv"][0] == values["call.double"][0] == values["joint.sub_subject_every"][0] == 0
    assert not ({"cover.eval_absent", "label.app_local", "choice.Body.literal.mw",
                 "compare.recovered_notheory_any", "capref.figure_all_initial"} & values.keys())
    paper.paragraphs += [para("2 Evaluation", "The results suggest that all scores are stable.")]
    assert run()["cover.eval_absent"][0] == 1

    paper.sections = [{"zone": "main_core", "title": "4 Predictive Analysis"}]
    paper.paragraphs = [para("4 Predictive Analysis", "Usher (2018) studied this case."),
                        para("4.4 Results", "Scores are in the interval [0, 1] or the range [1, 2].")]
    assert run()["cover.eval_absent"] == (1, "4.4 Results: 0 citation matches")
    paper.paragraphs = [para("4.1 Distribution-free results", "Lemma 1 establishes the next bound.")]
    assert "cover.eval_absent" not in run()
    paper.paragraphs = [para("4.1 Theoretical Results", "We prove convergence.")]
    assert "cover.eval_absent" not in run()

    from paper_lint.discourse import citation_count
    paper.ref_raw_text = "[AB+21] A. Author and B. Author. 2021."
    assert citation_count(paper, "See [AB+21] and [CD18].") == 1
    assert citation_count(paper, "[1, 2] and [0, T]") == 0
    assert citation_count(paper, "Usher (2018) and Liu et al. (2019)") == 2
    paper.ref_raw_text = "[SK18] Smith and King. 2018.\n[Ste20] Stern. 2020."
    assert citation_count(paper, "See [SK18, Ste20].") == 1
    assert citation_count(paper, "See [SK18; Ste20].") == 1
    assert citation_count(paper, "See [SK18] and [Ste20].") == 2
    assert citation_count(paper, "See [SK18, Unknown20] or [X19; Ste20].") == 0
    paper.ref_raw_text = "[1] First entry.\n[3] Third entry."
    assert citation_count(paper, "[1, 2] and [3]") == 0
    paper.ref_raw_text = "\n".join(f"[{i}] Study {i}." for i in range(1, 6))
    assert citation_count(paper, "See [1, 2] and [3-5].") == 2
    assert citation_count(paper, "interval [1, 2], [0, 1], [6], [3-6]") == 0
    paper.citation_style = "numbered"
    assert citation_count(paper, "Previous methods [1] and [2] also report this effect.") == 2
    assert not paper.ref_numbers
    paper.ref_numbers = {1, 2, 3, 5}
    assert citation_count(paper, "See [1, 2] and [1–3, 5].") == 2
    assert citation_count(paper, "[0, 1] [0, T] [1–5] [6] [5–2] [2, 7]") == 0
    assert citation_count(paper, "interval [1, 2] and x ∈ [2, 3]") == 0


def test_v16_pdf():
    from types import SimpleNamespace as Item
    import pymupdf as pm
    from paper_lint.proofreading import equations, bibliography, vectors

    def table(n, *rows):
        return Item(zone="main_core", page=n+1, caption_num=n, cell_rows=rows)

    first = ["Name", "1.20", "2.30"]
    second = ["Other", "1.2", "2.3"]
    key = "tvec.both_same_rounded_any"
    assert vectors([table(1, first, second)])[key][0] == 1
    hit, detail = vectors([table(1, first), table(2, first)])[key]
    assert hit and "Table 1 p.2" in detail and "Table 2 p.3" in detail and "1.20, 2.30" in detail
    assert not vectors([table(1, first + ["± 1"], second + ["± 2"])])
    assert not vectors([table(1, ["A","2","2"], ["B","2","2"])])
    assert not vectors([table(1, first, ["Other", "1.20%", "2.30"])])[key][0]

    paper = Item(main_core_end_page=1, is_two_col=False)
    key = "eqfull.nocall_multi"
    with pm.open() as doc:
        page = doc.new_page()
        page.insert_text((450, 100), "a = b (1)")
        assert equations(paper, doc) == {}
        page.insert_text((450, 150), "x = y (2)")
        hit, detail = equations(paper, doc)[key]
        assert hit and "(1) p.1" in detail and "(2) p.1" in detail
        appendix = doc.new_page()
        appendix.insert_text((60, 90), "Appendix A. See Equation (2).")
        assert equations(paper, doc)[key][0] == 0
        entries = ["A. Smith. First title. arXiv:2001.01234v2", "B. Liu. Other. arXiv:2001.01234"]
        for i, text in enumerate(entries):
            doc[i].insert_text((60, 260), text)
        count, detail = bibliography(entries, doc)["bsig.dup_arxiv"]
        assert count == 1 and "2001.01234" in detail and "entry 1 p.1" in detail and "entry 2 p.2" in detail
        assert bibliography([entries[0]*2], doc)["bsig.dup_arxiv"][0] == 0
        originals = ["K. Clark. 2019a. What does bert look at? arXiv:1906.04341",
                     "K. Clark. 2019b. What does bert look at? arXiv:1906.04341"]
        for i, text in enumerate(originals):
            doc[i].insert_text((60, 300), text)
        scrambled = [text.replace("bert look", "bert arXiv look") for text in originals]
        count, detail = bibliography(scrambled, doc)["bsig.dup_arxiv"]
        assert count == 1 and "1906.04341" in detail and "bert" not in detail
        assert "entry 1 p.1 **K. Clark. 2019a**" in detail
        assert "entry 2 p.2 **K. Clark. 2019b**" in detail
        page = doc.new_page()
        page.insert_text((70, 120), "1")
        page.insert_link({"kind": pm.LINK_GOTO, "page": 0, "from": pm.Rect(68,105,81,124), "to": pm.Point(450,100)})
        with pm.open(stream=doc.tobytes(), filetype="pdf") as saved:
            assert equations(paper, saved)[key][1].endswith("none")


def test_v16_rendered_reports():
    from markdown_it import MarkdownIt
    from paper_lint.patterns import NEW

    # Private drafts are never bundled. Audit every locally generated preview.
    directory = ROOT / "reports/v16_preview"
    for path in directory.glob("*_v16.md"):
        html = MarkdownIt().render(path.read_text())
        assert "**" not in html, path
        result = json.loads(path.with_suffix(".json").read_text())
        assert_flat(result)
        assert all(not x["blocks_gate"] for x in result["checks"] if x["id"] in NEW)
        rows = {x["id"]: x for x in result["checks"]}
        assert "Longest pure" in rows["spacy_noun_subject_verb_pct"]["where"]
        assert "result(s)" in rows["LEX.pre2023_missing"]["where"]


def test_v17_geometry():
    import pymupdf as pm
    import numpy as np
    from paper_lint.visual_checks.geometry import (
        text, vertical_em, rules, footnotes, header_tax, bands, headings,
    )
    from paper_lint.visual_checks.figures import palette, drift, double_arrows
    from paper_lint.visual_checks.axes import native, raster_frames

    assert abs(vertical_em(math.sqrt(102), 10.2) - 10) < 1e-7
    with pm.open() as doc:
        page = doc.new_page()
        col = pm.Rect(70, 70, 290, 770)
        page.draw_line((70, 735), (254, 735), width=.4)
        page.insert_text((72, 741), "1", fontsize=6)
        page.insert_text((78, 746), "A small note with a raised marker.", fontsize=9)
        paths = page.get_drawings()
        assert paths[0]["rect"].is_empty
        lines = list(rules(paths))
        assert len(lines) == 1 and lines[0][2] - lines[0][0] == 184
        spans = list(text(page))
        assert footnotes(col, spans, lines, 11, False) == 1
        # Reject a fraction bar and a table bottom rule without a raised marker.
        assert not footnotes(col, spans, [(112, 735, 156, .4)], 11, False)
        assert not footnotes(col, spans[1:], lines, 11, False)
        page = doc.new_page()
        for y in [70, 90, 135]:
            page.draw_line((70, y), (270, y), width=.9)
        for y, name, value in [(84, "Name", "Performance"), (105, "A", "25"), (120, "B", "18")]:
            page.insert_text((72, y), name, fontsize=10)
            page.insert_text((170, y), value, fontsize=10)
        rows = bands(list(text(page)), 2)
        assert .20 < header_tax(rows, 1, 10, 200) < .30
        assert len(list(rules(page.get_drawings()))) == 3
        page = doc.new_page()
        page.insert_text((70, 100), "2.3", fontname="hebo", fontsize=11)
        page.insert_text((100, 100), "A hanging heading", fontname="hebo", fontsize=11)
        page.insert_text((100, 114), "continued here", fontname="hebo", fontsize=11)
        page.insert_text((70, 136), "Body text starts below.", fontsize=11)
        (number, level, margin, gap), = headings(page, col, list(text(page)), 11)
        assert (number, level) == ("2.3", 2) and margin > 0 and 10 < gap < 18
        page = doc.new_page()
        page.draw_line((90, 120), (190, 120))
        for x, end in [(90, 95), (190, 185)]:
            page.draw_polyline([(end, 117), (x, 120), (end, 123)])
        paths = page.get_drawings()
        assert double_arrows(paths[:2]) == 0 and double_arrows(paths) == 1
        page = doc.new_page()
        page.draw_line((100, 100), (100, 130))
        page.draw_line((100, 130), (200, 130))
        for y in [100, 115, 130]:
            page.draw_line((97, y), (100, y))
            page.insert_text((89, y + 2), "5", fontsize=6)
        axes = native(col, page.get_drawings(extended=True), list(text(page)))
        assert len(axes) == 1 and axes[0][1] == "open" and abs(axes[0][2] - 6) < .01
        page.draw_rect((100, 100, 200, 130))
        axes = native(col, page.get_drawings(extended=True), list(text(page)))
        assert len(axes) == 1 and axes[0][1] == "box"
    rgb = np.full((150, 250, 3), 255, np.uint8)
    assert palette(rgb, 4) is None and drift([]) is None
    rgb[20:121, [20, 220]] = 0
    rgb[[20, 120], 20:221] = 0
    frames = []
    raster_frames(rgb, (0, 0), 2, [pm.Rect(0, 0, 125, 75)], frames)
    assert not frames
    rgb[35:110:20, 15:21] = 0
    rgb[120:126, 40:200:20] = 0
    raster_frames(rgb, (0, 0), 2, [pm.Rect(0, 0, 125, 75)], frames)
    assert len(frames) == 1 and frames[0][2] is None
    rgb[:70] = (180, 30, 40)
    a = palette(rgb, 4)
    rgb[:70] = (60, 90, 220)
    b = palette(rgb, 4)
    assert drift([a, a]) == 0 and drift([a, b]) > 25


def test_v17_visible_geometry():
    import pymupdf as pm
    from paper_lint.visual_checks.geometry import text, painted, rules
    from paper_lint.visual_checks.measure import measure

    with pm.open() as doc:
        page = doc.new_page()
        page.draw_line((70, 694), (257, 694), width=0.5, stroke_opacity=0)
        page.draw_rect((70, 695, 257, 696), color=None, fill=(0, 0, 0), fill_opacity=0)
        page.insert_text((71, 701), "1", fontsize=6, render_mode=3)
        page.insert_text((77, 705), "Invisible text.", fontsize=8, fill_opacity=0)
        assert not list(text(page))
        assert not list(painted(page.get_drawings()))
        assert not list(rules(page.get_drawings()))
        page.draw_rect((70, 720, 150, 750), color=(0, 0, 0), fill=(1, 0, 0), stroke_opacity=0)
        page.draw_rect((160, 720, 240, 750), color=(0, 0, 0), fill=(1, 0, 0), fill_opacity=0)
        fill, stroke = painted(page.get_drawings())
        assert fill["type"] == "f" and fill["color"] is None
        assert stroke["type"] == "s" and stroke["fill"] is None

    # Real PDF round trip, including an invisible OCR layer over a bitmap.
    with tempfile.TemporaryDirectory() as td, pm.open() as doc:
        bitmap = pm.Pixmap(pm.csRGB, (0, 0, 216, 144), False)
        bitmap.clear_with(245)
        for n in range(3):
            page = doc.new_page(width=612, height=792)
            for x in (70, 320):
                start = 90
                if n == 0 and x == 70:
                    page.insert_text((150, 75), "Abstract", fontname="hebo", fontsize=12)
                    page.insert_text((77, 95), "We measure probability in the experiment.", fontsize=10)
                    page.insert_text((70, 122), "1 Introduction", fontname="hebo", fontsize=12)
                    page.insert_text((70, 140), "probability", fontname="hebo", fontsize=10)
                    start = 153
                if n == 1 and x == 70:
                    page.insert_image((70, 67, 286, 211), pixmap=bitmap)
                    for pos, label in [(92, "(a) Baseline"), (198, "(b) Results")]:
                        page.insert_text((pos, 185), label, fontsize=6, fontname="hebo", render_mode=3)
                    page.insert_text(
                        (70, 225), "Figure 1: Measurements from the experimental runs.", fontsize=9
                    )
                    start = 252
                for y in range(start, 665 if x == 70 and n < 2 else 722, 13):
                    page.insert_text((x, y), "We compare several methods in this study.", fontsize=10)
            if n < 2:
                page.draw_line((70, 694), (257, 694), width=0.5, stroke_opacity=1 - n)
                page.insert_text((71, 701), "1", fontsize=6, render_mode=3 * n)
                page.insert_text(
                    (77, 705), "A note on implementation details.", fontsize=8, render_mode=3 * n
                )
        path = Path(td) / "visibility.pdf"
        doc.save(path)
        paper = parse_paper_pdf(path)
        assert paper.figure_regions and paper.abstract_text
        values, _, details = measure(paper)
        assert values["LY.abstract_bold"] == 0
        assert details["footnotes"]["pages"] == [1]
        assert values["LY.zero_footnotes"] == 1
        for key in ("FG.bold_sans_subpanel", "FG.multipanel_share", "face.heading_gap"):
            assert key not in values
        doc[0].insert_text((77, 108), "A visible result.", fontname="hebo", fontsize=10)
        positive = Path(td) / "visible.pdf"
        doc.save(positive)
        values, _, _ = measure(parse_paper_pdf(positive))
        assert 0 < values["LY.abstract_bold"] < 1


def test_v17_independent_frames():
    import numpy as np
    import pymupdf as pm
    from paper_lint.visual_checks.axes import native, raster_frames
    from paper_lint.visual_checks.figures import figure
    from paper_lint.visual_checks.geometry import text

    with pm.open() as doc:
        page = doc.new_page()
        crop = pm.Rect(66, 48, 290, 207)

        def frame(x, y, w, h):
            page.draw_quad(pm.Rect(x, y, x + w, y + h).quad, width=0.6)
            for k in range(3):
                xx, yy = x + k * w / 2, y + k * h / 2
                page.draw_line((x - 3, yy), (x, yy), width=0.5)
                page.draw_line((xx, y + h), (xx, y + h + 3), width=0.5)
                page.insert_text((x - 10, yy + 2), str(2 - k), fontsize=7)
                page.insert_text((xx - 2, y + h + 11), str(k), fontsize=7)
            page.draw_line((x + 2, y + h - 2), (x + w - 2, y + 2), width=1, color=(0.7, 0.1, 0.1))

        frame(90, 83, 173, 83)
        page.draw_rect((90.2, 83, 263, 166), width=0.6)  # second outline
        page.draw_rect((93, 142, 260, 164), width=0.6)  # legend above the x scale
        paths = page.get_drawings()
        assert paths[0]["items"][0][0] == "qu"
        assert not native(crop, paths[-1:], list(text(page)))
        # The quad alone must suffice, even without a second, rectangular outline.
        assert len(native(crop, paths[:-2], list(text(page)))) == 1
        axes = native(crop, paths, list(text(page)))
        assert len(axes) == 1 and axes[0][0].height == 83
        # A subrectangle sharing the outer scales is not an independent inset.
        page.draw_rect((90, 124.5, 263, 166), width=0.6)
        assert len(native(crop, page.get_drawings(), list(text(page)))) == 1
        frame(112, 96, 50, 25)
        values = {}

        def add(key, value, extra=""):
            values[key] = value

        _, frames = figure(page, crop, page.get_drawings(), list(text(page)), 9, [], add)
        assert frames == ["box", "box"]
        assert math.isclose(values["pxplot.panel_size"], 11.4872)
        assert 0 < values["pxplot.panel_spread"] < 1
        assert math.isclose(values["FG.squashed_subplot"], 25 / 7)

    rgb = np.full((250, 440, 3), 255, np.uint8)
    for x, y, right, bottom in [(20, 20, 420, 220), (100, 70, 240, 160)]:
        rgb[y:bottom+1, [x, right]] = 0
        rgb[[y, bottom], x:right+1] = 0
        rgb[y+15:bottom-10:20, x-5:x+1] = 0
        rgb[bottom:bottom+6, x+20:right-10:20] = 0
    frames = []
    raster_frames(rgb, (0, 0), 2, [pm.Rect(0, 0, 220, 125)], frames)
    assert [r.height for r, _, _ in frames] == [100, 45]


def test_v17_visual_reference():
    from markdown_it import MarkdownIt
    from paper_lint.visual_checks import RULES, peers, decision

    from paper_lint.report import _markdown_location
    padded = "Figure 2 p.3 **similarity ** · ** another label**"
    html = MarkdownIt().render(_markdown_location(padded))
    assert "**" not in html and "<strong>similarity</strong>" in html
    assert "<strong>another label</strong>" in html

    rows = json.loads((ROOT / "paper_lint/data/ref_visual.json").read_text())
    assert len(rows) == len({r["digest"] for r in rows}) == 149
    legacy = RULES.keys() - {"FG.tall_subplot"}
    assert len(legacy) == 26 and {k for r in rows for k in r["values"]} == legacy
    for columns, count in [(1, 54), (2, 48)]:
        group = [r for r in rows if r["year"] < 2023 and r["columns"] == columns]
        assert len(group) == count
        for key in legacy:
            pool = peers(rows, key, columns, "")
            assert pool == [r["values"][key] for r in group if key in r["values"]]
            if pool:
                target = next(r for r in group if key in r["values"])
                assert peers(rows, key, columns, target["digest"]) == pool[1:]
    assert not peers(rows, "TB.tiny_fullwidth", 1, "")
    for key, values in [("rhythm.space_drift", [9, 91]), ("FG.squashed_subplot", [9]),
                        ("pxplot.panel_size", [91])]:
        assert all(decision(key, v, list(range(101)))[0] for v in values)
        assert not any(decision(key, v, list(range(101)))[0] for v in (10, 90))
    for path in (ROOT / "reports/v17_preview").glob("*.md"):
        assert "**" not in MarkdownIt().render(path.read_text()), path
        if path.stem.endswith("_v17"):
            result = json.loads(path.with_suffix(".json").read_text())
            assert_flat(result)
            new = [x for x in result["checks"] if x["id"] in RULES]
            assert new and all(not x["blocks_gate"] and "2-column" in x["criterion"] for x in new)
            assert all(x["evidence_scope"] == "document" or "p." in x["where"]
                       for x in new if x["status"] != "Good")
    from paper_lint.visual_checks.measure import measure
    from paper_lint.visual_checks.geometry import _MATH_FONT
    for font in ("NCVTXN+CMBSY10", "CMMIB10", "MSBM10", "MSAM7", "EUFM10", "EUSB10",
                 "EURB10", "TXBSY", "PXBSY", "CambriaMath"):
        assert _MATH_FONT.search(font), font
    for font in ("NimbusRomNo9L-Medi", "URWPalladioL-Bold", "CMBX10"):
        assert not _MATH_FONT.search(font), font
    # Recover the split line with a bold method name, but exclude bold math variables.
    pdf = ROOT / "data/corpus_pdfs/acl_2021_acl_long_571.pdf"
    if pdf.exists():
        values, _, _ = measure(parse_paper_pdf(pdf))
        assert 0 < values["LY.abstract_bold"] < .01
    for name in ["neurips2020_oral_c7ee765f", "neurips2023_7360a91ab5",
                 "icml2021_oral_gao21d", "neurips2021_oral_5bbccb51"]:
        pdf = ROOT / f"data/corpus_pdfs/{name}.pdf"
        if pdf.exists():
            values, _, _ = measure(parse_paper_pdf(pdf))
            assert values["LY.abstract_bold"] == 0
    pdf = ROOT / "data/corpus_pdfs/acl2023_68f039d484.pdf"
    if pdf.exists():
        values, where, _ = measure(parse_paper_pdf(pdf))
        assert abs(values["FG.squashed_subplot"] - 8.389) < .01
        assert "Figure 6 p.8" in where["FG.squashed_subplot"]
        assert "75.22 pt" in where["FG.squashed_subplot"]
        assert "at least 3 frames" in where["FG.open_l_axes"]
    ambiguous = ROOT / "data/corpus_pdfs/acl_2022_naacl_main_361.pdf"
    if ambiguous.exists():
        values, _, _ = measure(parse_paper_pdf(ambiguous))
        assert "pxplot.panel_size" not in values
    pdf = ROOT / "data/corpus_pdfs/acl_2022_naacl_main_36.pdf"
    if pdf.exists():
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            subprocess.run([sys.executable, "-m", "paper_lint.cli", str(pdf), "--json", str(out),
                            "--out", str(out.with_suffix(".md"))], cwd=ROOT, timeout=120, check=True)
            result = json.loads(out.read_text())
            assert_flat(result)
            raw = result["raw_metrics"]
            assert raw["LY.abstract_bold"] == 0
            assert raw["LY.zero_footnotes"] == 0
            assert {1, 3, 4, 5} <= set(raw["visual_geometry"]["footnotes"]["pages"])
            assert "**" not in MarkdownIt().render(out.with_suffix(".md").read_text())


def test_v18_density_and_calibration():
    import pymupdf as pm
    from types import SimpleNamespace
    from paper_lint import density
    from paper_lint.extensions import reference, assess

    rows = reference("density")
    for systems, n in [(False, 102), (True, 17)]:
        sample = [r["values"]["body_nn100"] for r in rows if r["systems"] == systems and r["year"] < 2023]
        assert len(sample) == n
        assert assess("body_nn100", 4.5, sample, "")[0] == (not systems)
    assert not assess("distinct_hyp2", 4, [2, 4, 4], "")[0]
    assert assess("distinct_hyp2", 5, [2, 4, 4], "")[0]
    sentences = ("We use a high-quality training set to estimate the transfer cost. "
                 "We use a high-quality low-cost model to estimate the transfer cost.")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "test.pdf"
        with pm.open() as doc:
            page = doc.new_page()
            page.insert_text((40, 70), sentences.replace("low-cost", "low-\ncost").replace(". We", ".\nWe"))
            page.insert_text((40, 160), "low-cost", render_mode=3)
            page.insert_text((40, 180), "low-cost", fill_opacity=0)
            page.insert_text((40, 200), "low-cost", color=(1, 1, 1))
            page.insert_text((40, 230), "low-cost")
            page.draw_rect(pm.Rect(35, 210, 110, 240), color=None, fill=(1, 1, 1))
            page.insert_text((40, 800), "low-cost", color=(1, 1, 1))
            assert density.printed_modifiers(page, SimpleNamespace(body_size=11),
                                             [pm.Rect(40, 45, 500, 700)]) == {"high-quality"}
            doc.save(path)
        para = SimpleNamespace(zone="main_core", page_start=1, page_end=1, section="Methods", text=sentences)
        paper = SimpleNamespace(path=path, paragraphs=[para], abstract_text="")
        values, where, terms = density.measure(paper)
        assert values["distinct_hyp2"] == 1 and sentences in where["distinct_hyp2"]
        assert "high-quality" in where["distinct_hyp2"].split(" · ")[2]
        assert "low-cost" not in where["distinct_hyp2"].split(" · ")[2]
        assert "transfer cost" in terms and values["body_nn100"] > 0 and "transfer cost" in where["body_nn100"]
        assert "novel_nn100" not in values


def test_v18_printed():
    import pymupdf as pm
    import numpy as np
    from paper_lint.visual_checks.geometry import text
    from paper_lint.visual_checks.printed import band_fill, wide, mixed, steps, style, caption_rows, optical, rails
    from paper_lint.visual_checks.proof import wraps, signatures, collisions
    cols = [pm.Rect(50, 20, 240, 710), pm.Rect(260, 20, 450, 710)]
    box = pm.Rect(80, 60, 210, 160)
    assert not wide(box, box, cols) and wide(box, pm.Rect(50, 170, 450, 184), cols)
    assert not wide(box, box, [cols[0]])
    assert mixed([(box, "figure"), (box + (0, 110, 0, 110), "table")], [], 10)
    assert not mixed([(box, "figure"), (box + (0, 110, 0, 110), "table")],
                     [dict(y=165, bbox=(90, 160, 120, 166))], 10)
    for name in ["CMBSY10", "CMBX10", "CMSY7", "CMMI12", "MSBM10"]:
        assert not style(dict(font=name, flags=16))
    sw = np.array([[20, 0, 0], [26, 0, 0], [39, 0, 0]]), np.array([[1, 0, 0]] * 3)
    assert steps(sw) == 2
    with pm.open() as doc:
        page = doc.new_page()
        assert band_fill(page, box, 50, 450) is None
        page.draw_rect(box, width=1)
        assert band_fill(page, box, 50, 450) < .35
        page.draw_rect(pm.Rect(290, 60, 430, 160), width=1)
        assert band_fill(page, box, 50, 450) > .85
        for y in (220, 235, 250):
            page.insert_text((80, y), "Header             Data", fontsize=10)
        spans = list(text(page, directions=True))
        assert len(caption_rows(spans, pm.Rect(80, 209, 205, 253), 11, [])) == 3
        lines = [(80, y, 210, .5) for y in (206, 225, 255)]
        for l, y, r, t in lines:
            page.draw_line((l, y), (r, y), width=t)
        assert 0 < optical(page, pm.Rect(80, 205, 210, 256), spans, lines) < 1
        # A stroked zero-height rectangle emits its top and bottom at the same y.
        table = pm.Rect(80, 205, 210, 256)
        assert optical(page, table, spans, lines * 2) == optical(page, table, spans, lines)
        left, right = pm.Rect(50, 300, 146, 400), pm.Rect(177, 300, 277, 400)
        page.draw_rect(left)
        page.draw_rect(right)
        page.insert_text((157, 367), "Accuracy", rotate=90, fontsize=9)
        for y in (325, 375):
            page.insert_text((163, y), "10", fontsize=9)
        ss = list(text(page, directions=True))
        ticks = [s["bbox"] for s in ss if s["text"] == "10"]
        scales = {tuple(left): {"L": [], "R": []}, tuple(right): {"L": ticks}}
        gap, own, j = next(rails(page, [left, right], scales, ss))
        assert 0 <= gap < own and j == 2
        scales[tuple(right)]["L"] = ticks[:1]
        assert not list(rails(page, [left, right], scales, ss))
        assert collisions(doc, {1: signatures(ss, cols, [])}) is None
    a, m, b = pm.Rect(206, 60, 239, 70), pm.Rect(49, 68, 51, 70), pm.Rect(50, 73, 80, 83)
    items = [(a, "dest", 0), (m, "dest", None), (b, "dest", 0)]
    assert list(wraps(items, cols, 10, 13)) == [[items[1]]]
    from itertools import permutations
    unrelated = (pm.Rect(140, 60, 175, 70), "other", 0)
    for order in permutations([*items, unrelated]):
        assert list(wraps(order, cols, 10, 13)) == [[items[1]]]
    assert list(wraps(items[::2], cols, 10, 13)) == [[]]
    assert not list(wraps(items[:2] + [(b, "other", 0)], cols, 10, 13))
    assert not list(wraps(items[:2] + [(b, "dest", 1)], cols, 10, 13))
    with pm.open() as doc:
        runs = {}
        for i in (1, 2):
            page = doc.new_page()
            for n in range(10):
                page.insert_text((20, 80 + 12*n), str(i*100+n), fontsize=8, color=(.75,)*3)
            page.insert_text((100, 200), "BBBB", fontsize=10)
            page.insert_text((100, 200), str(i*100+10), fontsize=8, color=(.75,)*3)
            runs[i] = signatures(list(text(page)), cols, [])
        assert collisions(doc, {1: runs[1]}) is None
        assert collisions(doc, runs)[0] == 2
        assert collisions(doc, {i: signatures(list(text(doc[i-1])), cols, [pm.Rect(80, 170, 150, 220)])
                                for i in runs})[0] == 0


def test_v18_boundaries():
    import pymupdf as pm
    from paper_lint.visual_checks.geometry import columns, text
    from paper_lint.visual_checks.printed import caption_rows, emphasis, figure_box, measure, wide
    from paper_lint.visual_checks.proof import collisions, signatures

    cols = [pm.Rect(50, 20, 240, 710), pm.Rect(260, 20, 450, 710)]
    clipped = pm.Rect(245, 65, 453, 180)
    cap = pm.Rect(172, 190, 328, 205)
    region, slot = figure_box(clipped, cap, cols, wide(clipped, cap, cols))
    assert region.x0 <= 50 and region.x1 >= 450 and slot.width == 400 and clipped.x0 == 245
    with pm.open() as doc:
        runs = {}
        for i in (1, 2):
            page = doc.new_page()
            for n in range(10):
                page.insert_text((20, 80 + 12*n), str(i*100+n), fontsize=8, color=(.75,)*3)
            page.insert_text((50, 200), "Body", fontsize=10)
            page.insert_text((45, 200), str(i*100+10), fontsize=8, color=(.75,)*3)
            runs[i] = signatures(list(text(page)), cols, [])
        assert collisions(doc, runs)[0] == 2

    def span(x, word, font, y=80):
        return dict(text=word, font=font, em=10, size=10, y=y, flags=0,
                    bbox=(x, y-8, x+len(word)*4, y+2))
    line = [span(50, "We study", "Times"), span(85, "x", "CMMI10"), span(90, "i", "CMMI7", 82)]
    marked = span(100, "conditional probability", "CMBX10")
    body = "Westudyxiconditionalprobability"
    assert list(emphasis([*line, marked], cols[0], 10, body, [])) == [(92/190, marked["text"])]
    assert not list(emphasis([*line, span(100, ".", "Times-Bold")], cols[0], 10, body, []))
    assert not list(emphasis([*line, span(100, "XY", "CMBX10")], cols[0], 10, "WestudyxiXY", []))

    # The optional corpus has actual split matrices, superscripts, and a
    # same-size run-in heading immediately following a five-line caption.
    for name, page, num, count, ratio in [
        ("neurips2021_oral_bf4d202d", 4, "1", 8, .69),
        ("iclr2022_oral_f22889f8", 4, "1", 3, .28),
        ("icml2023_d0287756b7", 3, "1", 4, .34),
        ("neurips2022_spotlight_d3bbc74d", 9, "9", 5, .63),
    ]:
        pdf = ROOT / f"data/corpus_pdfs/{name}.pdf"
        if pdf.exists():
            paper = parse_paper_pdf(pdf, max_pages=20)
            caps = [c for c in paper.captions if c.page == page]
            target = next(c for c in caps if c.kind == "figure" and c.num == num)
            with pm.open(pdf) as doc:
                spans = list(text(doc[page-1], directions=True))
                rows = caption_rows(spans, pm.Rect(target.bbox), paper.body_size,
                                    [c for c in caps if c != target], columns(paper, doc)[0])
                assert len(rows) == count, name
            values, where, _ = measure(paper)
            assert where["cap.figure_height"] == f"Figure {num} p.{page}", name
            assert abs(values["cap.figure_height"] - ratio) < .025, name
            if name.endswith("d3bbc74d"):
                # Sections 3.1 and 3.3 end in math symbols. Only the
                # italic mention within prose on p.4 is inline emphasis.
                assert where["inline.weight"] == "p.4 · Geometry-aware PIFu-Body"
                assert abs(values["inline.weight"] - .28779) < .001
    pdf = ROOT / "data/corpus_pdfs/neurips2021_spotlight_bc401943.pdf"
    if pdf.exists():
        assert "inline.weight" not in measure(parse_paper_pdf(pdf))[0]


def test_v18_side_captions():
    import pymupdf as pm
    from types import SimpleNamespace
    from paper_lint.visual_checks.geometry import columns, text
    from paper_lint.visual_checks.printed import caption_rows, figure_box, measure, side_graphic

    slot = pm.Rect(50, 30, 450, 700)
    image = pm.Rect(55, 125, 260, 315)
    cap = pm.Rect(280, 150, 450, 295)
    assert figure_box(image, cap, [slot], False)[0] == image
    assert side_graphic(cap, slot, [slot, image], 10).contains(image)
    assert side_graphic(cap, slot, [slot], 10) is None
    assert side_graphic(cap, slot, [pm.Rect(55, 120, 260, 145)], 10) is None
    # Conflicting anchors on both sides cannot identify the correct graphic.
    assert side_graphic(pm.Rect(190, 160, 300, 210), slot,
                        [pm.Rect(55, 100, 155, 220), pm.Rect(310, 120, 400, 225)], 10).is_empty
    para = dict(bbox=(50, 100, 269, 110), text="A paragraph beside the plot.", y=108, em=10, direction=(1, 0))
    region, _ = figure_box(pm.Rect(264, 60, 465, 149), cap, [slot], False, spans=[para])
    assert 269 < region.x0 < 280

    with pm.open() as doc:
        pg = doc.new_page()
        for y in (230, 242, 254):
            pg.insert_text((50, y), "Left caption occupies its own space.", fontsize=10)
            pg.insert_text((265, y), "Right caption occupies its own space.", fontsize=10)
        left = pm.Rect(50, 219, 230, 258)
        other = SimpleNamespace(bbox=(265, 219, 450, 258))
        box, sub = figure_box(pm.Rect(35, 75, 246, 218), left, [slot], False, [other])
        assert box.x1 < 265 and sub.x1 < 265 and slot.x1 == 450
        rows = caption_rows(list(text(pg, directions=True)), left, 10, [other], sub)
        assert len(rows) == 3 and all(row[0]["text"].startswith("Left") for row in rows)

    for name, loc, low, high in [
        ("neurips2020_oral_21d6d820", "Figure 5 p.7", .82, .84),
        ("neurips2023_aae17e871b", "Figure 7 p.9", .83, .85),
        ("icml2021_oral_zanette21a", "Figure 2 p.8", .63, .74),
    ]:
        pdf = ROOT / f"data/corpus_pdfs/{name}.pdf"
        if pdf.exists():
            values, where, _ = measure(parse_paper_pdf(pdf, max_pages=20))
            assert where["cap.figure_height"] == loc
            assert low < values["cap.figure_height"] < high, name

    # A wide vector frame can overhang both edges of a one-column text block.
    outer = pm.Rect(25, 41, 587, 201)
    full_cap = pm.Rect(108, 202, 505, 247)
    region, _ = figure_box(outer, full_cap, [pm.Rect(108.01, 72, 504.03, 722)], False)
    assert region == outer
    for name in ["neurips2022_spotlight_d944a637", "iclr2022_oral_398027a7", "neurips2023_d8021e3694"]:
        pdf = ROOT / f"data/corpus_pdfs/{name}.pdf"
        if pdf.exists():
            values, where, _ = measure(parse_paper_pdf(pdf, max_pages=20))
            if name.endswith("d944a637"):
                assert abs(values["rail.foreign"] - 5.83333) < .001
                assert "Figure 4 p.10" in where["rail.foreign"]
            else:
                assert "rail.foreign" not in values

    pdf = ROOT / "data/corpus_pdfs/acl_2022_naacl_main_57.pdf"
    if pdf.exists():
        paper = parse_paper_pdf(pdf, max_pages=20)
        with pm.open(pdf) as doc:
            spans = list(text(doc[6], directions=True))
            cap = pm.Rect(next(c.bbox for c in paper.captions if c.page == 7 and c.num == "2"))
            rows = caption_rows(spans, cap, paper.body_size, [], columns(paper, doc)[0])
            assert len(rows) == 5
            assert "NEUROLOGIC" in "".join(s["text"] for s in rows[3])
            assert "beam search" in "".join(s["text"] for s in rows[4])

    # The page 4 image with a side caption occupies nearly 190 pt.
    # Its caption ratio is below the document maximum on page 9.
    pdf = ROOT / "data/corpus_pdfs/neurips2023_aae17e871b.pdf"
    if pdf.exists():
        paper = parse_paper_pdf(pdf, max_pages=20)
        with pm.open(pdf) as doc:
            pg = doc[3]
            cap = pm.Rect(next(c.bbox for c in paper.captions if c.page == 4 and c.num == "3"))
            clips = [d["scissor"] for d in pg.get_drawings(extended=True) if d["type"] == "clip"]
            recovered = side_graphic(cap, columns(paper, doc)[0], clips, paper.body_size)
            assert recovered.x1 < cap.x0 and recovered.y0 <= 72 and recovered.y1 >= 263

    pdf = ROOT / "data/corpus_pdfs/neurips2023_d8021e3694.pdf"
    if pdf.exists():
        paper = parse_paper_pdf(pdf, max_pages=20)
        with pm.open(pdf) as doc:
            for page, num, count in [(4, "1", 6), (4, "2", 7), (5, "3", 5), (5, "4", 5)]:
                caps = [c for c in paper.captions if c.page == page]
                cap = pm.Rect(next(c.bbox for c in caps if c.num == num))
                others = [c for c in caps if c.num != num]
                b = next(o.bbox for o in paper.figure_regions if o.page == page and o.caption_num == num)
                spans = list(text(doc[page-1], directions=True))
                _, sub = figure_box(b, cap, columns(paper, doc), False, others, spans, paper.body_size)
                rows = caption_rows(spans, cap, paper.body_size, others, sub)
                assert len(rows) == count, (num, len(rows))
                assert all(sub.x0 <= s["bbox"][0] and s["bbox"][2] <= sub.x1+2 for row in rows for s in row)


def test_v18_staggered_captions():
    import pymupdf as pm
    from paper_lint.visual_checks.printed import measure

    with tempfile.TemporaryDirectory() as td:
        for left, right in [(80, 80), (80, 165), (165, 80), (80, 120), (120, 80)]:
            path = Path(td) / f"paired-{left}-{right}.pdf"
            with pm.open() as doc:
                intro = doc.new_page(width=600, height=800)
                intro.insert_text((60, 85), "1 Introduction", fontsize=13)
                intro.insert_text((60, 110), "We compare training results across several independent runs.", fontsize=10)
                page = doc.new_page(width=600, height=800)
                for j, (x, h) in enumerate([(68, left), (289, right)], 1):
                    page.draw_rect((x, 77, x+184, 77+h), width=.6)
                    page.draw_line((x, 77+h), (x+184, 77))
                    for k in range(1, 4):
                        page.insert_text((x+k*46, 73+h), str(k), fontsize=8)
                    lines = [f"Figure {j}: Accuracy as training time increases.",
                             "Values are averaged over all model runs.",
                             "The trend is consistent across experiments."]
                    for k, line in enumerate(lines):
                        page.insert_text((x, 94+h+11*k), line, fontsize=9, fontname="tiro")
                for i in range(15):
                    page.insert_text((60, 322+12*i),
                                     "The results show how the model changes during training on each independent dataset with more examples.",
                                     fontsize=10, fontname="tiro")
                doc.save(path)
            paper = parse_paper_pdf(path)
            values, where, _ = measure(paper)
            # The short plot always has 81 pt of ink and three caption lines.
            assert not paper.is_two_col
            assert abs(values["cap.figure_height"] - 34/81) < .002
            if left != right:
                assert where["cap.figure_height"] == ("Figure 1 p.2" if left < right else "Figure 2 p.2")
            assert "rail.foreign" not in values
            if len(paper.figure_regions) == 2:
                assert values["fit.f_scatter"] < .001

    # A single panel is narrower than its parent figure. Preserve the
    # boundary between aligned captions instead of cutting between panels.
    pdf = ROOT / "data/corpus_pdfs/iclr2022_oral_614fae9a.pdf"
    if pdf.exists():
        values, where, _ = measure(parse_paper_pdf(pdf))
        assert values["rail.foreign"] == 3
        assert "Figure 2 p.8" in where["rail.foreign"]
        assert "Figure 4 p.9 2.02 columns" in where["fit.f_scatter"]

    # The right caption overlaps the original parser padding, not the
    # left-column image, which extends from y=65 to y=227.
    pdf = ROOT / "data/corpus_pdfs/icml2022_oral_nock22a.pdf"
    if pdf.exists():
        values, where, _ = measure(parse_paper_pdf(pdf))
        assert where["cap.figure_height"] == "Figure 3 p.6"
        assert .30 < values["cap.figure_height"] < .32


def test_v181_tall_subplot():
    import pymupdf as pm
    from markdown_it import MarkdownIt
    from paper_lint.checks import GOOD, IMPROVE
    from paper_lint.visual_checks import checks

    key = "FG.tall_subplot"

    def inspect(path, widths, two, opacity=1, domain="all"):
        with pm.open() as doc:
            for i in range(2):
                page = doc.new_page(width=612, height=792)
                if i:
                    for j, width in enumerate(widths):
                        x, y = 82 + 97 * j, 75
                        page.draw_rect((x, y, x + width, y + 100), width=.6, stroke_opacity=opacity)
                        for k in range(3):
                            xx, yy = x + k * width / 2, y + k * 50
                            page.draw_line((x - 3, yy), (x, yy), width=.5, stroke_opacity=opacity)
                            page.draw_line((xx, y + 100), (xx, y + 103), width=.5, stroke_opacity=opacity)
                            page.insert_text((x - 10, yy + 2), str(2 - k), fontsize=7)
                            page.insert_text((xx - 2, y + 111), str(k), fontsize=7)
                        page.draw_line((x + 2, y + 98), (x + width - 2, y + 2), color=(.7, .1, .1))
                    page.insert_text((70, 210), "Figure 1: Results of the experiment.", fontsize=9)
                else:
                    page.insert_text((70, 77), "1 Introduction", fontname="hebo", fontsize=12)
                for x in ([70, 320] if two else [70]):
                    for y in range(240 if i else 100, 722, 13):
                        page.insert_text((x, y), "We compare several methods in this study." * (1 if two else 2),
                                         fontsize=10)
            doc.save(path)
        paper = parse_paper_pdf(path)
        assert paper.parse_integrity_ok and paper.is_two_col == two and (not widths or paper.figure_regions)
        result = {"paper": {"sha256": ""}, "coverage": {"slice": domain, "notes": []}, "raw_metrics": {}}
        rows = {r["id"]: r for r in checks(paper, result)}
        if not opacity or not widths:
            assert key not in rows and result["raw_metrics"][key] is None
            assert any("Visual N/A" in n and key in n for n in result["coverage"]["notes"])
            return
        row = rows[key]
        assert row["priority"] == "Mid" and not row["blocks_gate"] and row["evidence_scope"] == "point"
        assert result["raw_metrics"][key] == min(widths) / 100
        assert "**" not in MarkdownIt().render(row["where"])
        return row

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "frames.pdf"
        row = inspect(path, [80, 72], True)
        assert row["status"] == IMPROVE and "**Figure 1 p.2**" in row["where"]
        assert "80.0 × 100.0 pt" in row["where"] and "w/h = 0.720" in row["where"]
        assert inspect(path, [125], True)["status"] == GOOD
        assert inspect(path, [96], True)["status"] == IMPROVE
        assert inspect(path, [96], False)["status"] == GOOD
        assert "Systems" in inspect(path, [80], True, domain="systems")["criterion"]
        inspect(path, [80], True, opacity=0)
        inspect(path, [], True)


def test_v181_colorbars():
    import pymupdf as pm
    from paper_lint.visual_checks.figures import figure
    from paper_lint.visual_checks.geometry import text
    from paper_lint.visual_checks.measure import measure

    key = "FG.tall_subplot"
    # Same vertical ramp, with and without a second axis. A narrow heatmap
    # can have identical columns, so color alone cannot disqualify it.
    for side in ("left", "right"):
        for horizontal, inward, point in [
            (False, False, None), (True, False, None), (False, True, None),
            (True, True, None), (False, True, (2, 112)), (False, True, (5, 105)),
        ]:
            with pm.open() as doc:
                page = doc.new_page()
                for i in range(100):
                    page.draw_rect((90, 80+i, 115, 81+i), color=None, fill=(i/100, .2, 1-i/100))
                page.draw_rect((90, 80, 115, 180), width=.5)
                x, step = (90, -3) if side == "left" else (115, 3)
                for k in range(5):
                    y = 80 + 25*k
                    page.draw_line((x, y), (x-step if inward else x+step, y), width=.5)
                    page.insert_text((x-10 if step < 0 else x+5, y+2), str(k), fontsize=7)
                if point:
                    # A dot between marks or on a tick row beyond the line must survive.
                    offset, y = point
                    page.draw_circle((x+offset if side == "left" else x-offset, y), .6,
                                     color=None, fill=(0, 0, 0))
                if horizontal:
                    for k in range(3):
                        x = 90 + 12.5*k
                        page.draw_line((x, 180), (x, 183), width=.5)
                        page.insert_text((x-2, 191), str(k), fontsize=7)
                values = {}

                def add(name, value, extra=""):
                    values[name] = value

                _, frames = figure(page, pm.Rect(65, 55, 160, 210), page.get_drawings(),
                                   list(text(page)), 9, [], add)
                assert frames == ["box"]
                if horizontal or point:
                    assert values[key] == .25
                else:
                    assert key not in values
                if side == "left":
                    assert math.isclose(values["FG.squashed_subplot"], 100/7)

    pdf = ROOT / "data/corpus_pdfs/neurips2023_899bd91e4e.pdf"
    if pdf.exists():
        values, where, _ = measure(parse_paper_pdf(pdf), aspect_limit=1)
        assert values[key] == .25
        assert where[key].count("Figure 7 p.9") == 2


def test_v181_categorical_scatter():
    import pymupdf as pm
    from paper_lint.visual_checks.figures import figure
    from paper_lint.visual_checks.geometry import text

    # Cover each signal independently. A grid without data has uniform
    # rows. Points near the edges break that uniformity even over a ramp.
    for background, points in [("plain", True), ("grid", True), ("grid", False), ("ramp", True)]:
        with pm.open() as doc:
            page = doc.new_page()
            if background == "ramp":
                for i in range(100):
                    page.draw_rect((95, 80+i, 170, 81+i), color=None, fill=(i/100, .2, 1-i/100))
            page.draw_rect((95, 80, 170, 180), width=.6)
            for k in range(6):
                y = 80 + 20*k
                page.draw_line((92, y), (95, y), width=.6)
                page.insert_text((85, y+2), str(5-k), fontsize=7)
                if background == "grid" and 0 < k < 5:
                    page.draw_line((95, y), (170, y), width=.45, color=(.75, .75, .75))
            for x, label in [(108, "Before"), (157, "After")]:
                page.insert_text((x-9, 190), label, fontsize=7)
                if points:
                    for y in (94, 117, 151):
                        page.draw_circle((x, y), 1.6, color=None, fill=(.1, .2, .8))
            values = {}

            def add(name, value, extra=""):
                values[name] = value

            _, frames = figure(page, pm.Rect(65, 55, 195, 210), page.get_drawings(),
                               list(text(page)), 9, [], add)
            assert frames == ["box"]
            assert values["FG.tall_subplot"] == .75


def test_v181_aspect_reference():
    import numpy as np
    from paper_lint.visual_checks import decision, peers

    key = "FG.tall_subplot"
    rows = json.loads((ROOT / "paper_lint/data/ref_aspect.json").read_text())
    assert len(rows) == len({r["digest"] for r in rows}) == 100
    assert all(set(r["values"]) == {key} and r["values"][key] > 0 for r in rows)
    for systems, columns, n, p10, loo in [
        (False, 1, 27, .93414476, 4), (False, 2, 25, .99748848, 4), (True, 2, 16, .9621651, 2),
    ]:
        group = [r for r in rows if r["systems"] == systems and r["columns"] == columns]
        pool = peers(group, key, columns, "")
        assert len(pool) == n and math.isclose(np.percentile(pool, 10), p10)
        assert not decision(key, np.percentile(pool, 10), pool)[0]
        early = [r for r in group if r["year"] < 2023]
        assert sum(decision(key, r["values"][key], peers(group, key, columns, r["digest"]))[0]
                   for r in early) == loo


if __name__ == "__main__":
    test_v181_aspect_reference()
    test_v181_tall_subplot()
    test_v181_colorbars()
    test_v181_categorical_scatter()
    test_v18_staggered_captions()
    test_v18_side_captions()
    test_v18_boundaries()
    test_v18_density_and_calibration()
    test_v18_printed()
    test_v17_geometry()
    test_v17_visible_geometry()
    test_v17_independent_frames()
    test_v17_visual_reference()
    test_v16_rendered_reports()
    test_v16_discourse()
    test_v16_pdf()
    test_v15_measurements()
    test_v15_reference()
    test_measured_bottom_gap()
    test_spelled_fold()
    test_split_table_mentions()
    test_table_layout_density()
    test_section_and_framing_rules()
    test_v13_tail_policy()
    test_review_scope()
    test_v13_corpus_and_checks()
    test_v13_pdf_localization()
    semantic_regressions()
    test_v12_diagnostic_scope()
    test_v13_feature_status()
    test_v12_layout_and_figure_diagnostics()
    test_v12_parser_and_cli()
    test_numbers_and_citations_anti_evasion()
    test_citations_narrative_and_laundry()
    test_metric_dims_and_concepts_codex_regressions()
    test_flow_transitions_and_codex_mined_features()
    test_bigram_novelty_and_word_lm_zero_blacklist()
    test_paragraph_coherence_includes_2sent_paragraphs()
    test_multifile_tex_and_zlab_checks()
    test_geometry_figure_type_and_cli_contract()
    test_truncated_dot_abbrs_and_reference_lineage()
    test_redteam_r2_anti_exploit_regressions()
    test_redteam_r3_regressions()
    test_redteam_r4_regressions()
    test_redteam_r5_regressions()
    test_redteam_r6_regressions()
    test_redteam_r7_regressions()
    test_redteam_r8_regressions()
    test_v110_r4_r5_visual_and_semantic_regressions()
    test_r9_float_boundaries()
    test_r9_abstract_and_visibility()
    test_r9_reference_and_missing_data()
    test_r10_caption_visibility_and_link()
    test_r10_rendered_contrast()
    test_r10_read_only_compare_and_incomplete_baseline()
    print("ALL TESTS PASSED!")
