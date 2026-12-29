"""Regression tests for scoped evidence and visible paragraph tails."""
import re
from dataclasses import replace
from pathlib import Path

from paper_lint.layout import short_tail
from paper_lint.llm_lint.checker import _allowed, _impossible_count, _jobs, _possible_count
from paper_lint.llm_lint.context import Display, pack
from paper_lint.pdf_parser import Paragraph, parse_paper_pdf


def test_tail_exclusions():
    p = Paragraph("main_core", "Discussion", 1, 2, 0, "Results for both methods were similar.",
                  4, 2, "were similar.", False, False, False, "", 38, 0, 0, [], [], 0, [], False,
                  line_pages=[1, 1, 2, 2])
    assert short_tail(p)
    assert short_tail(replace(p, line_pages=[1, 2, 2, 2]))
    assert not short_tail(replace(p, line_pages=[1, 1, 1, 2]))
    assert not short_tail(replace(p, last_line_text="[3, 5]."))
    assert not short_tail(replace(p, zone="appendix"))
    assert not short_tail(replace(p, last_line_words=3))


def test_display_guard():
    quote = "Figure 2 compares the two options."
    evidence = "Accuracy doubled when the first stage was removed."
    item = Display("[Figure 1, p.4]", "Ablation of the first stage.", [quote, evidence])
    batch = dict(items=[item])
    result = dict(rule="NP.3", display=item.label, existing=evidence, search=quote,
                  difference="Only one comparison is needed.", suggestion="Trim the generic preview.")
    assert _allowed(result, batch)
    assert not _allowed(dict(result, suggestion="Add a sentence on the ablation."), batch)
    assert not _allowed(dict(result, existing="Unrelated evidence invented here."), batch)
    assert not _allowed(dict(result, display="[Figure 1, p.2]"), batch)
    assert not _allowed(dict(result, difference=""), batch)
    rewrite = dict(result, suggestion='Replace with "Ablation of the first stage."', support=item.content)
    assert _allowed(rewrite, batch)
    assert not _allowed(dict(rewrite, support="Unseen axis labels only."), batch)
    assert not _allowed(dict(rewrite, suggestion='Replace with "The first curve rose."'), batch)
    assert not _allowed(dict(rewrite, suggestion='Replace with "Ablation of the first stage." 77.8%'), batch)
    repeated = Display(item.label, item.content, [quote, evidence, item.content])
    assert not _allowed(rewrite, dict(items=[repeated]))
    assert list(pack(["first", item.render()], 8, atomic=True)) == ["first", item.render()]


def test_count_compatibility():
    assert _impossible_count("Use 39.6% of 109 examples.")
    assert not _allowed(dict(rule="NP.5", suggestion="Use 39.6% of the 109 trials."), {})
    assert not _impossible_count("Use 39.6% of 96 examples.")
    assert not _impossible_count("A weighted average of 39.6% of 109 trials.")
    assert not _impossible_count("The gain was 39.6 percentage points.")
    assert _possible_count("12", 8) and _possible_count("13", 8)
    assert not _possible_count("12.0", 8)
    assert _possible_count("0", 1) and _possible_count("100.00", 7)


def test_scoped_quotes():
    batch = {"scope": {"S.4": ["the opening paragraph of the introduction"],
                       "S.10": ["we find that both methods agree"]}}
    row = dict(rule="S.10", suggestion="Trim the repetition.", search="Both methods agree.")
    assert _allowed(row, batch)
    assert not _allowed(dict(row, rule="S.4"), batch)
    assert not _allowed(dict(row, suggestion="Add a dedicated Conclusion."), batch)
    assert not _allowed(row, {"scope": {"S.10": []}})


def test_real_display_and_story_context():
    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/iclr2022_oral_d7337e10.pdf"
    if not path.exists():
        return
    paper = parse_paper_pdf(path)
    jobs, coverage = _jobs(paper)
    assert coverage["displays_with_prose"] == 8 and coverage["tables_included"] == 1
    for code, section in [("S.4", "1 INTRODUCTION"), ("S.10", "5 CONCLUSION")]:
        text, = [text for batch, text, *_ in jobs if code in dict(batch["rules"])]
        paragraphs = [p.text for p in paper.paragraphs if p.section == section]
        assert paragraphs and all(p in text for p in paragraphs)
    paired, = [text for batch, text, *_ in jobs if "NP.3" in dict(batch["rules"])]
    assert "[Figure 1, p.4]" in paired and "feature convolution" in paired.lower()
    refs = [p.text for p in paper.paragraphs if p.zone == "main_core" and re.search(r"Figure 1\b", p.text)]
    assert len(refs) == 2 and all(p in paired for p in refs)
    assert "Figure 14" not in paired
    jobs, _ = _jobs(replace(paper, paragraphs=[p for p in paper.paragraphs if p.section != "5 CONCLUSION"]))
    assert not any("S.10" in dict(batch["rules"]) for batch, *_ in jobs)


def test_all_short_lines_reported():
    from paper_lint.checks import fixed_checks
    from paper_lint.zlab_lint.checker import run_zlab_checks

    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/icml2023_bdbabbb258.pdf"
    if not path.exists():
        return
    paper = parse_paper_pdf(path)
    raw = run_zlab_checks(paper)
    expected = [p for p in paper.paragraphs if short_tail(p)]
    assert len(expected) > 4
    assert any(p.page_end > p.page_start for p in expected)
    result = dict(zlab=raw, text_stats={"evidence": {}}, layout_findings=[], llm=None,
                  figlint=dict(figures=[], consistency_flags=[]), raw_metrics={})
    row, = [r for r in fixed_checks(result, paper) if r["id"] == "LA.1a"]
    assert row["priority"] == "Mid" and not row["blocks_gate"]
    assert row["where"].count("¶") == len(expected)
    assert all(p.last_line_text in row["where"] for p in expected)
