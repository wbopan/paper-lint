"""Physical final-line diagnostics through the PDF parser and report checks."""
from dataclasses import replace

import pymupdf

from paper_lint.checks import fixed_checks
from paper_lint.layout import short_tail, tail_findings
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.zlab_lint.checker import run_zlab_checks


def _sample(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()

    def heading(y, text):
        page.insert_text((70, y), text, fontsize=14, fontname="hebo")

    def lines(y, *texts, size=11):
        for i, line in enumerate(texts):
            page.insert_text((70, y + i * (size + 2)), line, fontsize=size)

    body = ("We compare the results across several groups of participants in this survey.",
            "The results of the new experiment were consistent across all the observed")
    heading(85, "Abstract")
    lines(110, *body, "groups.")
    heading(175, "1 Introduction")
    lines(200, *body, "in this study.")
    lines(255, "We compare some results", "for the groups identified", "in this study.")
    lines(315, "Table 1: The experimental results for this survey.",
          "We provide more details and full results in Ap-", "pendix C.", size=10)
    lines(385, "Figure 1: We compare the shapes in the two plots.",
          "Each color identifies a different family of", "trees.", size=10)
    lines(450, "Figure 2: Two short lines showing the same", "trees.", size=10)
    lines(515, "1. We summarize the full range of results for the first", body[1], "list.")
    lines(575, "4 One line.", size=9)
    lines(620, "1 We provide further details about the software.", "The authors tested the same",
          "Agents SDK.", size=9)
    lines(670, "2 We also compare two other", "packages.", size=9)
    lines(710, "3 More information can be found online.", "We release all results at",
          "https://example.org/", size=9)

    page = doc.new_page()
    heading(85, "Limitations")
    lines(110, *body, "subgroups.")
    heading(175, "References")
    lines(200, "A. Researcher. A new way to compare alternative results in detail.",
          "Proceedings of the Conference on Statistical", "Analysis.")
    page = doc.new_page()
    heading(85, "Appendix")
    lines(110, *body, "participants.")
    lines(200, "Figure 3: Additional measurements from the final run.",
          "This row shows the final number of completed", "iterations.", size=10)
    lines(270, "Table 2: We summarize the results across all the completed measurements.",
          "The scores for each of our major experiments are available directly", "in the log.", size=10)
    lines(335, "Figure 4: Local data.", "All trials recorded", "in the log.", size=10)
    lines(400, "We derived the following expression", "for our final numerical test",
          "max(x).")
    lines(465, "We compare the additional evaluation", "methods discussed in the previous sec-",
          "tion.")
    lines(620, "5 Further information about our experiments", "can be obtained from",
          "@".join(("help", "example.org.")), size=9)
    lines(680, "6 We published a minimal sample.", "For the full output call",
          "run_test().", size=9)
    path = tmp_path / "tails.pdf"
    doc.save(path)
    doc.close()
    return parse_paper_pdf(path)


def test_pdf_tails(tmp_path):
    paper = _sample(tmp_path)
    hits = [(r, loc, q) for r, loc, q, _ in tail_findings(paper)]
    assert sorted(q for r, _, q in hits if r == "LA.1a") == sorted([
        "groups.", "in this study.", "pendix C.", "trees.", "Agents SDK.",
        "subgroups.", "participants.", "iterations.", "in the log.", "tion.",
    ]), hits
    assert sorted(q for r, _, q in hits if r == "LA.1b") == ["Ap- / pendix C.", "sec- / tion."]
    assert any("Table 2 caption" in loc and q == "in the log." for _, loc, q in hits)
    assert {note.label for note in paper.footnotes} == {"Footnote 1", "Footnote 3", "Footnote 5", "Footnote 6"}
    for label in ("Abstract", "Main", "Limitations", "Appendix", "Table 1 caption",
                  "Figure 1 caption", "Footnote 1", "Figure 3 caption"):
        assert any(label in loc for _, loc, _ in hits)
    assert "Analysis." in paper.ref_raw_text
    assert any(p.is_list_item for p in paper.paragraphs)
    wide, narrow = [p for p in paper.paragraphs if p.last_line_text == "in this study."]
    assert wide.line_widths[-1] / wide.line_widths[-2] < .25
    assert narrow.line_widths[-1] / narrow.line_widths[-2] >= .30
    assert short_tail(wide) and not short_tail(narrow)
    for width, expected in [(49.99, True), (50, True), (59.99, True), (60, False), (82, False)]:
        assert short_tail(replace(wide, line_widths=[200, 200, width])) == expected
    assert not short_tail(replace(wide, line_widths=[400, 400, 160, 50]))
    assert not short_tail(replace(wide, line_widths=[180, 180, 195, 56]))
    for last in ("https://example.org", "@".join(("person", "example.org")), "run_test()", "sin(x) = 0", "[1, 2]."):
        assert not short_tail(replace(wide, last_line_text=last, last_line_words=len(last.split())))
    assert not short_tail(replace(wide, zone="references"))


def test_all_split_endings_are_visible(tmp_path):
    paper = _sample(tmp_path)
    cap = next(c for c in paper.captions if c.kind == "table" and c.num == "1")
    paper.captions = [replace(cap, lines=replace(cap.lines, page=n)) for n in range(1, 7)]
    result = dict(zlab=run_zlab_checks(paper), text_stats={"evidence": {}}, layout_findings=[],
                  llm=None, figlint=dict(figures=[], consistency_flags=[]), raw_metrics={})
    rows = {r["id"]: r for r in fixed_checks(result, paper)}
    for key in ("LA.1a", "LA.1b"):
        assert rows[key]["priority"] == "High" and not rows[key]["blocks_gate"]
        assert rows[key]["status"] == "Needs Revision"
        assert rows[key]["where"].count("Table 1 caption") == 6


def test_appendix_bibliography_and_wrapped_contacts(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()

    def heading(y, text):
        page.insert_text((70, y), text, fontsize=14, fontname="hebo")

    def lines(y, *texts, size=11):
        for i, line in enumerate(texts):
            page.insert_text((70, y + i * (size + 2)), line, fontsize=size)

    heading(85, "1 Introduction")
    for y in (110, 190, 270):
        lines(y, "We investigate the relationship between the two variables in each sample.",
              "The results are consistent across all experimental conditions in the study.",
              "We give the full experimental design in a separate document.")
    lines(605, "1 We make all data available online.",
          "The files can be found at https://example.org/download/", "methods.", size=9)
    lines(660, "2 Please direct all inquiries about the evaluation",
          "to our team at " + "@".join(("info", "example.")), "org.", size=9)
    lines(715, "3 Our website is https://example.org/.",
          "See the repository for the detailed pro-", "tocol.", size=9)
    page = doc.new_page()
    heading(85, "References")
    lines(110, "An overview of recent methods in social science.",
          "Proceedings of the Conference on Statistical", "Analysis.")
    page = doc.new_page()
    heading(85, "Appendix")
    lines(110, "We describe the approach in the following section.",
          "We compare two different groups of", "participants.")
    heading(180, "Bibliography")
    lines(210, "Some additional results from a recent survey.",
          "Journal of Computational Lin-", "guistics.")
    path = tmp_path / "references.pdf"
    doc.save(path)
    doc.close()
    paper = parse_paper_pdf(path)
    entry, = [p for p in paper.paragraphs if p.last_line_text == "guistics."]
    assert entry.zone == "appendix" and entry.section == "Bibliography"
    assert len(paper.footnotes) == 3
    assert sorted(q for _, _, q, _ in tail_findings(paper)) == ["participants.", "pro- / tocol.", "tocol."]
    for title in ("References", "Appendix References", "A.2 Bibliography", "Appendix B: References"):
        assert not short_tail(replace(entry, section=title))
    assert short_tail(replace(entry, section="A.2 Cross References in Text"))
