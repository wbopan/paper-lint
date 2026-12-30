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
    assert short_tail(replace(p, zone="appendix"))
    assert not short_tail(replace(p, zone="references"))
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


def test_equation_endings_excluded():
    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/icml2023_bdbabbb258.pdf"
    if not path.exists():
        return
    paper = parse_paper_pdf(path)
    # The cross-page ending here is an inline formula continued after "=".
    equation, = [p for p in paper.paragraphs if p.last_line_text == "ln(SAT)."]
    assert equation.page_end > equation.page_start and not short_tail(equation)
    # A continuation beginning with a citation year is not a list item.
    continuation, = [p for p in paper.paragraphs if p.last_line_text == "on all states."]
    assert continuation.text.startswith("(2021)") and short_tail(continuation)
    # On p. 5, the short prose ending contains an inline variable.
    ending, = [p for p in paper.paragraphs if p.last_line_text == "inclusion of bt."]
    assert ending.page_end == 5 and ending.last_line_words == 3
    assert 0.25 < ending.line_widths[-1] / ending.line_widths[-2] < 0.26
    assert [p.last_line_text for p in paper.paragraphs if short_tail(p)] == [
        "this work.", "on all states.", "inclusion of bt.", "order bound.", "each regularizer.",
    ]


def test_all_short_lines_reported():
    from paper_lint.checks import fixed_checks
    from paper_lint.zlab_lint.checker import run_zlab_checks

    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/acl2023_087b4ccc78.pdf"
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
    assert row["priority"] == "High" and not row["blocks_gate"]
    assert row["status"] == "Needs Revision"
    assert row["where"].count("¶") == len(expected)
    assert all(p.last_line_text in row["where"] for p in expected)


def test_signed_display_evidence_and_single_action():
    from paper_lint.llm_lint.checker import _verbatim

    quote = "Figure 1 shows the measured result."
    fact = "The measured change is −2.5 points."
    item = Display("[Figure 1, p.2]", fact, [quote])
    batch = dict(items=[item])
    raw = dict(rule="NP.3", display=item.label, existing=quote, search=quote,
               difference="Replace the generic preview.", support=fact)
    replacement = 'Replace with "The measured change is -2.5 points."'
    assert _allowed(dict(raw, suggestion=replacement), batch)
    assert _allowed(dict(raw, suggestion="Trim the sentence."), batch)
    for value in ["+2.5 points", "2.5 points", "-2.5%", "-25 points", "-2.5 POINTS"]:
        altered = replacement.replace("-2.5 points", value)
        assert not _allowed(dict(raw, suggestion=altered), batch)
        assert not _allowed(dict(raw, suggestion=altered, support=altered.split('"')[1]), batch)
    for action in ["Trim the preview and add a takeaway sentence.",
                   replacement + " and add a new caveat.",
                   replacement + ' Replace with "some other sentence".',
                   'Remove the sentence. Insert a disclaimer.']:
        assert not _allowed(dict(raw, suggestion=action), batch)
    assert _verbatim("Loss was < -2.5 percent", "Loss was < − 2.5   percent")
    assert not _verbatim("Loss was > -2.5 percent", "Loss was < -2.5 percent")
    assert not _verbatim("2.5 percentage points", "12.5 percentage points")
    assert not _verbatim("2.5 percentage points", "−2.5 percentage points")
    assert not _verbatim("The measured change is -2.5", fact)


def test_population_scope_and_table_risk():
    from paper_lint.llm_lint.checker import _table_claim

    for text in ["Use 39.6% of all 109 tasks.", "Use 39.6% of 109 tasks, and report the mean time.",
                 "Use 39.6% among the remaining 109 trials.", "Use 39.6% of these 109.",
                 "Report the weighted mean, then use 39.6% of the 109 tasks."]:
        assert not _allowed(dict(rule="NP.5", suggestion=text), {})
    assert _allowed(dict(rule="NP.5", suggestion="Use 39.6% of all 96 tasks."), {})
    assert not _impossible_count("The weighted rate was 39.6% of 109 tasks.")
    row = dict(rule="NP.5", search="Only 2 of the 41 examples.", suggestion="Use the other baseline (142).")
    assert _table_claim(row, {"table_values": {"142"}})
    assert _table_claim(dict(row, issue="Table 1 shows a different population."), {})
    assert not _table_claim(row, {"table_values": {"95"}})


def test_visible_figure_labels_only():
    import pymupdf
    from paper_lint.llm_lint.context import _figure_labels

    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((80, 85), "Visible label")
        page.insert_text((80, 110), "Hidden preliminary label", render_mode=3)
        page.insert_text((80, 140), "Table cell values")
        page.insert_text((80, 170), "Transparent label", fill_opacity=0)
        page.insert_text((80, 200), "Legend")
        result = _figure_labels(page, page.rect, [pymupdf.Rect(70, 125, 175, 150)])
        assert result.splitlines() == ["Visible label", "Legend"]


def test_table_above_real_figure():
    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/icml2021_oral_raileanu21a.pdf"
    if not path.exists():
        return
    jobs, _ = _jobs(parse_paper_pdf(path))
    item, = [item for b, *_ in jobs if b["batch_id"] == "displays" for item in b["items"]
             if item.label == "[Figure 3, p.6]"]
    labels = item.content.split("PDF labels: ")[1]
    assert "BigFish" in labels
    assert "87.6" not in labels and "RAND-FM" not in labels and "IBAC-SNI" not in labels


def test_numeric_quotes_never_split_quantities():
    from paper_lint.llm_lint.checker import _verbatim

    fact = "The measured change is -2.5 points."
    following = "Regional comparison for early spring and autumn."
    caption = f"Figure 1: {fact} {following}"
    quote = "Figure 1 shows our results."
    display = Display("[Figure 1, p.2]", caption, [quote])
    batch = dict(items=[display])
    base = dict(rule="NP.3", display=display.label, search=quote, existing=quote,
                difference="Specify the size of the change.")
    for wording in [fact, "The measured change is -2.", ".5 points. " + following]:
        for support in [caption, wording]:
            row = dict(base, support=support, suggestion=f'Replace with "{wording}"')
            assert _allowed(row, batch) == (wording == fact)
    wrapped = fact.replace(" points.", "\npoints.")
    assert _allowed(dict(base, support=wrapped, suggestion=f'Replace with "{fact}"'), batch)
    assert not _allowed(dict(base, support=wrapped, suggestion='Replace with "The measured change is -2.5"'), batch)
    split_sign = caption.replace("-2.5", "-\n2.5")
    assert not _allowed(dict(base, support=split_sign,
                             suggestion=f'Replace with "2.5 points. {following}"'), batch)
    for sentence, fragment in [
        ("The throughput is 30 m/s.", "The throughput is 30 m"),
        ("The revenue was 1,024 USD.", "The revenue was 1,"),
        ("The error is 2.1e-5 on average.", "The error is 2."),
        ("The output was ± 10.5 points for all.", "10.5 points for all."),
        ("Latency was 5-10 ms.", "Latency was 5"),
        ("Throughput was 10× higher.", "Throughput was 10"),
        ("The odds were 3:2 for this trial.", "2 for this trial."),
    ]:
        assert not _verbatim(fragment, sentence)
        assert _verbatim(sentence, "Results | " + sentence + " | Test")
    assert _verbatim("The best result is 42.", "The best result is 42. All other values are smaller.")
