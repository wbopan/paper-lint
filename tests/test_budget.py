"""Physical last-page usage and line endings on typeset pages."""
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import pymupdf as pm
import pytest

from paper_lint.checks import fixed_checks
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.zlab_lint import run_zlab_checks


def budget_pdf(path, right=40, *, left=40, two=True, tail=None, closing=False):
    with pm.open() as doc:
        for number in range(1, 5):
            page = doc.new_page(width=600, height=800)
            if number == 1:
                page.insert_text((60, 75), "Abstract", fontsize=14)
                page.insert_text((60, 92), "We measure daily rainfall in the region.", fontsize=10)
                page.insert_text((60, 120), "1 Introduction", fontsize=14)
            for col, x in enumerate((60, 320) if two else (60,)):
                count = (left if two and col == 0 else right) if number == 4 else 40
                for j in range(5 if number == 1 else 0, count):
                    text = f"Sample {number}.{col}.{j} shows changes in rainfall."
                    if tail == "from the log." and number == 4 and col == 0 and j in (count - 4, count - 3):
                        text = f"Sample {number}.{col}.{j} shows changes in daily rainfall."
                    if not two:
                        text += " We report the daily totals across all stations."
                    if tail and number == 4 and col == 0 and j == count - 2:
                        text = ("We report each change in total rain-" if tail == "fall."
                                else "We can retrieve the recorded values directly")
                    if tail and number == 4 and col == 0 and j == count - 1:
                        text = tail
                    page.insert_text((x, 80 + 16 * j), text, fontsize=10)
            if closing and number == 4:
                page.insert_text((320, 585), "Limitations", fontsize=14)
                page.insert_text((320, 704), "We have not studied other regions.", fontsize=10)
        page = doc.new_page()
        page.insert_text((60, 75), "References", fontsize=14)
        page.insert_text((60, 95), "[1] An overview of rainfall forecasting.", fontsize=10)
        page = doc.new_page()
        page.insert_text((60, 75), "A Appendix", fontsize=14)
        page.insert_text((60, 704), "Additional measurements for this region.", fontsize=10)
        doc.save(path)


def rows(paper, **kwargs):
    result = dict(zlab=run_zlab_checks(paper, **kwargs), text_stats={"evidence": {}},
                  layout_findings=[], llm=None, figlint=dict(figures=[], consistency_flags=[]),
                  raw_metrics={})
    return {r["id"]: r for r in fixed_checks(result, paper)}


@pytest.mark.parametrize("tail", ["from the log.", "fall."])
def test_single_tail_is_high(tmp_path, tail):
    path = tmp_path / "tail.pdf"
    budget_pdf(path, tail=tail)
    paper = parse_paper_pdf(path)
    p, = [q for q in paper.paragraphs if q.last_line_text == tail]
    if tail == "from the log.":
        local_width = min(p.line_widths[-2], median(p.line_widths[-4:-1]))
        assert .26 < p.line_widths[-1] / local_width < .29
    result = rows(paper)
    for key in (["LA.1a", "LA.1b"] if tail == "fall." else ["LA.1a"]):
        row = result[key]
        assert row["status"] == "Needs Revision" and row["priority"] == "High"
        assert not row["blocks_gate"] and row["where"].count("¶") == 1
        assert tail in row["where"]


@pytest.mark.parametrize("two,left,right,limit,status", [
    (True, 40, 24, 4, "Needs Revision"),
    (True, 40, 30, 4, "Needs Revision"),
    (True, 40, 0, 4, "Needs Revision"),
    (True, 20, 40, 4, "Needs Revision"),
    (True, 40, 40, 5, "Needs Revision"),
    (True, 40, 32, 4, "Can Be Improved"),
    (True, 40, 36, 4, "Can Be Improved"),
    (True, 40, 39, 4, "Can Be Improved"),
    (True, 40, 40, 4, "Good"),
    (False, 40, 30, 4, "Needs Revision"),
    (False, 40, 40, 4, "Good"),
])
def test_page_and_column_fill(tmp_path, two, left, right, limit, status):
    path = tmp_path / "budget.pdf"
    budget_pdf(path, left=left, right=right, two=two, closing=two and right == 30)
    paper = parse_paper_pdf(path)
    assert paper.is_two_col == two and paper.main_core_end_page == 4
    row = rows(paper, page_limit=limit)["SUB.1"]
    assert row["status"] == status and not row["blocks_gate"]
    assert row["priority"] == ("High" if status == "Needs Revision" else "Mid")
    assert "98%" in row["criterion"] and "80%" in row["criterion"]
    assert "final column" in row["why"]
    assert f"{right/40:.1%}" in row["value_and_range"]
    if two:
        assert f"{(left+right)/80:.1%}" in row["value_and_range"]
    if limit == 5:
        assert "SUB.1" not in rows(paper)


def test_advisory_underfill_and_strict_overflow(tmp_path):
    path = tmp_path / "short.pdf"
    budget_pdf(path, right=24, tail="fall.")
    report = tmp_path / "report.json"
    for limit in (4, 3):
        run = subprocess.run(
            [sys.executable, "-m", "paper_lint.cli", str(path), "--strict", "--only", "zlab",
             "--page-limit", str(limit), "--json", str(report)], timeout=90,
        )
        assert run.returncode == (0 if limit == 4 else 1)
        data = json.loads(report.read_text())
        assert not data["errors"]
        result = {r["id"]: r for r in data["checks"]}
        assert [k for k, r in result.items() if r["blocks_gate"]] == ([] if limit == 4 else ["IN.page_limit"])
        if limit == 4:
            for key in ("LA.1a", "LA.1b", "SUB.1"):
                assert result[key]["status"] == "Needs Revision" and result[key]["priority"] == "High"


@pytest.mark.parametrize("closing,priority", [(False, "High"), (True, "Mid")])
def test_no_inferred_budget_for_shared_pages(tmp_path, closing, priority):
    path = tmp_path / "shared.pdf"
    budget_pdf(path, right=30, closing=closing)
    row = rows(parse_paper_pdf(path))["SUB.1"]
    assert not row["blocks_gate"] and row["priority"] == priority
    assert "75.0%" in row["value_and_range"]
    assert "limit" not in row["value_and_range"]
    assert "2.5 lines" in row["criterion"] and "98%" not in row["criterion"]


def display_page(path, *, heading="", two=False, bottom=704, heading_below=False):
    """Insert a page with a captioned figure between the text and references."""
    budget_pdf(path, two=two)
    with pm.open(path) as doc:
        page = doc.new_page(pno=4, width=600, height=800)
        if heading:
            page.insert_text((60, bottom + 30 if heading_below else 68), heading,
                             fontsize=14, fontname="hebo")
        page.draw_rect((60, 92, 540, bottom - 25))
        page.insert_text((110, 200), "Recorded totals", fontsize=10)
        page.insert_text((60, bottom),
                         "Figure 1: Rainfall measured at all stations during the summer and winter seasons.",
                         fontsize=10)
        doc.saveIncr()


@pytest.mark.parametrize("two,bottom,status", [
    (False, 704, "Good"), (True, 704, "Good"), (False, 460, "Needs Revision"),
])
def test_final_figure_without_prose(tmp_path, two, bottom, status):
    path = tmp_path / "figure.pdf"
    display_page(path, two=two, bottom=bottom)
    paper = parse_paper_pdf(path)
    assert paper.is_two_col == two
    assert paper.main_core_end_page == 5 and paper.main_core_end_page_lines == 0
    assert paper.ref_start_page == 6
    assert len(paper.last_main_column_fills) == (2 if two else 1)
    row = rows(paper, page_limit=5)["SUB.1"]
    assert row["status"] == status and not row["blocks_gate"]
    assert "p.5" in row["value_and_range"]


@pytest.mark.parametrize("heading", ["Limitations", "Acknowledgments", "References", "Appendix"])
def test_display_after_main_boundary(tmp_path, heading):
    path = tmp_path / "closing.pdf"
    display_page(path, heading=heading)
    paper = parse_paper_pdf(path)
    assert any(c.page == 5 for c in paper.captions)
    assert paper.main_core_end_page == 4
    assert rows(paper, page_limit=4)["SUB.1"]["status"] == "Good"


def test_display_before_references_on_same_page(tmp_path):
    path = tmp_path / "shared.pdf"
    display_page(path, heading="References", heading_below=True, bottom=460)
    paper = parse_paper_pdf(path)
    assert paper.ref_start_page == paper.main_core_end_page == 5
    assert rows(paper)["SUB.1"]["priority"] == "Mid"


def test_only_figure_over_limit_blocks_strict(tmp_path):
    path = tmp_path / "overflow.pdf"
    display_page(path)
    report = tmp_path / "report.json"
    run = subprocess.run(
        [sys.executable, "-m", "paper_lint.cli", str(path), "--strict", "--only", "zlab",
         "--page-limit", "4", "--json", str(report)], timeout=90,
    )
    assert run.returncode == 1
    data = json.loads(report.read_text())
    assert not data["errors"] and data["paper"]["main_core_end_page"] == 5
    assert [r["id"] for r in data["checks"] if r["blocks_gate"]] == ["IN.page_limit"]
    assert not any(r["id"] == "SUB.1" for r in data["checks"])


def test_full_page_table_before_acknowledgments():
    path = Path(__file__).resolve().parents[1] / "data/corpus_pdfs/iclr2021_oral_50d95850.pdf"
    if not path.exists():
        pytest.skip("Local reference corpus unavailable")
    paper = parse_paper_pdf(path)
    assert any(t.page == 9 and t.caption_num == "2" for t in paper.tables)
    assert paper.main_core_end_page == 9 and paper.main_core_end_page_lines == 0
    assert paper.main_prose_end_page == 8 and paper.ref_start_page == 10
    assert len(paper.last_main_column_fills) == 1 and paper.last_main_column_fills[0] > .95
    assert "SUB.1" not in rows(paper)
    assert rows(paper, page_limit=9)["SUB.1"]["status"] == "Can Be Improved"

    # The frozen table metrics were calibrated through the last prose page.
    from paper_lint.visual_checks.measure import measure
    _, where, _ = measure(paper)
    assert "Table 1 p.6" in where["tab.rule_heavy"] and "Table 2 p.9" not in where["tab.rule_heavy"]


@pytest.mark.parametrize("graphic", ["frame", "edges", "image"])
@pytest.mark.parametrize("x0,x1,bottom,columns", [
    (60, 540, 704, (True, True)),
    (60, 540, 460, (True, True)),
    (60, 280, 704, (True, False)),
    (320, 540, 704, (False, True)),
])
def test_short_figure_caption_column_usage(tmp_path, graphic, x0, x1, bottom, columns):
    path = tmp_path / "columns.pdf"
    budget_pdf(path)
    with pm.open(path) as doc:
        page = doc.new_page(pno=4, width=600, height=800)
        rect = pm.Rect(x0, 92, x1, bottom - 25)
        if graphic == "edges":
            for a, b in ((rect.tl, rect.tr), (rect.tr, rect.br),
                         (rect.br, rect.bl), (rect.bl, rect.tl)):
                page.draw_line(a, b, width=.4)
        elif graphic == "image":
            pix = pm.Pixmap(pm.csRGB, pm.IRect(0, 0, 40, 50), False)
            pix.clear_with(120)
            page.insert_image(rect, pixmap=pix, keep_proportion=False)
        else:
            page.draw_rect(rect)
        caption = "Figure 1: Rainfall by region"
        start = (x0 + x1 - pm.get_text_length(caption, fontsize=10)) / 2
        page.insert_text((start, bottom), caption, fontsize=10)
        doc.saveIncr()
    paper = parse_paper_pdf(path)
    assert paper.is_two_col and paper.main_core_end_page == 5
    assert paper.main_core_end_page_lines == 0
    fills = paper.last_main_column_fills
    assert tuple(y > 0 for y in fills) == columns
    if all(columns):
        assert fills[0] == fills[1]
    assert max(fills) == (1 if bottom == 704 else pytest.approx(.625, abs=.01))
    row = rows(paper, page_limit=5)["SUB.1"]
    assert row["status"] == ("Good" if all(columns) and bottom == 704 else "Needs Revision")
    assert not row["blocks_gate"]


@pytest.mark.parametrize("graphic", ["frame", "image"])
@pytest.mark.parametrize("layout,expected", [
    ("crop-left", (1., 0.)), ("crop-right", (0., 1.)),
    ("touching", (1., 1.)), ("gutter", (1., 1.)),
    ("shared-short", (.625, .625)), ("independent", (1., .625)),
])
def test_visible_figure_panels(tmp_path, graphic, layout, expected):
    path = tmp_path / "panels.pdf"
    budget_pdf(path)
    with pm.open(path) as doc:
        page = doc.new_page(pno=4, width=600, height=800)

        def panel(x0, x1, bottom, crop=None):
            box = pm.Rect(x0, 92, x1, bottom - 25)
            if graphic == "image":
                pix = pm.Pixmap(pm.csRGB, pm.IRect(0, 0, 40, 50), False)
                pix.clear_with(120)
                page.insert_image(box, pixmap=pix, keep_proportion=False)
            else:
                page.draw_rect(box)
            if crop is not None:
                # Clip the wide source with an ordinary PDF graphics state.
                key = page.get_contents()[-1]
                clip = f"q {crop} 100 220 640 re W n\n".encode()
                doc.update_stream(key, clip + doc.xref_stream(key) + b"\nQ\n")

        def caption(center, bottom, number=1):
            text = f"Figure {number}: Rainfall by region."
            start = center - pm.get_text_length(text, fontsize=10) / 2
            page.insert_text((start, bottom), text, fontsize=10)

        if layout.startswith("crop"):
            left = 60 if layout == "crop-left" else 320
            panel(60, 540, 704, crop=left)
            caption(left + 110, 704)
        elif layout == "independent":
            panel(60, 280, 704)
            panel(320, 540, 460)
            caption(170, 704)
            caption(430, 460, 2)
        else:
            gap = 0 if layout == "touching" else 7
            bottom = 460 if layout == "shared-short" else 704
            panel(60, 300 - gap / 2, bottom)
            panel(300 + gap / 2, 540, bottom)
            caption(300, bottom)
        doc.saveIncr()

    paper = parse_paper_pdf(path)
    assert paper.is_two_col and paper.main_core_end_page == 5
    assert paper.last_main_column_fills == pytest.approx(expected, abs=.01)
    row = rows(paper, page_limit=5)["SUB.1"]
    assert row["status"] == ("Good" if min(expected) == 1 else "Needs Revision")
    assert not row["blocks_gate"]
