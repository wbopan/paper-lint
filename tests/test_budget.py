"""Physical last-page usage and line endings on typeset pages."""
import json
import subprocess
import sys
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
