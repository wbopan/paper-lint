"""Checks for source-grounded reading pointers and their limits."""

import json
from pathlib import Path
import tempfile
import textwrap

import pymupdf

from paper_lint.corpus import slices
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.reading import REFERENCE, abstract_run, closing, parallel, reading_checks, reference


def test_consecutive_noun_lists():
    first = "We compare neural networks and linear models."
    second = "We measure training time and prediction accuracy."
    third = "We estimate storage costs and memory usage."
    count, where = abstract_run(f"{first} {second} {third}")
    assert count == 3 and "linear models" in where and "training time" in where
    assert abstract_run(f"{first} {first}")[0] == 1
    assert abstract_run(f"{first} We report all measurements. {second}")[0] == 1
    assert abstract_run(f"{first} We compare deep models and shallow models.")[0] == 1
    assert abstract_run(f"{first} We compare local estimates and decisions.")[0] == 1
    assert abstract_run(first)[0] is None


def test_intro_inventory():
    plan = "We evaluate the model on four datasets from two different domains."
    detail = "We compare the model with several alternatives at the same cost."
    result = "In both domains, the model outperforms the baseline."
    release = "We will release the evaluation code."
    summary = "In summary, we present a study of several methods for image classification."

    def tail(*sentences):
        return closing([("p.2", s) for s in sentences])

    assert tail(result, plan, detail) == (len((plan + " " + detail).split()), f"p.2 “{plan}” · p.2 “{detail}”")
    assert tail(plan, detail, result) == (0, "")
    assert tail(result, summary, release) == (len(summary.split()), f"p.2 “{summary}”")
    assert not tail(plan)[1]
    assert not tail(plan, detail, "Long " * 200 + "sentence.")[1]
    assert not tail("In summary, we present a study that finds better solutions.")[1]
    assert not tail("In summary, we present the first study of this task.")[1]


def test_ordered_passages():
    a = "A regional survey measures annual crop yields."
    b = "Local rainfall determines irrigation requirements."
    c = "The regional survey measures annual crop yields."
    d = "Local rainfall determines irrigation requirements in this region."
    intro = ("Introduction", "p.1", [a, b])
    related = ("Related Work", "p.2", [c, d])
    score, where = parallel([intro, related])
    assert score and all(sentence in where for sentence in (a, b, c, d))
    assert not parallel([intro, ("Related Work", "p.2", [d, c])])[1]
    assert not parallel([intro, ("Related Work", "p.2", [a, b])])[1]
    assert not parallel([intro, ("Conclusion", "p.2", [c, d])])[1]
    assert not parallel([intro, ("Related Work", "p.2", [c]), ("Related Work", "p.2", [d])])[1]


def test_appraisal_in_pdf():
    def inspect(phrase, final):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                for y, title, prose in [
                    (85, "Abstract", f"We introduce a {phrase} method to classify short passages."),
                    (190, "1 Introduction", f"Our {phrase} method combines votes from independent annotators."),
                    (300, "2 Conclusion", final),
                ]:
                    page.insert_text((70, y), title, fontname="hebo", fontsize=14)
                    page.insert_text((70, y + 20), textwrap.fill(prose, width=75), fontsize=10)
                doc.save(path)
            paper = parse_paper_pdf(path)
            return [r for r in reading_checks(paper) if r["id"] == "RD.praise"]

    rows = inspect("simple and effective", "This simple and effective method combines two votes.")
    assert len(rows) == 1
    assert not rows[0]["blocks_gate"] and rows[0]["priority"] == "Mid"
    assert all(s in rows[0]["where"] for s in ("Abstract", "Introduction", "Conclusion"))
    assert not inspect("simple and effective", "While simple and effective, this method needs two votes.")
    assert not inspect("independent and unbiased", "These independent and unbiased estimates differ.")


def test_reading_reference():
    rows = json.loads(REFERENCE.read_text())
    assert len(rows) == len({r["digest"] for r in rows}) == 171
    groups = slices(rows)
    assert len(groups["all"]) == 149
    assert len(groups["systems"]) == 22
    assert reference(rows, "systems") == groups["systems"]
    for corrupted in [rows[:-1], rows + [rows[0]], [rows[0], *rows[:-1]]]:
        try:
            reference(corrupted, "all")
        except ValueError as exc:
            assert "reading reference" in str(exc)
        else:
            raise AssertionError("Invalid reference accepted")


def test_reading_output_in_pdf():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "passages.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            sections = [
                ("Abstract", "We compare neural networks and linear models. "
                 "We measure training time and prediction accuracy."),
                ("1 Introduction", "A regional survey measures annual crop yields. "
                 "Local rainfall determines irrigation requirements. "
                 "We evaluate the model on four datasets from two different domains. "
                 "We compare the model with several alternatives at the same cost."),
                ("2 Related Work", "The regional survey measures annual crop yields. "
                 "Local rainfall determines irrigation requirements in this region."),
            ]
            for j, (title, prose) in enumerate(sections):
                page.insert_text((70, 85 + 130*j), title, fontname="hebo", fontsize=14)
                page.insert_text((70, 105 + 130*j), textwrap.fill(prose, width=75), fontsize=10)
            doc.save(path)
        paper = parse_paper_pdf(path)
        rows = {r["id"]: r for r in reading_checks(paper)}
        assert set(rows) == {"RD.abstract", "RD.parallel", "RD.preview"}
        assert all(r["priority"] == "Mid" and not r["blocks_gate"] for r in rows.values())
        assert "Introduction p.1" in rows["RD.preview"]["where"]
        assert "Related Work p.1" in rows["RD.parallel"]["where"]
        assert "training time" in rows["RD.abstract"]["where"]
        assert "n=149" in rows["RD.abstract"]["value_and_range"]
        assert "n=148" in next(r for r in reading_checks(
            paper, digest=slices(json.loads(REFERENCE.read_text()))["all"][0]["digest"]
        ) if r["id"] == "RD.abstract")["value_and_range"]
