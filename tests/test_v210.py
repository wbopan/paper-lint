"""End-to-end scope and evidence regressions on locally typeset PDFs."""

from collections import Counter
from pathlib import Path

import pymupdf as pm
import pytest
from markdown_it import MarkdownIt

from paper_lint.pdf_parser import parse_paper_pdf, _analyze_table_region
from paper_lint.zlab_lint.checker import run_zlab_checks
from paper_lint.tex_utils import load_tex_project
from paper_lint.llm_lint.context import prepare
from paper_lint.visual_checks.printed import band_fill
from paper_lint.local import measure_labels
from paper_lint.framing import framing, spelled_folds
from paper_lint.layout import spot_blocks
from paper_lint.writing_lint.stats import extract_text_metrics


@pytest.fixture()
def paper(tmp_path):
    target = tmp_path / "main.pdf"
    with pm.open() as doc:

        def heading(title):
            page.insert_text((60, 65), title, fontsize=14, fontname="hebo")

        def paragraph(start, text):
            page.insert_text((60, start), text, fontsize=10)

        for i, title in enumerate(
            (
                "Abstract",
                "2 Experiments",
                "Limitations",
                "References",
                "A Appendix",
                "B Details",
                "C Measurements",
                "D References",
            )
        ):
            page = doc.new_page()
            heading(title)
            paragraph(
                92,
                "In order to study novel ideas we leverage local evidence cleanly.\n"
                "It is widely believed that we can't obtain a fivefold gain, e.g. for this problem.\n"
                f"The result is clear: Precisely {i} studies cite Section ?? and Table ??.",
            )
            if i == 0:
                page.insert_text(
                    (60, 160), "1 Introduction", fontsize=14, fontname="hebo"
                )
            if i in (0, 1, 2, 4, 5, 6):
                for j in range(17):
                    paragraph(
                        190 + 14 * j,
                        f"Sample {i} trial {j} measures the distribution of points over several consecutive days.",
                    )
            if i == 4:
                paragraph(
                    490,
                    "See Table 1 for additional results. Smith (Smith, 2020) compares W ORLD - M AKER.",
                )
                paragraph(
                    520,
                    "These lines use hyphen-\nation to test consecu-\ntive line endings with arti-\nficial text and addi-\ntional words.",
                )
            if i == 5:
                page.insert_text((95, 515), "Small axis", fontsize=4)
                page.draw_rect((75, 480, 325, 540))
                page.insert_text(
                    (62, 560),
                    "Figure 1: W ORLD M AKER novel results for Section ??.",
                    fontsize=9,
                )
            if i == 6:
                page.insert_text(
                    (62, 470), "Table 1: Results from our measurements.", fontsize=9
                )
                for y in (480, 495, 540):
                    page.draw_line((65, y), (365, y), width=0.5)
                for j, name in enumerate(("Method", "Control", "Target", "Other")):
                    for x, cell in zip(
                        (70, 220, 300), (name, "??" if j == 1 else "23", "42")
                    ):
                        page.insert_text((x, 490 + j * 14), cell, fontsize=6)
        doc.save(target)
    return parse_paper_pdf(target)


def test_pdf_scope(paper):
    issues = run_zlab_checks(paper)["findings"]
    for rule in ("L.1", "L.2", "L.5", "L.6", "L.8", "L.10", "AP.4", "F.4"):
        found = [f["location"] for f in issues if f["rule"] == rule]
        assert all(
            any(f"p.{i} " in loc for loc in found) for i in (1, 2, 3, 5, 6, 7)
        ), (rule, found)
        assert not any("p.4 " in loc or "p.8 " in loc for loc in found)
    assert not any(f.get("match") in {"ORLD", "AKER"} for f in issues)
    assert any(f["rule"] == "LA.4" and f["severity"] == "WARN" for f in issues)
    assert sum(f["rule"] == "AP.4" for f in issues) >= 14
    assert len(list(spelled_folds(paper))) == 6
    assert len([p for p in spot_blocks(paper) if "cleanly" in p.text]) == 6
    for key in ("FG.4", "FG.6"):
        assert any(
            f["rule"] == key and f["location"].startswith("Appendix") for f in issues
        )
    labels, fonts = measure_labels(paper)
    assert any(f["minimum"] < 5 and f["location"].startswith("Appendix") for f in fonts)
    assert "small axis" not in labels


def test_tex_locations(paper):
    root = Path(paper.path).parent
    tex = root / "main.tex"
    tex.write_text(r"""\documentclass{article}
\usepackage{acl}
\begin{document}
\paragraph{With punctuation.}
\appendix
\section{More}
\input{extra}
\end{document}""")
    (root / "extra.tex").write_text(
        "\\subsubsection{Details}\n"
        + "".join(
            r"""\paragraph{Heading %d} This --- "case" has 12.34\%% in Figure \ref{x%d} \cite{a%d} %% TODO"""
            % (i, i, i)
            + "\n"
            for i in range(7)
        )
        + r"""\begin{tabular}{c|c}a & b\end{tabular}
\includegraphics{test.png}
\label{fig:unused}
\textcolor{white}{This is a long passage with more than twenty complete words that readers cannot see on a normal page in print.}
$1\%$ $2\%$ 3\% 4\%
fine-tune fine-tune finetune finetune
"""
    )
    bib = root / "main.bib"
    bib.write_text(
        "".join(
            "@inproceedings{a%d,booktitle={Proceedings of the International Conference on Studies}}\n"
            % i
            for i in range(7)
        )
    )
    (root / "main.log").write_text(r"""(./main.tex (./extra.tex
Overfull \hbox (7.2pt too wide) in alignment at lines 2--3
Overfull \hbox (9pt too wide) detected at line 4
)
Overfull \hbox (6pt too wide) in paragraph at lines 3--5
""")
    project = load_tex_project(tex, explicit_bib=bib)
    rows = run_zlab_checks(paper, tex_proj=project)["findings"]
    counts = Counter(f["rule"] for f in rows)
    for key in ("F.2", "F.5", "F.6", "F.8", "F.9", "C.5", "C.6", "SUB.3"):
        found = [
            f["source_loc"]
            for f in rows
            if f["rule"] == key and f["severity"] == "WARN"
        ]
        assert len(set(found)) == 7, (key, found)
    for key in ("S.12", "F.1", "F.7", "IN.invisible_text", "FG.1", "FG.2", "FG.3"):
        assert counts[key], key
    assert all(
        x["severity"] == "FAIL" and x["zone"] == "appendix"
        for x in rows
        if x["rule"] in {"FG.1", "FG.2", "FG.3"}
    )
    assert {"extra.tex:2", "extra.tex:4", "main.tex:3"} <= {
        f["source_loc"] for f in rows if f["rule"] == "LA.3"
    }


@pytest.mark.parametrize(
    "colors,loud",
    [
        (["EEF2F6", "F7F8FA", "FBF0EB"], False),
        (["EAF0F7", "F7F9FC", "EBF4F3"], False),
        (["FF3300"], True),
        (["E1F6ED", "FAE2ED", "E5E8FA"], True),
    ],
)
def test_palette(paper, colors, loud):
    with pm.open() as doc:
        page = doc.new_page()
        for j, color in enumerate(colors):
            page.draw_rect(
                (60, 70 + 15 * j, 380, 85 + 15 * j),
                fill=tuple(c / 255 for c in bytes.fromhex(color)),
                color=None,
            )
        for j in range(4):
            page.insert_text(
                (70, 80 + 15 * j), f"Method {j}      1       2", fontsize=8
            )
            page.draw_rect(
                (220, 73 + 15 * j, 245, 78.5 + 15 * j), fill=(1, 0, 0), color=None
            )
        t = _analyze_table_region(
            page, pm.Rect(60, 70, 380, 130), "7", 595, 842, page.get_drawings()
        )
        t.zone = "appendix"
        paper.tables = [t]
        rows = run_zlab_checks(paper)["findings"]
        assert (
            any(f["rule"] == "FG.8" and "heavy fills" in f["message"] for f in rows)
            == loud
        )
        assert bool(t.n_fill_colors) == (colors == ["FF3300"])
        page.draw_rect((50, 160, 450, 180), fill=(0.83,) * 3, color=None)
        page.insert_text((200, 176), "Narrow")
        assert band_fill(page, pm.Rect(50, 160, 450, 180), 50, 450) < 0.5


def test_optional_context(paper):
    assert "Appendix Table" not in "".join(prepare(paper)[0])
    chunks, coverage, story, *_ = prepare(paper, budget=1800, supplement=True)
    assert "Appendix Table" in "".join(chunks) and "post_conclusion" in "".join(chunks)
    assert coverage["supplementary_omitted"] > 0 and "post_conclusion" not in story


def test_integrity_and_point_scope(paper):
    from dataclasses import replace
    from paper_lint.patterns import visuals
    from paper_lint.proofreading import vectors
    from paper_lint.local import phrase_bursts
    from paper_lint.layout import layout_findings
    import json

    source = next(p for p in paper.paragraphs if p.zone == "appendix")
    paper.citation_style = "numbered"
    paper.ref_numbers = set(range(1, 11))
    paper.n_references = 10
    before = extract_text_metrics(paper)
    paragraph = "Many readers use the same data to compare each of the different methods in the study."
    paper.paragraphs.extend(
        [
            replace(
                source, text=paragraph, inline_bold_phrases=["one", "two", "three"]
            ),
            replace(source, text=paragraph, page_start=6, page_end=6),
            replace(
                source,
                text="Previous studies [41, 42, 43, 44, 45] find different outcomes.",
            ),
            replace(
                source,
                text="Previous studies [46, 47] find different outcomes.",
                section="B References",
            ),
            replace(
                source, text="We find that " + "so that readers compare results " * 5
            ),
            replace(
                source, n_lines=3, last_line_text="(Table 1).", non_prose_tail=False
            ),
            replace(
                source,
                n_lines=3,
                last_line_text="the values.",
                line_pages=[5, 5, 6],
                page_end=6,
                line_texts=["We compare", "the methods and report", "the values."],
                non_prose_tail=False,
            ),
            replace(
                source,
                n_lines=3,
                last_line_text="the differences.",
                is_widow_para=True,
                line_texts=["We compare", "the methods and report", "the differences."],
                non_prose_tail=False,
            ),
        ]
    )
    paper.tables[0].row_labels = ["New (with extra time for verification)"]
    after = extract_text_metrics(paper)
    for key in ("main_words", "dup_para_pct", "table_row_paren_max_words"):
        assert str(before["metrics"][key]) == str(after["metrics"][key])
    flags = {
        x["rule"]: x
        for x in after["evidence"]["degenerate_prose_flags"]
        if "location" in x
    }
    assert "Appendix" in flags["IN.duplicate_prose"]["location"]
    assert (
        "[41]" in flags["IN.invalid_cites"]["location"]
        and "[46]" not in flags["IN.invalid_cites"]["location"]
    )
    assert "Appendix" in after["evidence"]["table_long_row_parens"][0]["table"]
    assert any("Appendix" in item for item in framing(paper)[2])
    assert any(item[1] == "so that" for item in phrase_bursts(paper))
    z = run_zlab_checks(paper)["findings"]
    for rule in ("F.3", "LA.1c"):
        assert any(f["rule"] == rule and "Appendix" in f["location"] for f in z)
    refs = json.loads(
        (Path(__file__).parents[1] / "paper_lint/data/ref_stats.json").read_text()
    )["layout"]
    findings = layout_findings(paper, 500, refs, {"zlab"})
    for rule in ("LY.dangling_cite", "LY.page_widow"):
        assert any(x["rule"] == rule and "Appendix" in x["location"] for x in findings)
    t = paper.tables[0]
    t.cell_rows = [["Model", "1", "2"], ["Test", "1/2 (3/4)", "2"]]
    assert "Appendix" in visuals(paper)["tbl.all_slash_group_any"][1]
    main = replace(t, zone="main_core", page=1)
    assert "Appendix" in vectors([main, t])["tvec.both_same_rounded_any"][1]


def test_render_all_points(paper):
    from paper_lint.checks import fixed_checks
    from paper_lint.report import _markdown_location

    result = dict(
        zlab=run_zlab_checks(paper),
        text_stats={"evidence": {}},
        layout_findings=[],
        llm=None,
        figlint=dict(figures=[], consistency_flags=[]),
        raw_metrics={},
    )
    rows = {row["id"]: row for row in fixed_checks(result, paper)}
    assert rows["AP.4"]["where"].count("char ") == sum(
        f["rule"] == "AP.4" for f in result["raw_findings"]
    )
    assert "Appendix" in rows["AP.4"]["where"]
    html = MarkdownIt().render(
        _markdown_location("a `b **first\n** and `c ** second **")
    )
    assert "**" not in html and html.count("<strong>") == 2


def test_embedded_stars_in_evidence():
    from paper_lint.report import _markdown_location

    text = "**Cora*, Citeseer*, Pubmed*, and** · **(* proof *) **"
    html = MarkdownIt().render(_markdown_location(text))
    assert "<strong>Cora*, Citeseer*, Pubmed*, and</strong>" in html
    assert "<strong>(* proof *)</strong>" in html
    assert "**" not in html


def test_multi_entry_source_evidence(paper):
    root = Path(paper.path).parent
    tex = root / "main.tex"
    tex.write_text(r"""\begin{document}
\appendix
\textcolor{white}{Some words are hidden from people who read the printed text.}
\textcolor{white}{Even more words are hidden from readers of this study.}
$1\%$ $2\%$ 3\% 4\%
\end{document}""")
    bib = root / "main.bib"
    bib.write_text(
        "".join("@misc{item%d,volume={1},journal={arXiv}}\n" % i for i in range(8))
    )
    rows = run_zlab_checks(paper, tex_path=tex, bib_path=bib)["findings"]
    assert Counter(f["severity"] for f in rows if f["rule"] == "C.6") == {
        "WARN": 8,
        "INFO": 16,
    }
    assert {f["source_loc"] for f in rows if f["rule"] == "C.6"} == {
        f"main.bib:{i}" for i in range(1, 9)
    }
    from paper_lint.checks import fixed_checks

    result = dict(
        zlab={"findings": rows},
        text_stats={"evidence": {}},
        layout_findings=[],
        llm=None,
        figlint=dict(figures=[], consistency_flags=[]),
        raw_metrics={},
    )
    c6 = next(r for r in fixed_checks(result, paper) if r["id"] == "C.6")
    assert "For reference only" in c6["where"] and not c6["blocks_gate"]
    assert c6["where"].count("main.bib:") == 24
    assert len([f for f in rows if f["rule"] == "F.7"]) == 4
    assert {f["source_loc"] for f in rows if f["rule"] == "IN.invisible_text"} == {
        "main.tex:3",
        "main.tex:4",
    }


def test_multiple_ref_keys_and_locations(paper):
    root = Path(paper.path).parent
    tex = root / "main.tex"
    tex.write_text(
        "\\begin{document}\n"
        + "".join("\\ref{r%d} \\label{duplicate}\n" % i for i in range(8))
        + "\\ref{r0}\n\\end{document}"
    )
    rows = run_zlab_checks(paper, tex_path=tex)["findings"]
    refs = [
        x
        for x in rows
        if x["rule"] == "AP.4" and x["source_loc"].startswith("main.tex:")
    ]
    assert len(refs) == 17
    assert {x["source_loc"] for x in refs} == {f"main.tex:{i}" for i in range(2, 11)}
    (root / "main.log").write_text(
        "".join(
            "LaTeX Warning: Reference `r%d' on page 1 undefined\n" % i for i in range(8)
        )
    )
    rows = run_zlab_checks(paper, tex_path=tex)["findings"]
    assert {
        x["search"]
        for x in rows
        if x["rule"] == "AP.4" and x["source_loc"] == "main.log"
    } == {f"r{i}" for i in range(8)}


def test_appendix_geometry_and_reference_masks(paper):
    from paper_lint.visual_checks.printed import measure
    from paper_lint.visual_checks.geometry import columns
    from paper_lint.visuals import visuals
    from paper_lint.patterns import visuals as patterns
    from paper_lint.layout import layout_findings
    import json

    output = Path(paper.path).with_name("overlay.pdf")
    paper.text_frame = (475, 720)
    with pm.open(paper.path) as doc:
        col = columns(paper, doc)[0]
        for i in (3, 4, 5, 6, 8):
            page = doc[i - 1]
            for j in range(10):
                page.insert_text(
                    (20, 80 + 12 * j), str(i * 100 + j), fontsize=8, color=(0.75,) * 3
                )
            page.insert_text((100, 200), "BBBB", fontsize=10)
            page.insert_text(
                (100, 200), str(i * 100 + 10), fontsize=8, color=(0.75,) * 3
            )
            page.insert_text((col.x1 - 30, 200), "target", fontsize=10)
            page.insert_text((col.x0, 213), "target", fontsize=10)
            for rect in (
                (col.x1 - 30, 192, col.x1, 202),
                (col.x0 - 1, 200, col.x0 + 1, 202),
                (col.x0, 205, col.x0 + 30, 215),
            ):
                page.insert_link(
                    dict(
                        kind=pm.LINK_URI,
                        uri="https://example.org/",
                        **{"from": pm.Rect(rect)},
                    )
                )
            if i in (4, 8):
                paper.reference_boxes.setdefault(i, []).append((50, 70, 560, 230))
        page = doc[5]
        for x, label in [(80, "(a) Input"), (220, "(b) Output")]:
            page.insert_text((x, 489), label, fontsize=7)
        for j, label in enumerate(("Model", "Model-1.0", "Model-1.2")):
            page.insert_text((175, 501 + j * 10), label, fontsize=7)
        doc[6].insert_text(
            (80, 510), "time money USD tokens steps accuracy", fontsize=7
        )
        doc.save(output)
    paper.path = str(output)
    values, where, _ = measure(paper)
    for key in ("review.collision", "route.third"):
        assert values[key] == 3, (key, where[key])
        assert all(f"p.{i} " in where[key] for i in (3, 5, 6))
    assert "Appendix" in visuals(paper)[1][0]
    observed = patterns(paper)
    for key in ("panel.native_headed_count", "version.native_local_short_decimal"):
        assert "Appendix" in observed[key][1]
    refs = json.loads(
        (Path(__file__).parents[1] / "paper_lint/data/ref_stats.json").read_text()
    )["layout"]
    findings = layout_findings(paper, 500, refs, {"figure"})
    for key in ("FG.shadow_gradient", "FG.text_overload"):
        assert any(x["rule"] == key and "Appendix" in x["location"] for x in findings)


def test_referent_zones(paper):
    from dataclasses import replace
    from paper_lint.referents import referent_checks
    from paper_lint.discourse import body, Syntax

    assert "Appendix" in body(paper, Syntax([]))["call.double"][1]
    paper.tables[0].cell_rows = [
        ["Model", "Valid tests"],
        ["GroupA", "12"],
        ["GroupB", "22"],
        ["GroupC", "43"],
    ]
    example = (
        "GroupA and GroupB completed 20 shared tasks. GroupC passed 80% of these tasks. "
        "We compare small models with large models that perform well."
    )
    paper.paragraphs = [
        replace(
            paper.paragraphs[0],
            text=example,
            section=title,
            zone=zone,
            page_start=i,
            page_end=i,
        )
        for i, title, zone in [
            (1, "Abstract", "abstract"),
            (3, "Limitations", "post_conclusion"),
            (5, "Appendix", "appendix"),
            (8, "D References", "appendix"),
        ]
    ]
    rows = {r["id"]: r["where"] for r in referent_checks(paper)}
    for key in ("REF.relative", "REF.denominator"):
        assert all(f"p.{i} " in rows[key] for i in (1, 3, 5))
        assert "p.8" not in rows[key]


def test_supplementary_float_regressions():
    from paper_lint.patterns import visuals
    from paper_lint.visual_checks.printed import measure

    corpus = Path(__file__).parents[1] / "data/corpus_pdfs"
    if not corpus.exists():
        pytest.skip("Optional corpus PDFs unavailable")
    paper = parse_paper_pdf(corpus / "iclr2022_oral_f22889f8.pdf")
    values, where, _ = measure(paper)
    assert (
        values["rail.foreign"] <= 3.5
        and "Appendix · Figure 2 p.26" in where["rail.foreign"]
    )
    paper = parse_paper_pdf(corpus / "acl2023_54021c864f.pdf")
    assert any(
        x["rule"] == "FG.7" and x["location"].startswith("Appendix")
        for x in run_zlab_checks(paper)["findings"]
    )
    paper = parse_paper_pdf(corpus / "acl_2022_naacl_main_36.pdf")
    assert any(
        x["rule"] == "LA.2" and "Appendix" in x["location"]
        for x in run_zlab_checks(paper)["findings"]
    )
    paper = parse_paper_pdf(corpus / "icml2023_cc640555fc.pdf")
    table = next(t for t in paper.tables if t.page == 6 and t.caption_num == "1")
    table.zone = "appendix"
    assert "Appendix · Table 1 p.6" in visuals(paper)["click.main_leak"][1]
    table.zone = "references"
    assert visuals(paper)["click.main_leak"][0] == 0


def test_single_column_proofs_after_two_column_body():
    corpus = Path(__file__).parents[1] / "data/corpus_pdfs"
    if not corpus.exists():
        pytest.skip("Optional corpus PDFs unavailable")
    paper = parse_paper_pdf(corpus / "icml2022_spotlight_jourdan22a.pdf")
    assert paper.is_two_col
    # Centered captions and the formula fragments below them sit inside
    # one full-width text block in this supplement.
    assert not [
        row
        for row in paper.overfull_lines
        if row["page"] in (12, 14) and row["col"] == 0
    ]


def numbered_paper(
    path,
    main,
    extra,
    bibliography=None,
    captions=0,
    labels=range(11, 16),
    caption_cites="",
    split_at=None,
    caption_x=55,
):
    with pm.open() as doc:

        def heading(name, y=65):
            page.insert_text((55, y), name, fontname="hebo", fontsize=14)

        def line(text, y):
            page.insert_text((55, y), text, fontsize=10)

        page = doc.new_page()
        heading("Abstract")
        line("We compare the different traffic patterns in two cities.", 93)
        heading("1 Introduction", 125)
        for i in range(24):
            line(
                f"Observation {i} shows changes in the number of trips to the city center during the day.",
                150 + i * 13,
            )
        line(f"We build on earlier measurements {main} for the comparison.", 480)
        page = doc.new_page()
        heading("References")
        for i in range(1, 11):
            line(
                f"[{i}] A study of changes in travel time for region {i}. Research Journal, {2000 + i}.",
                84 + i * 16,
            )
        page = doc.new_page()
        heading("A Appendix")
        line(
            f"Our analysis uses the following studies {extra} to validate the numbers.",
            95,
        )
        if bibliography:
            heading(bibliography, 140)
            for i, label in enumerate(labels):
                if i == split_at:
                    page = doc.new_page()
                line(
                    f"[{label}] Additional survey records {i}. Section ?? in order to compare rates.",
                    165 + i * 17,
                )
            heading("C Details", 277)
            line(
                "Here we present the supporting analysis in order to clarify our approach.",
                310,
            )
        if caption_cites:
            page.draw_rect((60, 350, 410, 410))
            page.insert_text((185, 380), "Survey", fontsize=8)
            page.insert_text(
                (caption_x, 430),
                f"Figure 1: An earlier analysis {caption_cites} of trip rates.",
                fontsize=10,
            )
        for i in range(captions):
            page.draw_rect((60, 130 + i * 110, 410, 190 + i * 110))
            line(
                f"Figure {i + 1}: Action-level probability calibration plot.",
                210 + i * 110,
            )
        doc.save(path)
    return parse_paper_pdf(path)


@pytest.mark.parametrize(
    "main,extra,expected",
    [
        ("[41, 42, 43]", "", {"Main"}),
        ("[41, 42, 43]", "[1, 2, 3, 4, 5]", {"Main"}),
        ("[1, 2, 3, 4, 5]", "[41, 42, 43]", {"Appendix"}),
        ("[41, 42, 43]", "[41, 42, 43]", {"Main", "Appendix"}),
    ],
)
def test_independent_citation_denominators(tmp_path, main, extra, expected):
    paper = numbered_paper(tmp_path / "numbered.pdf", main, extra)
    flags = extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
    invalid = [f for f in flags if f["rule"] == "IN.invalid_cites"]
    assert {f["message"].split()[0] for f in invalid} == expected
    assert all(
        f["confirmed"] and "3/3" in f["message"] and "[43]" in f["location"]
        for f in invalid
    )


@pytest.mark.parametrize(
    "title",
    [
        "B References",
        "B Supplementary References",
        "B Additional References",
        "B Appendix Bibliography",
        "Appendix B: Supplemental Bibliography",
        "Supplementary References",
        "Additional Bibliography",
    ],
)
def test_supplementary_reference_boundaries(tmp_path, title):
    paper = numbered_paper(tmp_path / "second.pdf", "[1, 2, 3, 4, 5]", "", title)
    assert paper.n_references == 10
    assert len(paper.reference_boxes[3]) >= 5
    assert not any("Additional survey records" in p.text for p in spot_blocks(paper))
    chunks = " ".join(prepare(paper, supplement=True)[0])
    assert "Additional survey records" not in chunks and "supporting analysis" in chunks
    issues = run_zlab_checks(paper)["findings"]
    assert not any(f["rule"] == "AP.4" for f in issues)
    assert any(f["rule"] == "L.1" and "C Details" in f["location"] for f in issues)
    assert not any(
        f["rule"] in ("IN.invalid_cites", "C.out_of_range")
        for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
    )


def test_caption_rating_and_reference_builder(tmp_path, monkeypatch):
    import json
    from paper_lint.checks import semantic_checks
    from paper_lint.semantic_lint import run, read_reference

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.build_ref_stats import _parse_one

    path = tmp_path / "caps.pdf"
    paper = numbered_paper(path, "[1, 2, 3]", "", captions=5)
    item = dict(
        id="sample",
        venue="ACL",
        year=2022,
        tier="Oral",
        genre="nlp",
        title="Sample",
        local_pdf=str(path),
    )
    built = _parse_one(item)
    assert built["sections"]["caption_stacks"] == 0
    baseline = json.loads(
        (Path(__file__).parents[1] / "paper_lint/data/ref_stats.json").read_text()
    )
    result = run(paper, "all", read_reference("all", 149))
    row = next(semantic_checks(result, baseline["all"]))
    assert row["status"] == "Good" and result["main_caption_stack_count"] == 0
    assert row["where"].count("Appendix") == 5
    assert all(f"Figure {i} p.3" in row["where"] for i in range(1, 6))


@pytest.mark.parametrize(
    "extra,missing,confirmed",
    [
        ("[1, 5, 11, 13, 15]", (), False),
        ("[11, 13, 15, 44, 45]", (44, 45), False),
        ("[11-15]", (12, 14), False),
        ("[41-45]", (41, 42, 43, 44, 45), True),
    ],
)
def test_supplementary_citations_and_gaps(tmp_path, extra, missing, confirmed):
    paper = numbered_paper(
        tmp_path / "refs.pdf",
        "[1, 2, 3]",
        extra,
        "B Supplementary References",
        labels=[11, 13, 15],
        caption_cites=extra,
    )
    assert paper.supplementary_ref_numbers == {11, 13, 15}
    assert any(p.section == "C Details" and "supporting analysis" in p.text for p in spot_blocks(paper))
    assert not any("Additional survey records" in p.text for p in spot_blocks(paper))
    assert paper.n_references == 10 and paper.ref_numbers == set(range(1, 11))
    assert (
        len(paper.ref_entries) == 10
        and "Additional survey records" not in paper.ref_raw_text
    )
    assert any(c.zone == "appendix" and extra in c.text for c in paper.captions)
    result = extract_text_metrics(paper)
    assert result["metrics"]["total_references"] == 10
    flags = [
        f
        for f in result["evidence"]["degenerate_prose_flags"]
        if f["rule"] in {"IN.invalid_cites", "C.out_of_range"}
    ]
    assert len(flags) == (2 if missing else 0)
    for item, kind in zip(flags, ("prose", "captions")):
        assert f"Appendix {kind}: {len(missing)}/5" in item["message"]
        assert item["location"] == ", ".join(f"Appendix · p.3 [{n}]" for n in missing)
        assert item["confirmed"] is confirmed


def test_supplement_never_validates_main_citations(tmp_path):
    paper = numbered_paper(
        tmp_path / "independent.pdf",
        "[11, 12, 13]",
        "[11-15]",
        "B Supplementary References",
        caption_cites="[11-15]",
    )
    flags = [
        f
        for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
        if f["rule"] == "IN.invalid_cites"
    ]
    assert len(flags) == 1 and flags[0]["confirmed"]
    assert flags[0]["message"].startswith("Main prose: 3/3")
    assert flags[0]["location"] == "p.1 [11], p.1 [12], p.1 [13]"


@pytest.mark.parametrize(
    "title,split_at,caption_x",
    [
        ("B Supplementary References", 1, 55),
        ("B Supplementary References", 3, 55),
        ("References", None, 155),
    ],
)
def test_bibliography_before_figure(tmp_path, title, split_at, caption_x):
    paper = numbered_paper(
        tmp_path / "continued.pdf",
        "[1, 2, 3]",
        "[42, 43, 44]",
        title,
        labels=[11, 42, 43, 44],
        caption_cites="[42, 43, 44]",
        split_at=split_at,
        caption_x=caption_x,
    )
    assert paper.ref_numbers == set(range(1, 11))
    assert paper.supplementary_ref_numbers == {11, 42, 43, 44}
    assert paper.captions[0].page == (4 if split_at else 3)
    assert paper.captions[0].zone == "appendix"
    assert len(paper.figure_regions) == 1 and paper.figure_regions[0].n_words == 1
    chunks = " ".join(prepare(paper, supplement=True)[0])
    assert "supporting analysis" in chunks and "Additional survey records" not in chunks
    assert not any(
        f["rule"] in ("IN.invalid_cites", "C.out_of_range")
        for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
    )


@pytest.mark.parametrize(
    "label,size",
    [
        ("(1) Input", 9),
        ("[1] Input", 9),
        ("[1] Smith et al.", 9),
        ("[1] We count trips by region and time.", 10),
    ],
)
@pytest.mark.parametrize("layout", ["main", "appendix", "continued", "after_list"])
def test_numbered_figure_labels(tmp_path, label, size, layout):
    source = tmp_path / "source.pdf"
    target = tmp_path / "numbered_figure.pdf"
    numbered_paper(
        source,
        "[1, 2, 3]",
        "[11-15]" if layout == "continued" else "[2]",
        "Supplementary References" if layout == "continued" else None,
        split_at=4,
    )
    with pm.open(source) as doc:
        page = doc[0] if layout == "main" else doc[-1]
        if layout == "after_list":
            page.insert_text((55, 160), "B References", fontname="hebo", fontsize=14)
            page.insert_text((55, 190), "[11] A regional study of trip durations.", fontsize=10)
        page.draw_rect((60, 550, 450, 660))
        page.draw_rect((95, 570, 275, 645))
        page.insert_text((105, 585), "Small sample label", fontsize=4)
        page.insert_text((105, 610), label, fontsize=size)
        page.insert_text((280, 630), "Measured result", fontsize=9)
        page.insert_text(
            (60, 680),
            "Figure 1: Survey estimates for the duration of trips in two different regions.",
            fontsize=10,
        )
        doc.save(target)
    paper = parse_paper_pdf(target)
    _, fonts = measure_labels(paper)
    assert len(fonts) == 1
    assert fonts[0]["zone"] == ("main_core" if layout == "main" else "appendix")
    assert fonts[0]["minimum"] == 4 and "Small sample label" in fonts[0]["text"]
    expected = {"continued": set(range(11, 16)), "after_list": {11}}
    assert paper.supplementary_ref_numbers == expected.get(layout, set())


@pytest.mark.parametrize("last_on_previous_page", [39, 43, 44])
@pytest.mark.parametrize(
    "label,cites,missing",
    [
        ("[45] Input", "[45, 46, 47]", True),
        ("(45) Input", "[45, 46, 47]", True),
        ("[1] Earlier work", "[42, 43, 44]", False),
    ],
)
def test_segmented_frame_after_bibliography(
    tmp_path, last_on_previous_page, label, cites, missing
):
    source = tmp_path / "source.pdf"
    target = tmp_path / "frame.pdf"
    numbered_paper(source, "[1, 2, 3]", cites)
    with pm.open(source) as doc:
        page = doc[-1]
        page.insert_text((55, 145), "Supplementary References", fontname="hebo", fontsize=14)
        for n in range(11, 45):
            if n == last_on_previous_page + 1:
                page = doc.new_page()
            y = 170 + (n - 11) * 17 if n <= last_on_previous_page else 75 + (n - 40) * 17
            page.insert_text((55, y), f"[{n}] Trip lengths in region {n}. Survey, 2020.", fontsize=10)
        if last_on_previous_page == 44:
            page = doc.new_page()
            page.insert_text((55, 75), "B Results", fontname="hebo", fontsize=14)
            page.insert_text(
                (55, 100), "We measure the changes in trip duration across the study regions.",
                fontsize=10,
            )
        # A TeX frame can be four separate paths with no enclosing rectangle.
        corners = [(180, 180), (410, 180), (410, 270), (180, 270), (180, 180)]
        for start, end in zip(corners, corners[1:]):
            page.draw_line(start, end, width=0.4)
        page.insert_text((195, 200), "Sample groups", fontsize=4)
        page.insert_text((195, 225), label, fontsize=10)
        page.insert_text((315, 253), "Survey data", fontsize=10)
        page.insert_text(
            (70, 295),
            "Figure 1: Prior measurements of travel times for the study regions [42, 43, 44].",
            fontsize=10,
        )
        doc.save(target)

    paper = parse_paper_pdf(target)
    assert paper.ref_numbers == set(range(1, 11))
    assert paper.supplementary_ref_numbers == set(range(11, 45))
    if last_on_previous_page == 44:
        assert any("changes in trip duration" in b.text for b in spot_blocks(paper))
        assert "changes in trip duration" in " ".join(prepare(paper, supplement=True)[0])
    flags = [
        f for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
        if f["rule"] in {"IN.invalid_cites", "C.out_of_range"}
    ]
    assert len(flags) == int(missing)
    if missing:
        assert flags[0]["rule"] == "IN.invalid_cites" and flags[0]["confirmed"]
        assert "Appendix prose: 3/3" in flags[0]["message"]
    _, fonts = measure_labels(paper)
    assert len(fonts) == 1 and fonts[0]["minimum"] == 4
    assert fonts[0]["text"] == "Sample groups" and fonts[0]["zone"] == "appendix"


@pytest.mark.parametrize("zone", ["main_core", "appendix"])
@pytest.mark.parametrize("new_page", [False, True])
@pytest.mark.parametrize(
    "prose,rule,fraction",
    [
        (["We follow earlier studies [41, 42, 43]."], "IN.invalid_cites", "3/3"),
        (["See [1, 2, 3]."], None, None),
        (
            [
                "We follow the protocols used in earlier studies [41, 42, 43].",
                "For comparison, see [1, 2, 3].",
            ],
            "C.out_of_range",
            "3/6",
        ),
    ],
)
def test_short_prose_above_frame(tmp_path, zone, new_page, prose, rule, fraction):
    source = tmp_path / "source.pdf"
    target = tmp_path / "short.pdf"
    numbered_paper(source, "", "")
    with pm.open(source) as doc:
        if zone == "appendix":
            page = doc[-1]
            page.insert_text((55, 140), "Supplementary References", fontname="hebo", fontsize=14)
            page.insert_text((55, 170), "[11] Survey of travel in coastal cities.", fontsize=10)
            page = doc.new_page()
            title = "B Results"
        else:
            page = doc.new_page(pno=1)
            title = "2 Results"
        page.insert_text((55, 75), title, fontname="hebo", fontsize=14)
        for i, sentence in enumerate(prose):
            page.insert_text((55, 100 + i * 18), sentence, fontsize=10)
        if new_page:
            page = doc.new_page() if zone == "appendix" else doc.new_page(pno=2)
        # Leave only a normal paragraph break between the short line and frame.
        y = 80 if new_page else 115 + 18 * (len(prose) - 1)
        corners = [(180, y), (410, y), (410, y + 85), (180, y + 85), (180, y)]
        for start, end in zip(corners, corners[1:]):
            page.draw_line(start, end, width=0.4)
        page.insert_text((195, y + 20), "Small text", fontsize=4)
        page.insert_text((195, y + 45), "See [45, 46, 47].", fontsize=10)
        page.insert_text((310, y + 74), "Measured result", fontsize=9)
        page.insert_text(
            (70, y + 110),
            "Figure 1: Estimates of trip durations across regions for the study participants.",
            fontsize=10,
        )
        doc.save(target)
    paper = parse_paper_pdf(target)
    text = " ".join(b.text for b in spot_blocks(paper) if b.zone == zone)
    context = " ".join(prepare(paper, supplement=True)[0])
    for sentence in prose:
        assert sentence in text and sentence in context
    assert "See [45, 46, 47]." not in text
    flags = [
        f for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
        if f["rule"] in {"IN.invalid_cites", "C.out_of_range"}
    ]
    assert [f["rule"] for f in flags] == ([rule] if rule else [])
    if rule:
        assert fraction in flags[0]["message"]
        assert flags[0]["confirmed"] == (rule == "IN.invalid_cites")
    _, fonts = measure_labels(paper)
    assert len(fonts) == 1 and fonts[0]["minimum"] == 4
    assert fonts[0]["text"] == "Small text" and fonts[0]["zone"] == zone


def test_inner_panel_is_not_a_figure_boundary(tmp_path):
    source = tmp_path / "source.pdf"
    target = tmp_path / "panels.pdf"
    numbered_paper(source, "[1, 2, 3]", "[1, 2, 3]")
    with pm.open(source) as doc:
        page = doc.new_page()
        page.insert_text((55, 75), "B Results", fontname="hebo", fontsize=14)
        page.insert_text((75, 150), "Small panel title", fontsize=4)
        page.insert_text((75, 170), "See [41, 42, 43].", fontsize=10)
        page.draw_rect((75, 180, 225, 270))
        page.insert_text((82, 215), "City estimates", fontsize=9)
        page.insert_text((300, 215), "Region estimates", fontsize=9)
        page.insert_text(
            (55, 290),
            "Figure 1: Travel times for the two geographical units in our study.",
            fontsize=10,
        )
        doc.save(target)
    paper = parse_paper_pdf(target)
    assert not any("[41, 42, 43]" in p.text for p in spot_blocks(paper))
    _, fonts = measure_labels(paper)
    assert len(fonts) == 1 and fonts[0]["minimum"] == 4
    assert fonts[0]["text"] == "Small panel title"


@pytest.mark.parametrize("zone", ["main_core", "appendix"])
@pytest.mark.parametrize("label", ["Prior results.", "Prior results", "See [1, 2, 3]."])
@pytest.mark.parametrize("panels,outer", [(2, False), (3, False), (2, True)])
def test_stacked_panels_keep_labels_and_preceding_prose(tmp_path, zone, label, panels, outer):
    source = tmp_path / "source.pdf"
    target = tmp_path / "stacked.pdf"
    numbered_paper(source, "", "")
    prose = "We follow earlier studies [41, 42, 43]."
    with pm.open(source) as doc:
        page = doc.new_page(pno=1) if zone == "main_core" else doc.new_page()
        page.insert_text((55, 75), "2 Results" if zone == "main_core" else "B Results",
                         fontname="hebo", fontsize=14)
        page.insert_text((55, 100), prose, fontsize=10)
        for i in range(panels):
            y = 120 + i * 102
            corners = [(180, y), (410, y), (410, y + 85), (180, y + 85), (180, y)]
            for start, end in zip(corners, corners[1:]):
                page.draw_line(start, end, width=0.4)
            if i == 0:
                page.insert_text((195, y + 20), "Sample groups", fontsize=4)
            page.insert_text((195, y + 70), label if i < panels - 1 else "Survey data", fontsize=10)
        if outer:
            page.draw_rect((175, 115, 415, y + 90))
        page.insert_text(
            (55, y + 110),
            "Figure 1: Comparison of travel times for the study regions and survey groups.",
            fontsize=10,
        )
        doc.save(target)
    paper = parse_paper_pdf(target)
    _, fonts = measure_labels(paper)
    assert len(fonts) == 1 and fonts[0]["minimum"] == 4
    assert fonts[0]["text"] == "Sample groups" and fonts[0]["zone"] == zone
    text = " ".join(b.text for b in spot_blocks(paper) if b.zone == zone)
    context = " ".join(prepare(paper, supplement=True)[0])
    assert prose in text and prose in context
    assert label not in text
    # Only main figures are included as display evidence in the LLM context.
    assert (label in context) == (zone == "main_core")
    assert label not in context.split("PDF labels:")[0]
    flags = [f for f in extract_text_metrics(paper)["evidence"]["degenerate_prose_flags"]
             if f["rule"] in {"IN.invalid_cites", "C.out_of_range"}]
    assert len(flags) == 1 and flags[0]["rule"] == "IN.invalid_cites"
    assert flags[0]["confirmed"] and "3/3" in flags[0]["message"]
