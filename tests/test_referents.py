"""Regression cases for paired reading pointers."""

from types import SimpleNamespace

from paper_lint.pdf_parser import TableItem
from paper_lint.referents import referent_checks


def _checks(main, appendix="", tables=()):
    paper = SimpleNamespace(
        paragraphs=[
            SimpleNamespace(text=main, zone="main_core", section="2 Results", page_start=3, page_end=3),
            SimpleNamespace(text=appendix, zone="appendix", section="B Details", page_start=10, page_end=10),
        ],
        tables=tables,
    )
    checks = referent_checks(paper)
    assert all(c["priority"] == "Mid" and not c["blocks_gate"] for c in checks)
    return {c["id"]: c["where"] for c in checks}


def _table(page, rows):
    return TableItem(page, "appendix" if page > 8 else "main_core", len(rows), len(rows[0]),
                     sum(map(len, rows)), 0, (0, 0, 100, 100), caption_num=str(page), cell_rows=rows)


def test_parallel_names_and_counterexamples():
    main = "We compare Atlas and River. River needs fewer rounds on the small benchmark."
    app = "We compare Atlas and East-Hub. East-Hub needs fewer rounds on the small benchmark."
    m = _checks(main, app)["TERM.variant_drift"]
    assert "River / East-Hub" in m and "p.3 2 Results" in m and "p.10 B Details" in m
    assert not _checks(main, app.replace("Atlas and East-Hub", "East-Hub and Atlas"))
    assert not _checks(main, app.replace("Atlas", "Oak"))
    assert not _checks(main, app + " We also tested River.")
    assert not _checks(main, app + " We compare Atlas and West-Hub. West-Hub needs fewer rounds on the small benchmark.")
    assert not _checks(main + " This follows A et al. (2021) (River).",
                       app + " This follows East-Hub (B et al., 2020).")


def test_shared_table_head_requires_unique_modifiers():
    a = _table(2, [["Method"], ["Parallel Fan-out (N=4)"]])
    b = _table(9, [["Three-Wave Fan-out", "Ablation"]])
    where = _checks("", tables=[a, b])["TERM.variant_drift"]
    assert "Parallel Fan-out / Three-Wave Fan-out" in where and "Table 9 p.9" in where
    assert not _checks("", tables=[a, b, _table(10, [["Other Fan-out"]])])
    assert not _checks("", tables=[a, _table(10, [["Parallel Fan-out"]])])


def test_ordinary_labels_need_two_independent_contexts():
    main = "We observe the same validity ranking. The validity ranking of all three methods is unchanged."
    app = "They observe the same accuracy order. The accuracy order of all three methods is stable."
    assert "validity ranking / accuracy order" in _checks(main, app)["TERM.variant_drift"]
    assert not _checks(main, app.replace("all three methods", "independent systems"))
    assert not _checks(main, app.split(".")[0])


def test_relative_attachment_requires_competing_subjects():
    text = "We report a gated score alongside the overall score, which is zero after an error."
    where = _checks(text)["REF.relative"]
    assert "gated score or overall score" in where and text in where
    alt = "A worker is an agent responsible for one assigned task that posts its result to the channel."
    assert "agent or assigned task" in _checks(alt)["REF.relative"]
    assert not _checks(alt.replace("one assigned task", "assigned tasks"))
    assert not _checks("The improvement over naive composition, which instead grows linearly, is clear.")
    assert not _checks("We define a valid path as a path that traverses all squares.")


def test_implicit_denominator_needs_other_population_and_context():
    main = "Only 15% of all jobs finished, and 25% continued later."
    app = "About 25% of active workers resumed work on a later day."
    where = _checks(main, app)["REF.denominator"]
    assert main in where and app in where and "all jobs or active workers" in where
    assert not _checks(main, app.replace("workers", "jobs"))
    assert not _checks(main, app.replace("25%", "15%"))
    assert not _checks(main, app.replace("later", "different"))
    assert not _checks(main.replace("25%", "25% of workers"), app)


def test_shifted_demonstrative_uses_another_table_row():
    text = "We tested 69 shared tasks with Alpha and Beta. Delta passed 65% of these tasks."
    counts = _table(11, [["Model", "Valid builds"], ["Alpha", "80"], ["Beta", "71"], ["Delta", "48"]])
    where = _checks(text, tables=[counts])["REF.denominator"]
    assert "Delta" in where and "48" in where and "69 shared tasks" in where and "Table 11" in where
    assert not _checks(text.replace("Delta", "Beta"), tables=[counts])
    assert not _checks(text.replace("69 ", ""), tables=[counts])
    assert not _checks(text)
