"""Native PDF regression tests for local figure and table observations."""

import tempfile
from pathlib import Path

import pymupdf as pm

from paper_lint.craft import craft_checks
from paper_lint.pdf_parser import FigureRegion, TableItem, parse_paper_pdf


def _legend(page, names, colors, circle=None, y=100):
    for k, (name, color) in enumerate(zip(names, colors)):
        base = y + 14 * k
        if name == circle:
            page.draw_circle((60, base - 3), 3, fill=color, color=None)
        else:
            page.draw_rect((55, base - 6, 65, base), fill=color, color=None)
        page.insert_text((69, base), name, fontsize=10)


def _render(directory, swap=False, opaque=True, aside=False, shape_swap=False, shared=None):
    pdf = Path(directory) / "sample.pdf"
    red, blue = (1, 0, 0), (0, 0, 1)
    if shared is not None:
        red = blue = shared
    with pm.open() as doc:
        page = doc.new_page()
        page.draw_circle((113, 104), 2, color=None, fill=red)
        page.draw_circle((173, 115), 2, color=None, fill=red)
        page.draw_circle((173 if not aside else 180, 115), 4, color=None, fill=blue)
        page.insert_text((84, 123), "42.18", fontsize=8)
        page.draw_rect((50, 85, 130, 130), fill=(1, 1, 1), fill_opacity=1 if opaque else 0.5)
        _legend(page, ["Method Alpha", "Method Beta"], [red, blue], "Method Alpha")
        page.draw_rect((50, 150, 111 if not aside else 140, 180), color=blue, fill=(0.6, 0.9, 1), width=2)
        page.insert_text((72, 166), "Crossing", fontsize=11)
        # Bar strokes behind a translucent legend do not frame its title.
        page.draw_rect((170, 150, 184, 180), color=blue, fill=red, width=2)
        page.draw_rect((150, 145, 220, 185), color=None, fill=(1, 1, 1), fill_opacity=0.8)
        page.insert_text((161, 166), "Legend", fontsize=10)
        page = doc.new_page()
        _legend(
            page, ["Beta", "Alpha"], [red, blue] if swap else [blue, red], "Beta" if shape_swap else "Alpha"
        )
        page.insert_text((40, 240), "First", fontsize=10)
        page.insert_text((100, 240), "An example of data in the", fontsize=10)
        page.insert_text((100, 252), "table." if not aside else "second row.", fontsize=10)
        doc.save(pdf)
    paper = parse_paper_pdf(pdf)
    paper.figure_regions = [
        FigureRegion(i, "main_core", str(i), 2, 0, [], (20, 70, 300, 200)) for i in (1, 2)
    ]
    paper.tables = [
        TableItem(
            2, "main_core", 2, 2, 4, 0, (30, 220, 300, 265), "1", row_labels=["Method Alpha", "Method Beta"]
        )
    ]
    return paper


def test_craft():
    with tempfile.TemporaryDirectory() as directory:
        paper = _render(directory, swap=True)
        rows = {r["id"]: r for r in craft_checks(paper)}
        assert all(r["priority"] == "Mid" and not r["blocks_gate"] for r in rows.values())
        assert "Alpha" in rows["FG.legend_swap"]["where"]
        assert "42.18" in rows["FG.covered"]["where"]
        assert "later markers" in rows["FG.covered"]["where"]
        assert "legend" in rows["FG.covered"]["where"]
        assert "Crossing" in rows["FG.border"]["where"]
        assert "Legend" not in rows["FG.border"]["where"]
        assert " / " in rows["TB.reflow"]["where"]
        paper.tables[0].row_labels.append("Other Alpha")
        assert not any(r["id"] == "FG.legend_swap" for r in craft_checks(paper))
    with tempfile.TemporaryDirectory() as directory:
        rows = craft_checks(_render(directory, opaque=False, aside=True, shape_swap=True))
        assert len(rows) == 1 and "marker shapes exchanged" in rows[0]["where"]
    with tempfile.TemporaryDirectory() as directory:
        # Reordering keys, a translucent legend, a label clear of its frame,
        # a displaced marker and a two-word continuation need no intervention.
        assert not craft_checks(_render(directory, opaque=False, aside=True))


def test_shared_color_shapes():
    for color in [(0, 0, 0), (0.5, 0.5, 0.5), (0, 0, 1)]:
        for swap in (True, False):
            with tempfile.TemporaryDirectory() as directory:
                paper = _render(directory, shape_swap=swap, shared=color)
                swaps = [r for r in craft_checks(paper) if r["id"] == "FG.legend_swap"]
                assert len(swaps) == int(swap)
                if swap:
                    assert "marker shapes exchanged" in swaps[0]["where"]


if __name__ == "__main__":
    test_craft()
