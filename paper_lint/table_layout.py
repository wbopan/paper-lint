"""Per-table measurements from printed manuscript regions."""

import numpy as np
import pymupdf as pm

from .layout import first_mentions, spot_prose


def measure_tables(paper):
    tables = [t for t in paper.tables if t.zone in ("main_core", "appendix")]
    if not tables:
        return []
    mentions = {z: first_mentions(p for p in paper.paragraphs if p.zone == z and spot_prose(p))
                for z in ("main_core", "appendix")}
    rows = []
    with pm.open(paper.path) as doc:
        for t in tables:
            page = doc[t.page - 1]
            box = pm.Rect(t.bbox) & page.rect
            first, quote = mentions[t.zone].get(("table", t.caption_num), (None, ""))
            pix = page.get_pixmap(matrix=pm.Matrix(2, 2), clip=box, colorspace=pm.csGRAY)
            ink = np.frombuffer(pix.samples, dtype=np.uint8)
            row = dict(
                zone=t.zone, number=t.caption_num, page=t.page, first_page=first, quote=quote,
                offset=t.page - first if first else None, numbers=t.number_count,
                ink_pct=100 * float((ink < 185).mean()), columns="unknown",
            )
            if paper.text_frame:
                width, height = paper.text_frame
                ratio = box.width / width
                columns = "single" if ratio <= 0.55 else "full" if ratio > 0.60 else "uncertain"
                row.update(
                    height_pct=100 * box.height / height, area_pct=100 * box.get_area() / (width * height),
                    width_pct=100 * ratio, columns=columns if paper.is_two_col else "one-column page",
                )
            rows.append(row)
    return rows


def compare_tables(tables, reference, digest):
    """Leave the entire paper out, including its other tables."""
    from .diagnostics import distribution

    others = [t for key, rows in reference.items() if key != digest for t in rows]
    for row in tables:
        refs = {k: distribution(row[k], [t[k] for t in others if k in t])
                for k in ("height_pct", "area_pct", "ink_pct") if k in row}
        reasons = []
        if abs(row["offset"] or 0) >= 2:
            reasons.append("distant first mention")
        if "area_pct" in row:
            if row["height_pct"] > refs["height_pct"]["p95"] and row["area_pct"] > refs["area_pct"]["p95"]:
                reasons.append("large footprint")
            if row["ink_pct"] > refs["ink_pct"]["p95"] and row["area_pct"] > refs["area_pct"]["p75"]:
                reasons.append("dense over a large area")
        row.update(reference=refs, reasons=reasons)


def describe_table(t):
    def metric(k):
        return f"{t[k]:.1f}% (P{t['reference'][k]['percentile']:.1f})"

    first = (f"first p.{t['first_page']} (Δ{t['offset']:+d}) “{t['quote']}”"
             if t["first_page"] else "first mention not found")
    size = (f"{t['columns']} {t['width_pct']:.1f}% wide, height {metric('height_pct')}, area {metric('area_pct')}"
            if "area_pct" in t else "text frame unavailable")
    reason = " · " + ", ".join(t["reasons"]) if t["reasons"] else ""
    return ("Appendix · " if t.get("zone") == "appendix" else "") + (f"Table {t['number']} p.{t['page']} · {first} · {size}, ink {metric('ink_pct')}, "
            f"{t['numbers']} numbers{reason}")
