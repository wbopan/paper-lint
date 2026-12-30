"""Prepare editorial context. Keep display evidence and named sections atomic."""
from collections import defaultdict
from dataclasses import dataclass
import re

import pymupdf

from ..layout import collect_mentions, spot_prose
from ..sections import role


@dataclass
class Display:
    label: str
    content: str
    prose: list[str]

    def render(self):
        # Retrieval is a reading aid only. The model also sees the complete paragraphs.
        terms = set(re.findall(r"[a-z]{4,}", self.content.lower()))
        sentences = [s for p in self.prose for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p)]
        closest = sorted(dict.fromkeys(sentences), key=lambda s:
                         -len(terms.intersection(re.findall(r"[a-z]{4,}", s.lower()))) /
                         max(1, len(s.split())) ** 0.5)[:3]
        return "\n\n".join([self.label, self.content, "Closest sentences:", *closest,
                            "Full referring paragraphs:", *self.prose])


def _figure_labels(page, region, exclusions):
    """Select painted text wholly inside the panel, outside tables and captions."""
    # Text traces expose rendering mode but can concatenate separate columns.
    # Keep the PDF text layout engine's span boundaries for the label itself.
    hidden = [pymupdf.Rect(t["bbox"]) for t in page.get_texttrace()
              if t["type"] == 3 or t.get("opacity", 1) <= 0.05]
    masks = [*exclusions, *hidden]
    labels = []
    for block in page.get_text("dict", clip=region, flags=0)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                box = pymupdf.Rect(span["bbox"])
                if span.get("alpha", 255) <= 12 or any(box.intersects(r) for r in masks):
                    continue
                if span["text"].strip():
                    labels.append(span["text"].strip())
    return "\n".join(labels)


def displays(paper, body):
    refs = defaultdict(list)
    previous = None
    for p in body:
        text = p.text
        if (previous and previous.section == p.section and re.match(r"\s*\d", text)
                and re.search(r"\b(?:Fig(?:ures?|s?\.)|Tab(?:les?|s?\.))\s*$", previous.text, re.I)):
            text = previous.text + " " + text
        found = {}
        collect_mentions(found, p.page_start, text)
        for key in found:
            refs[key].append(text)
        previous = p

    contents = defaultdict(list)
    for t in paper.tables:
        if t.zone == "main_core":
            rows = "\n".join(" | ".join(row) for row in t.cell_rows)
            contents["table", t.caption_num, t.page].append(rows or t.cell_text)
    regions = [f for f in paper.figure_regions if f.zone == "main_core"]
    if regions:
        with pymupdf.open(paper.path) as doc:
            for f in regions:
                exclusions = [pymupdf.Rect(x.bbox) for x in [*paper.tables, *paper.captions]
                              if x.page == f.page]
                text = _figure_labels(doc[f.page - 1], pymupdf.Rect(f.bbox), exclusions)
                if text.strip():
                    contents["figure", f.caption_num, f.page].append("PDF labels: " + text.strip())

    result = []
    for c in paper.captions:
        if c.zone != "main_core":
            continue
        content = contents.pop((c.kind, c.num, c.page), [])
        result.append(Display(f"[{c.kind.title()} {c.num}, p.{c.page}]",
                              "\n".join([c.text, *content]), refs[c.kind, c.num]))
    for (kind, num, page), rows in contents.items():
        result.append(Display(f"[{kind.title()} {num}, p.{page}]", "\n".join(rows), refs[kind, num]))
    return result


def pack(blocks, budget, *, atomic=False):
    """Split prose at paragraph boundaries. A large display stays with all its evidence."""
    current = ""
    for block in blocks:
        size = max(len(block), 1) if atomic else budget
        for start in range(0, len(block), size):
            part = block[start:start + size]
            if current and len(current) + 2 + len(part) > budget:
                yield current
                current = ""
            current = current + "\n\n" + part if current else part
    if current:
        yield current


def prepare(paper, budget=48000, *, supplement=False):
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    blocks = ["## Abstract\n" + paper.abstract_text] if paper.abstract_text else []
    story = blocks.copy()
    scopes = {"S.4": [], "S.10": []}
    sections = set()
    parents = {}
    for p in body:
        title = p.section or ""
        block = f"## {title} (p.{p.page_start})\n{p.text}"
        sections.add(title)
        blocks.append(block)
        number = re.match(r"^(\d+)(\.\d+)*\.?\s+", title)
        section = role(title)
        if number:
            if number[2]:
                section = parents.get(number[1]) or section
            else:
                parents[number[1]] = section
        if section in ("Introduction", "Conclusion"):
            story.append(block)
            scopes["S.4" if section == "Introduction" else "S.10"].append(p.text)

    items = displays(paper, body)
    # General checks retain display content to compare claims with reported values.
    blocks.extend(d.label + "\n" + d.content for d in items)
    # Keep complete passages. Reserve separate space for tables so a long
    # appendix cannot consume the entire supplemental budget with prose.
    included = omitted = 0
    if supplement:
        prose = [f"## {p.zone} · {p.section} (p.{p.page_start})\n{p.text}" for p in paper.paragraphs
                 if p.zone in ("post_conclusion", "appendix") and spot_prose(p)]
        tables = [f"## Appendix Table {t.caption_num} (p.{t.page})\n{t.cell_text}"
                  for t in paper.tables if t.zone == "appendix" and t.cell_text]
        for group in (tables, prose):
            left = budget // 2
            for block in group:
                if len(block)+2 > left:
                    omitted += 1
                    continue
                blocks.append(block)
                included += 1
                left -= len(block)+2
    chunks = list(pack(blocks, budget)) or [""]
    paired = list(pack((d.render() for d in items), budget, atomic=True))
    coverage = dict(
        supplementary_blocks=included, supplementary_omitted=omitted,
        chunks=len(chunks), max_chunk_chars=max(map(len, chunks)),
        chars_total=sum(map(len, blocks)), chars_covered=sum(map(len, blocks)),
        prepared_coverage_pct=100.0 if blocks else 0.0, coverage_pct=100.0 if blocks else 0.0,
        sections_included=len(sections) + int(bool(paper.abstract_text)),
        captions_included=sum(c.zone == "main_core" for c in paper.captions),
        tables_included=sum(t.zone == "main_core" and bool(t.cell_text) for t in paper.tables),
        tables_truncated=0, images_visual_audited=False,
        display_chunks=len(paired), displays_with_prose=sum(bool(d.prose) for d in items),
        referring_paragraphs=sum(len(d.prose) for d in items),
        scoped_paragraphs={k: len(v) for k, v in scopes.items()},
    )
    return chunks, coverage, "\n\n".join(story), scopes, paired, items
