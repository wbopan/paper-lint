"""Measurements shared by corpus calibration and live PDF checks."""

import re
from collections import Counter
from itertools import groupby
from statistics import median

import numpy as np

TAIL = re.compile(
    r"(?:\([^()]+\)|\[[\d,; –-]+\]|(?:[A-Z][\w’-]+\s+)?(?:et al\.,?\s*)?(?:19|20)\d\d[a-z]?\))[.,;:]?$"
)


def prose_end_page(paper):
    """Keep the original prose span for metrics calibrated before float-only pages counted."""
    return getattr(paper, "main_prose_end_page", None) or paper.main_core_end_page


def tails(p):
    count = p.line_pages.count(p.page_end) if p.page_end > p.page_start else 0
    return bool(p.n_lines > 1 and TAIL.fullmatch(p.last_line_text.strip())), count


ZONES = {"main_core": "Main", "abstract": "Abstract", "post_conclusion": "Post-conclusion",
         "appendix": "Appendix"}


def _short(words, widths):
    if words in (1, 2):
        return True
    if words != 3 or len(widths) < 3:
        return False
    # Use nearby rendered lines, never the whole page or a nominal column.
    # A float may narrow just the final few lines.
    body = min(widths[-2], median(widths[-4:-1]))
    return 0 < widths[-1] < 0.30 * body


BIBLIOGRAPHY = re.compile(
    r"(?:Appendix\b[\s.:–-]*)?(?:(?:[A-Z]|\d+)(?:\.\d+)*[\s.:–-]+)?"
    r"(?:(?:Supplementary|Supplemental|Additional|Appendix)(?:\s+Materials?)?[\s.:–-]+)?"
    r"(?:References|Bibliography)[.:]?", re.I
)
CONTACT_END = re.compile(r"(?:https?://|www\.|[\w.+-]+@)\S*$", re.I)


def _prose(previous, tail):
    # Display fragments, table labels and bibliography continuations can
    # survive paragraph reconstruction. Look for connected prose locally.
    if not re.search(r"[A-Za-z]{2}", tail) or not re.search(r"""[.!?:]["'”’)]*$""", tail):
        return False
    if re.search(r"https?:|www\.|[/@_{}=<>∑∫≤≥≈∈∥|−;]|\w+\(|\w+\.\w{2,}\b|\s+[.:]$", tail, re.I):
        return False
    if re.search(r"(?:19|20)\d{2}[a-z]?\)+[.,;:]?$", tail):
        return False
    # A line break can leave just the final path component or TLD.
    if len(tail.split()) == 1 and CONTACT_END.search(previous.rstrip()):
        return False
    return bool(re.search(r"\b[A-Za-z]{2,}\s+[A-Za-z]{2,}\b", previous))


def _eligible(p):
    previous = p.line_texts[-2] if len(p.line_texts) >= 2 else p.text
    return (p.zone in ZONES and not p.non_prose_tail and not p.is_list_item
            and not BIBLIOGRAPHY.fullmatch(p.section.strip())
            and not re.match(r"^(?:[•●▪◦□☐✓✔]|\(?(?:\d{1,2}|[a-zA-Z]|[ivxIVX]+)\)\s|\[\d+\]\s)", p.text)
            and _prose(previous, p.last_line_text))


def short_tail(p):
    cite, continuation = tails(p)
    return (p.n_lines >= 3 and not cite and continuation != 1
            and _short(p.last_line_words, p.line_widths) and _eligible(p))


def _split(lines):
    if len(lines) < 2:
        return ""
    match = re.search(r"[A-Za-z]+[-\u00ad]$", lines[-2])
    if match and re.match("[a-z]", lines[-1]):
        return f"{match[0]} / {lines[-1]}"
    return ""


def tail_findings(paper):
    numbers = Counter()
    for p in paper.paragraphs:
        numbers[p.page_end, p.section] += 1
        split = _split(p.line_texts) if 1 <= p.last_line_words <= 2 else ""
        short = short_tail(p)
        if not (short or (split and p.n_lines >= 2 and _eligible(p))):
            continue
        zone = ZONES[p.zone]
        label = zone if zone == p.section else f"{zone} · {p.section}"
        loc = f"p.{p.page_end} ({label}) ¶{numbers[p.page_end, p.section]}"
        if short:
            yield "LA.1a", loc, p.last_line_text, p.text
        if split:
            yield "LA.1b", loc, split, p.text

    notes = [c.lines for c in paper.captions if c.lines and c.zone in ZONES]
    notes.extend(paper.footnotes)
    for note in notes:
        if note.zone not in ZONES or note.mono_tail or len(note.texts) < 3:
            continue
        last = note.texts[-1]
        text = " ".join(note.texts)
        if TAIL.fullmatch(last) or not _prose(note.texts[-2], last):
            continue
        words = len(last.split())
        loc = f"p.{note.page} ({note.label}) · {ZONES[note.zone]}"
        if _short(words, note.widths):
            yield "LA.1a", loc, last, text
        split = _split(note.texts)
        if split and words <= 2:
            yield "LA.1b", loc, split, text


def first_mentions(body):
    mentions = {}
    previous = None
    for p in body:
        chunks = [(p.page_start, p.text)]
        if p.line_texts and p.page_start != p.page_end:
            chunks = [
                (page, " ".join(t for _, t in lines))
                for page, lines in groupby(zip(p.line_pages, p.line_texts), key=lambda pair: pair[0])
            ]
        for page, raw in chunks:
            # PDF paragraph breaks can separate a table label from its number.
            if previous and previous[:2] == (page, p.section) and re.match(r"\s*\d+", raw):
                raw = previous[2] + " " + raw
            previous = (page, p.section, raw) if re.search(r"\bTab(?:les?|s?\.)\s*$", raw, re.I) else None
            collect_mentions(mentions, page, raw)
    return mentions


def float_rows(paper, body):
    if not paper.is_two_col:
        return []
    mentions = first_mentions(body)
    regions = {
        (k, r.caption_num, r.page): r.bbox
        for k, items in (("figure", paper.figure_regions), ("table", paper.tables))
        for r in items
    }
    rows = []
    for c in paper.captions:
        if c.zone != "main_core" or c.kind not in ("figure", "table"):
            continue
        b = regions.get((c.kind, c.num, c.page), c.bbox)
        first, _ = mentions.get((c.kind, c.num), (None, ""))
        rows.append(
            dict(
                id=f"{c.kind.title()} {c.num}",
                page=c.page,
                first=first,
                distance=abs(first - c.page) if first else None,
                full=max(b[2] - b[0], c.bbox[2] - c.bbox[0]) > 0.6 * paper.page_width,
                top=min(b[1], c.bbox[1]) < 0.22 * paper.page_height,
            )
        )
    return rows


def measure_layout(paper, words):
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    floats = float_rows(paper, body)
    values = {}
    if floats:
        for name in ("full", "top"):
            values[name] = sum(r[name] for r in floats) / len(floats)
    figures = [
        dict(words=f.n_words, numbers=f.n_numbers, dot_abbrevs=len(f.dot_abbrs))
        for f in paper.figure_regions
        if f.zone == "main_core" and f.n_words >= 5
    ]
    headings = []
    counts = Counter()
    for p in body:
        counts[p.section] += len(p.text.split())
    for h in paper.sections:
        m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", h["title"])
        if h["zone"] == "main_core" and m:
            headings.append(dict(h, number=m[1], words=counts[h["title"]]))
    leaves = [
        h
        for h in headings
        if h["words"] and not any(x["number"].startswith(h["number"] + ".") for x in headings)
    ]
    values["heading_density"] = 1000 * len(headings) / max(1, words)
    if leaves:
        values["leaf_median"] = median(h["words"] for h in leaves)
    values["dangling_cite"] = sum(tails(p)[0] for p in body)
    values["page_widow"] = sum(tails(p)[1] == 1 for p in body)
    values["two_lines"] = sum(tails(p)[1] == 2 for p in body)
    return values, figures, floats, sorted(leaves, key=lambda h: h["words"])


def layout_findings(paper, words, refs, active, project=None):
    from .diagnostics import distribution
    from .figure_lint.profile import profiles

    findings = []

    def emit(rule, tier, metrics, pool, scope, criterion, why, location, **extra):
        comparisons = {k: distribution(v, pool[k]) for k, v in metrics.items()}
        findings.append(
            dict(
                rule=rule,
                severity=tier,
                tier=tier,
                category="Layout" if rule.startswith("LY") else "Figures",
                value=metrics,
                reference=comparisons,
                percentile={k: r["percentile"] for k, r in comparisons.items()},
                slice=scope,
                criterion=criterion,
                why=why,
                localization=location,
                location=location,
                message=criterion,
                **extra,
            )
        )

    if "figure" in active:
        profiles(paper, refs, emit)
    if "zlab" not in active:
        return findings
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    values, _, floats, leaves = measure_layout(paper, words)
    targets = [p for p in paper.paragraphs if prose_ending(p)]
    values["dangling_cite"] = sum(tails(p)[0] for p in targets)
    values["page_widow"] = sum(tails(p)[1] == 1 for p in targets)
    for p in targets:
        cite, n = tails(p)
        keys = (["dangling_cite"] if cite else []) + (["page_widow"] if n == 1 else [])
        if not keys:
            continue
        sl = project.locate_quote(p.text[-80:])[0] if project else ""
        emit(
            "LY." + keys[0],
            "WARN",
            {k: values[k] for k in keys},
            refs,
            "all",
            " + ".join(
                "isolated citation or parenthesis"
                if k == "dangling_cite"
                else "one continuation line at page top"
                for k in keys
            ),
            "Readers must reconnect a detached ending to the claim on the previous line or page.",
            f"{prefix(p)}p.{p.page_end} {p.section} {sl or ''} “{p.last_line_text}”",
            rules=["LY." + k for k in keys],
            search=p.last_line_text,
            source_loc=sl,
        )
    for key, criterion in (("dangling_cite", "Isolated citation or parenthesis"),
                           ("page_widow", "One continuation line at page top")):
        if body and not values[key]:
            emit("LY." + key, "INFO", {key: 0}, refs, "all", criterion,
                 "Readers must reconnect a detached ending to the preceding claim.", "Main body")
    if values["two_lines"]:
        emit(
            "LY.page_widow",
            "INFO",
            dict(two_lines=values["two_lines"]),
            refs,
            "all",
            "Two continuation lines, count only",
            "Two lines often retain enough context for readers to resume the paragraph.",
            "Main body",
        )
    if floats:
        for f in floats:
            if f["distance"] is not None:
                f["reference"] = distribution(f["distance"], refs["distance"])
        # The per-table check owns distance for tables it could measure.
        measured = {f"Table {t.caption_num}" for t in paper.tables
                    if t.zone == "main_core" and "figure" in active}
        warning = any((f["distance"] or 0) >= 2 for f in floats if f["id"] not in measured) or (
            len(floats) >= 4 and values["full"] >= np.percentile(refs["full"], 95)
        )
        emit(
            "LY.float_rhythm",
            "WARN" if warning else "INFO",
            {k: values[k] for k in ("full", "top")},
            refs,
            "two-column",
            "Distance ≥2 pages" + (" (measured tables reported separately)" if measured else "")
            + " or full-width share ≥P95 with ≥4 floats",
            "Distant figures force page turns and frequent full-width figures interrupt both columns.",
            ", ".join(
                f"{f['id']} p.{f['page']} first {f['first'] or 'unknown'} gap {f['distance'] if f['distance'] is not None else 'unknown'}"
                for f in floats
            ),
            floats=floats,
        )
    leadins = [p for p in body if p.has_leadin_bold]
    densest = Counter(p.page_start for p in leadins).most_common(1)
    cluster = [p.leadin_text for p in leadins if p.page_start == densest[0][0]] if densest else []
    loc = (
        ", ".join(f"{h['title']} p.{h['page']} ({h['words']} words)" for h in leaves[:3])
        or "No numbered leaf with body text"
    )
    if cluster:
        loc += f"; most bold lead-ins on p.{densest[0][0]}: " + ", ".join(cluster)
    emit(
        "LY.heading_density",
        "INFO",
        {k: values[k] for k in ("heading_density", "leaf_median") if k in values},
        refs,
        "all",
        "Numbered headings per 1,000 words and median leaf length",
        "Short sections and repeated bold openings can make each paragraph feel like a restart.",
        loc,
        shortest=leaves[:3],
        leadins=cluster,
    )
    return findings


def collect_mentions(mentions, page, raw):
    text = re.sub(r"(?<=\w)-\s+(?=[a-zA-Z])", "", raw)
    for m in re.finditer(
        r"\b(Fig(?:ures?|s?\.)|Tab(?:les?|s?\.))\s*(\d+)[a-z]?\b"
        r"((?:\s*(?:,\s*(?:and\s+)?|and\s+|&\s*|[–-]\s*)\d+[a-z]?\b)*)", text, re.I
    ):
        kind = "figure" if m[1][0].lower() == "f" else "table"
        start, end = max(0, m.start() - 32), m.end() + 42
        if start:
            start = text.find(" ", start, m.start()) + 1 or start
        if end < len(text):
            end = max(m.end(), text.rfind(" ", m.end(), end))
        quote = text[start:end].strip()
        previous = int(m[2])
        mentions.setdefault((kind, m[2]), (page, quote))
        for part in re.finditer(r"([–-]?)\s*(\d+)", m[3]):
            last = int(part[2])
            if part[1] and 0 < last - previous < 12:
                for n in range(previous + 1, last):
                    mentions.setdefault((kind, str(n)), (page, quote))
            mentions.setdefault((kind, part[2]), (page, quote))
            previous = last


def spot_prose(p):
    return p.zone in ZONES and not BIBLIOGRAPHY.fullmatch(getattr(p, "section", "").strip())


def prose_ending(p):
    if not spot_prose(p) or getattr(p, "non_prose_tail", False):
        return False
    lines = getattr(p, "line_texts", [])
    previous = lines[-2] if len(lines) >= 2 else ""
    if CONTACT_END.search(previous.rstrip()) or CONTACT_END.search(p.last_line_text.rstrip()):
        return False
    # A display or proof fragment in a supplement often looks like a
    # continuation line. Check adjacent prose before counting a spill.
    return p.zone == "main_core" or tails(p)[0] or _prose(previous, p.last_line_text)


def spot_blocks(paper):
    """Page-addressable prose and captions for local checks only."""
    from types import SimpleNamespace
    yield from (p for p in paper.paragraphs if spot_prose(p))
    for c in getattr(paper, "captions", ()):
        if c.zone in ZONES and getattr(getattr(c, "lines", None), "zone", c.zone) in ZONES:
            yield SimpleNamespace(zone=c.zone, page_start=c.page, page_end=c.page,
                                  section=f"{c.kind.title()} {getattr(c, 'num', '')} caption",
                                  text=getattr(c, "semantic_text", "") or c.text, caption=True)


def prefix(obj):
    return "Appendix · " if obj.zone == "appendix" else ""
