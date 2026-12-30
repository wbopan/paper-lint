"""Main-text pattern measurements. Omit undefined ratios, retain observed zeros."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import pstdev

import numpy as np
import pymupdf as pm

from .discourse import ARC, Syntax, body, profile
from .evidence import frequencies, section
from .framing import normalize
from .layout import prose_end_page, prefix

DATA = Path(__file__).parent / "data"
EXPR = json.loads((DATA / "expressions.json").read_text())
CUES, EXPLICIT, INLINE = [
    {name: re.compile(rx, re.I) for name, rx in EXPR[group].items()}
    for group in ("reader", "explicit", "inline")
]
URL = re.compile(EXPR["url"])
EN = re.compile(EXPR["english"], re.I | re.ASCII)

# General vocabulary from the 181 forms present in >=40/56 early (2020-21)
# papers. No technical nouns or words from the six framing families.
COMMON = frozenset("""
a achieve across additional after all also an analysis and another any appendix approach are as
at based be been best better between both but by can case compare compared consider contrast
could define defined details different directly do does due each even example figure find first
focus following for form from further general given goal has have here high how however i if
important in including information instead into is it its large make many may more most much
multiple new no not note number obtain of on one only or order other our over particular
possible previous problem process propose proposed provide recent same second section see set
setting several show shown shows similar since single size small so some standard still such
table terms than that the their them then there these they this three through thus time to two
under us use used using we well when where which while will with without work works would
""".split())


def missing(words, width=1850):
    """Expected missing word count over all contiguous windows, in linear time."""
    if len(words) < width:
        return None
    last = dict.fromkeys(sorted(COMMON), -1)
    gaps = Counter()
    for i, word in enumerate(words):
        if word in last:
            gaps[word] += max(0, i - last[word] - width)
            last[word] = i
    for word, pos in last.items():
        gaps[word] += max(0, len(words) - pos - width)
    absent = [w for w, i in last.items() if i < 0]
    return (sum(gaps.values()) / (len(words) - width + 1),
            f"Mean missing out of {len(last)} per {width} words. Absent throughout: "
            + (", ".join(absent[:12]) or "none"))


def usable(token):
    return EN.fullmatch(token) and (len(token) > 1 or token.lower() in ("a", "i"))


def breakdown(groups, high):
    parts = []
    for name, (hits, total, page) in groups.items():
        if total:
            parts.append((hits / total, f"{name} p.{page} {hits}/{total}"))
    return ", ".join(s for _, s in sorted(parts, reverse=high)[:3])


def page_span(paragraph):
    start, end = paragraph.page_start, paragraph.page_end
    return f"p.{start}" if start == end else f"pp.{start}–{end}"


def so_location(paragraph, before):
    """Find the printed 'so' even when the preceding comma ends a page."""
    span = page_span(paragraph)
    if paragraph.page_start == paragraph.page_end:
        return span
    if not paragraph.line_pages or len(paragraph.line_pages) != len(paragraph.line_texts):
        return span
    lines = [normalize(line).lower() for line in paragraph.line_texts]
    text = " ".join(lines)
    prefix = " ".join(before[-2:])
    matches = list(re.finditer(r"(?<!\S)" + re.escape(prefix) + r",\s+so\b", text))
    if len(matches) != 1:
        return span
    offset = matches[0].end() - 2
    for page, line in zip(paragraph.line_pages, lines):
        if offset < len(line):
            return f"p.{page}"
        offset -= len(line) + 1
    return span


class Prose:
    """Collect subject heads during the existing spaCy pass."""

    def __init__(self, paras, paper=None):
        self.cues = Counter()
        self.n = self.guided = 0
        self.pairs = Counter()
        self.subjects = {}
        self.examples = {}
        self.forms = Counter()
        self.words = []
        self.grid = set()
        self.so = []
        self.sentences = 0
        source = [p for p in paper.paragraphs if p.zone == "main_core"] if paper else None
        self.syntax = Syntax(source)
        for i, (heading, page, sentences, _) in enumerate(paras):
            for sentence in sentences:
                clean = URL.sub(" ", normalize(sentence)).lower()
                self.words.extend(EN.findall(clean))
                self.sentences += 1
                match = re.search(r",\s+so\b", clean)
                if match:
                    before = clean[:match.start()].split()
                    after = clean[match.end():].split()
                    excerpt = (" ".join(before[-5:]) + ", so " + " ".join(after[:5])).strip()
                    location = so_location(source[i], before) if source is not None else f"p.{page}"
                    self.so.append(f"{location} “{excerpt}”")
                counts = self.examples.setdefault(section(heading, top=True), [0, 0, page])
                for family in (EXPLICIT, INLINE):
                    for rx in family.values():
                        hits = rx.findall(clean)
                        self.forms.update(hits)
                        counts[0] += len(hits) if family is EXPLICIT else 0
                        counts[1] += len(hits)

    def observe(self, row, doc):
        clean = URL.sub(" ", normalize(row["s"])).lower()
        hits = [k for k, rx in CUES.items() if rx.search(clean)]
        self.cues.update(hits)
        self.guided += bool(hits)
        self.n += 1
        self.grid.update(re.findall(r"\b(?:that|which) (?:is|are|we)\b", clean))
        counts = self.subjects.setdefault(section(row["sec"], top=True), [0, 0, row["p"]])
        self.syntax.observe(row, doc, usable, clean)
        prior, trials = counts[:2]
        for token in doc:
            head = token.head
            if (token.dep_ == "nsubj" and token.i < head.i and head.pos_ in {"AUX", "VERB"}
                    and usable(head.text) and usable(token.text)):
                counts[1] += 1
                if head.pos_ == "VERB" and token.pos_ == "NOUN":
                    counts[0] += 1
                    self.pairs[f"{token.lower_} → {head.lower_}"] += 1

        self.syntax.cadence(row, counts[1] > trials and counts[1]-trials == counts[0]-prior)

    def extended(self, paper):
        return self.results() | body(paper, self.syntax), profile(self.syntax.arcs)

    def results(self):
        out = {}
        if self.n:
            counts = ", ".join(f"{name} {self.cues[name]}" for name in CUES)
            out["reader_cue_sent_pct"] = (100 * self.guided / self.n,
                                          f"{self.guided}/{self.n} sentences · {counts}")
            out["clause_openers"] = (len(self.grid), "Observed of that/which × is/are/we: "
                                     + (", ".join(sorted(self.grid)) or "none"))
        for key, groups, high in [("spacy_noun_subject_verb_pct", self.subjects, True),
                                  ("explicit_example_share", self.examples, False)]:
            n = sum(x[1] for x in groups.values())
            if n:
                hits = sum(x[0] for x in groups.values())
                detail = (f"{hits}/{n} pairs" if high else f"{hits} explicit + {n-hits} inline")
                out[key] = ((100 if high else 1) * hits / n,
                            f"{detail} · {breakdown(groups, high)} · "
                            + (frequencies(self.pairs if high else self.forms) or "none"))
        key = "spacy_noun_subject_verb_pct"
        if key in out:
            value, detail = out[key]
            out[key] = value, detail + " · " + self.syntax.description()
        gap = missing(self.words)
        if gap:
            out["common_word_gap"] = gap
        if self.sentences:
            out["comma_so_pct"] = (100 * len(self.so) / self.sentences,
                                   " · ".join(self.so) or "No comma + so")
        return out


def structure(paper):
    out = {}
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    long = [p for p in body if len(p.text.split()) >= 60 and p.total_chars]
    if long:
        peak = max(long, key=lambda p: p.italic_chars / p.total_chars)
        out["type.italic_peak60"] = (peak.italic_chars / peak.total_chars,
                                    f"{len(long)} long paragraphs, peak paragraph {page_span(peak)}")
    if body:
        first = section(body[0].section, top=True)
        intro = " ".join(normalize(p.text) for p in body if section(p.section, top=True) == first)
        match = re.search(r"\bcontributions?\b[^:]{0,80}:\s*\(1\)\s*we\b", intro, re.I)
        if match:
            items = re.findall(r"\(([234])\)\s*(\w+)", intro[match.end():].lower())
            match = items[:3] == [("2", "we"), ("3", "we")]
        out["formula.all3"] = (int(bool(match)), first + (" · (1) we … (2) we … (3) we" if match else " · No matching list"))
    caps = [c for c in paper.captions if c.zone == "main_core" and c.kind in {"figure", "table"}]
    words = re.findall(r"[a-z]+(?:['’-][a-z]+)*|\d+(?:[.,]\d+)*%?",
                       " ".join(normalize(c.text).lower() for c in caps))
    if words:
        forms = set("we our ours ourselves us they their theirs them themselves it its itself this these those "
                    "such here above below there corresponding former latter".split())
        counts = Counter(w for w in words if w in forms)
        out["capvoice.both_reference_rate"] = (100 * sum(counts.values()) / len(words),
                                          f"{sum(counts.values())}/{len(words)} extracted caption tokens · "
                                          f"{len(caps)} detected caption blocks · "
                                          + (frequencies(counts) or "none"))
    pages = [c.page for c in caps if c.kind == "figure"]
    if len(pages) >= 2 and prose_end_page(paper):
        out["rh.spread_fig"] = (pstdev(pages) / prose_end_page(paper),
                                "Figure pages " + ", ".join(map(str, pages)))
    return out


def panels(page, rect, body_size):
    """Use visible whitespace to separate the running title from a page-one plot."""
    labels = {}
    blocks = page.get_text("dict", clip=rect, flags=pm.TEXTFLAGS_DICT & ~pm.TEXT_PRESERVE_IMAGES)
    for block in blocks["blocks"]:
        for line in block.get("lines", []):
            text = normalize("".join(s["text"] for s in line["spans"]))
            m = re.match(r"^(?:\(([a-z])\)|\[([a-z])\])\s*(.*)", text, re.I)
            if m and re.search("[a-zA-Z]{2}", m[3]):
                y = (line["bbox"][1] + line["bbox"][3]) / 2
                labels.setdefault((m[1] or m[2]).lower(), (y, text[:60]))
    if not {"a", "b"} <= labels.keys():
        return []
    y = labels["a"][0]
    top = rect.y0
    if rect.width and rect.height:
        pix = page.get_pixmap(clip=rect, colorspace=pm.csGRAY)
        rows = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        ink = np.where((rows < 200).any(axis=1))[0] + pix.y
        if len(ink):
            top = max(top, ink[0])
        # Only split off title material at a full-width gap above the first label.
        for u, v in zip(ink, ink[1:]):
            if page.number == 0 and v <= y and v - u > body_size:
                top = v
    if y >= top + .2 * (rect.y1 - top):
        return []
    titles = []
    for letter in "abcdefghijklmnopqrstuvwxyz":
        if letter not in labels:
            break
        titles.append(labels[letter][1])
    return titles


def short_versions(labels):
    variants = defaultdict(set)
    for name in labels:
        match = re.fullmatch(r"(?:([a-zA-Z]{3,})-(\d+\.\d+)|(\d+\.\d+)-([a-zA-Z]{3,}))", name)
        if match:
            variants[match[1] or match[4]].add(match[2] or match[3])
    return [f"{base} ({', '.join(sorted(nums))})" for base, nums in sorted(variants.items())
            if base in labels and len(nums) > 1]


def overlap(links, floats, size):
    """Require a normal fragment of the same citation on both sides of a float."""
    for target, entries in links.items():
        small = [(p, b) for p, b, _ in entries if b.height <= 2.4 * size and b.width > 3]
        for p, box, dest in entries:
            if box.height <= 2.4 * size or box.width <= 2 * size:
                continue
            if not any(q == p - 1 for q, _ in small):
                continue
            if not any(q == p and b.y0 >= box.y1 - 1 for q, b in small):
                continue
            for label, rect in floats.get(p, []):
                if rect.get_area():
                    share = (box & rect).get_area() / rect.get_area()
                    if share >= .5:
                        yield f"{label} · {share:.1%} of box → {target}" + (f" p.{dest}" if dest else "")


NUMBER = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)%?"
PACKED = re.compile(rf"{NUMBER}/{NUMBER}\({NUMBER}(?:/{NUMBER})?\)")
VALUE = re.compile(rf"({NUMBER})(?:±{NUMBER}|/{NUMBER}|\([\d./]+\)|[*†‡])*")


def numeric_table(rows):
    """Require two varying numeric columns in rows with the same cell count."""
    cols = defaultdict(set)
    packed = []
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            value = "".join(normalize(text).split())
            if PACKED.fullmatch(value):
                packed.append(f"row {i+1} “{text}”")
            match = VALUE.fullmatch(value)
            if match:
                cols[len(row), j].add(match[1])
    groups = Counter(width for (width, _), values in cols.items() if len(values) >= 2)
    return packed, any(n >= 2 for n in groups.values())


def points(items, empty):
    return len(items), " · ".join(items) or empty


def visuals(paper):
    out = {}
    caps = {(c.kind, c.page, c.num): c for c in paper.captions if c.zone == "main_core"}
    floats = defaultdict(list)
    links = defaultdict(list)
    headed, versions, packed, marked, eligible = [], [], [], [], []
    tables = [t for t in paper.tables if t.zone in ("main_core", "appendix")]
    figs = [f for f in paper.figure_regions if f.zone in ("main_core", "appendix")]
    readable = False
    with pm.open(paper.path) as doc:
        for i in range(len(doc)):
            page = doc[i]
            annotations = page.get_links()
            for link in annotations:
                target = link.get("nameddest") or ""
                if target.lower().startswith("cite."):
                    links[target].append((i+1, link["from"], (link.get("page") or 0)+1 if "page" in link else 0))
            if i == 0:
                if paper.is_two_col and paper.abstract_text:
                    heads = [w for w in page.get_text("words") if w[4].lower() == "abstract"]
                    if len(heads) == 1:
                        above = [f"{kind.title()} {num} p.1" for (kind, p, num), c in caps.items()
                                 if kind in {"figure", "table"} and p == 1 and c.bbox[3] < heads[0][1]]
                        out["p1.above_abs"] = points(above, "No caption above Abstract")
        for f in figs:
            label = prefix(f) + f"Figure {f.caption_num} p.{f.page}"
            rect = pm.Rect(f.bbox)
            floats[f.page].append((label, rect))
            page = doc[f.page-1]
            # Single-column captions can be narrower than the plot above them.
            if not paper.is_two_col and paper.text_frame:
                margin = max(0, (page.rect.width - paper.text_frame[0]) / 2)
                rect = pm.Rect(min(rect.x0, margin), rect.y0,
                               max(rect.x1, page.rect.width - margin), rect.y1)
            labels = {normalize(s) for s in page.get_text(clip=rect).splitlines()}
            if any(re.search("[a-zA-Z]{2}", s) for s in labels):
                readable = True
                titles = panels(page, rect, paper.body_size)
                if titles:
                    headed.append(label + " “" + " / ".join(titles) + "”")
                versions.extend(f"{label} “{name}”" for name in short_versions(labels))
        if readable:
            out["panel.native_headed_count"] = points(headed, "No matching native panel titles")
            out["version.native_local_short_decimal"] = points(versions, "No shared short label in native text")
    for table in tables:
        label = prefix(table) + f"Table {table.caption_num} p.{table.page}"
        floats[table.page].append((label, pm.Rect(table.bbox)))
        cells, multiple = numeric_table(table.cell_rows)
        packed.extend(f"{label} {cell}" for cell in cells)
        cap = caps.get(("table", table.page, table.caption_num))
        if multiple and cap:
            eligible.append(label)
            if re.search(r"\b(?:bold|bolded|boldface|bf|highlighted|highlight)\b", cap.text, re.I):
                marked.append(label)
    if tables:
        out["tbl.all_slash_group_any"] = (int(bool(packed)), points(packed, "No matching cells")[1])
    if eligible:
        out["tbl.multiple_markbold"] = (len(marked)/len(eligible),
                                        f"{len(marked)}/{len(eligible)} captions · " + ", ".join(marked or eligible))
    if links:
        out["click.main_leak"] = points(list(overlap(links, floats, paper.body_size)), "No matching overlap")
    return out


# One measured tail per editing decision. Local geometry events remain
# reviewable even in small venue slices with a nonzero P90.
LOW = {"port.cli_syn_hv", "compare.recovered_notheory_any", "choice.Body.literal.mw", "mark.body_possible",
       "reader_cue_sent_pct", "explicit_example_share", "clause_openers",
       "type.italic_peak60", "capvoice.both_reference_rate"}
EVENTS = {"call.double", "bsig.dup_arxiv", "tvec.both_same_rounded_any", "eqfull.nocall_multi",
          "cover.eval_absent", "click.main_leak", "panel.native_headed_count", "tbl.all_slash_group_any",
          "p1.above_abs", "version.native_local_short_decimal", "formula.all3"}
NEW = {
    "port.cli_syn_hv": (
        "Lexical have or has with a right object per 1,000 words",
        "The parser estimates possession or properties in eligible body sentences, excluding likely perfect forms.",
        "Check whether properties and their owners are explicit."),
    ARC: (
        "Missing dependency types in 1,000-arc windows (%)",
        "A narrow range of grammatical relations can reflect repeated sentence structures.",
        "Read consecutive sentences for repeated structures. The listed types are descriptive."),
    "compare.recovered_notheory_any": (
        "Comparison or continuity cues per 100 non-theory sentences",
        "These phrases can connect a method or result to earlier work.",
        "Check whether the relationship is clear in the extracted middle sections."),
    "capref.figure_all_initial": (
        "Share of figure mentions at sentence start",
        "Repeated figure-led openings can help readers scan the paper.",
        "Keep them where they help navigation."),
    "chapter1.name_para_k": (
        "Longest shared opening in abstract and introduction (words)",
        "An introduction paragraph may repeat an abstract sentence after lead-ins and names are removed.",
        "Check whether the introduction adds detail."),
    "call.double": (
        "Repeated author before an author-year citation",
        "A narrative author name may duplicate a parenthetical citation.",
        "Check the printed citation and the choice of citation command."),
    "eqfull.nocall_multi": (
        "Numbered displays without any supported call",
        "With at least two main display labels, the scan checks extracted text and links across the PDF.",
        "Verify the labels and references before removing unused numbers."),
    "cover.eval_absent": (
        "No citation detected in evaluation prose",
        "Citations to data or baselines may be outside the extracted evaluation blocks.",
        "Check whether the experimental setup gives readers the sources they need."),
    "tvec.both_same_rounded_any": (
        "Repeated nonconstant numeric rows",
        "Extracted PDF rows can be split or truncated. Shared baselines can legitimately recur.",
        "Compare the printed values and units under both labels."),
    "bsig.dup_arxiv": (
        "Repeated arXiv ID across bibliography entries",
        "Separate extracted entries may point to the same preprint. PDF entry boundaries are estimates.",
        "Verify the identifiers against the printed references."),
    "joint.sub_subject_every": (
        "Every modifying a subject per 1,000 words",
        "The parser estimates universal claims with every in body prose.",
        "Verify that each claim holds for the whole stated group."),
    "choice.Body.literal.mw": (
        "Share of may and would among surface modals",
        "The count includes cannot with can and does not infer the sense of a modal.",
        "Check how conditional claims are distinguished from observations."),
    "label.app_local": (
        "Reporting phrases around numbered appendix mentions",
        "Repeated reporting phrases can interrupt the main argument.",
        "Keep pointers that help readers find the relevant detail."),
    "mark.body_possible": (
        "Possibility cues per 100 body sentences",
        "Words such as possible and likely can distinguish interpretations from observations.",
        "Qualify interpretations where the evidence warrants it."),
}
DESCRIPTIONS = {
    **NEW,
    "reader_cue_sent_pct": (
        "Reader cues per 100 sentences",
        "Direct cues can connect a claim to its supporting material.",
        "Check where a reader might need a pointer to a figure, proof or example."),
    "spacy_noun_subject_verb_pct": (
        "Common nouns with lexical verbs (%)",
        "Repeated noun-led statements can obscure who made a decision.",
        "Review the frequent subject and verb pairs in the sections with the highest shares."),
    "explicit_example_share": (
        "Explicit examples and reformulations as a share of all example cues",
        "Inline lists sometimes leave the link to the general claim implicit.",
        "Check whether one example needs its own explanation."),
    "clause_openers": (
        "Distinct clause openings",
        "A narrow range of continuations can accompany compressed noun phrases.",
        "Check whether a relative clause would clarify a modifier."),
    "common_word_gap": (
        "Common words absent from fixed-length passages",
        "Writers use these words to express relations and qualifications.",
        "Review transitions and uncertainty where needed. Avoid adding words to fill a list."),
    "comma_so_pct": (
        "Comma followed by so per 100 sentences",
        "The same connector can introduce either a purpose or a consequence.",
        "Check which relation each highlighted clause expresses."),
    "type.italic_peak60": (
        "Peak italic character share in paragraphs of 60+ words",
        "Typography can distinguish introduced terms from surrounding prose.",
        "Check whether definitions are easy to find at print size."),
    "formula.all3": (
        "Three numbered contributions beginning with we",
        "Parallel openings can make different kinds of contribution sound alike.",
        "Keep the parallel structure if it helps readers compare the contributions."),
    "capvoice.both_reference_rate": (
        "Personal pronouns and pointing expressions per 100 extracted caption tokens",
        "Captions spanning multiple PDF blocks may be truncated during extraction.",
        "Read the captions on their own and check what each label refers to."),
    "rh.spread_fig": (
        "Standard deviation of figure pages relative to main length",
        "Widely separated figures can require page turns during a comparison.",
        "Check whether figures discussed together are easy to compare."),
    "p1.above_abs": (
        "First-page caption above the abstract",
        "The visual may be the first explanation a reader sees.",
        "Check whether the caption makes sense before the abstract."),
    "panel.native_headed_count": (
        "Figures with lettered titles at the top",
        "Subplot headings can repeat the caption or compete with the axes.",
        "Keep titles that help distinguish the panels."),
    "version.native_local_short_decimal": (
        "Short label shared by multiple decimal versions",
        "A short label can refer to more than one version in the same figure.",
        "Identify the version in the label or legend."),
    "click.main_leak": (
        "Cross-page citation link covering a figure or table",
        "Clicking within the float may open a bibliography entry.",
        "Reflow the split citation, rebuild and check the PDF link rectangle."),
    "tbl.all_slash_group_any": (
        "Slash and parenthetical numbers in one cell",
        "Several quantities compete for the same column label.",
        "Check that the header explains both the slash and the parentheses."),
    "tbl.multiple_markbold": (
        "Share of multi-column numeric tables describing emphasis",
        "Readers need to know which values are comparable within each group.",
        "Keep useful definitions of bold or highlighted entries and check their scope."),
}


def evaluate(key, value, sample):
    if key in EVENTS:
        return ("WARN" if value else "PASS"), f"Review any occurrence ({sum(x > 0 for x in sample)}/{len(sample)} peers)"
    low = key in LOW
    a, b = (10, 5) if low else (90, 95)
    inner, outer = np.percentile(sample, [a, b])
    sign = -1 if low else 1
    status = ("FAIL" if sign * value > sign * outer else
              "WARN" if sign * value > sign * inner else "PASS")
    op = "<" if low else ">"
    return status, f"Review {op}P{a} ({inner:.6g}), revise {op}P{b} ({outer:.6g}), n={len(sample)}"


def reference(scope, size):
    from .corpus import slices

    rows = slices(json.loads((DATA / "ref_patterns.json").read_text()))[scope]
    if (len(rows) != size or len({r["sha256"] for r in rows}) != size
            or any(not isinstance(r.get("arcs"), dict)
                   or not all(isinstance(k, str) and isinstance(v, (float, int)) and 0 < v <= 1
                              for k, v in r["arcs"].items())
                   or not r["values"] or not r["values"].keys() <= DESCRIPTIONS.keys()
                   or not all(np.isfinite(v) for v in r["values"].values()) for r in rows)):
        raise ValueError(f"Invalid pattern baseline for {scope}")
    return rows
