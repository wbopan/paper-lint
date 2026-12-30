"""Advisory checks for repeated identifiers, numeric rows and display labels."""

import re
from collections import defaultdict
from decimal import Decimal

import pymupdf as pm

from .discourse import quote
from .framing import normalize
from .layout import prefix

ARXIV = re.compile(
    r"\b(?:arxiv(?: preprint)?(?:\.org)?(?:/abs/|/pdf/|[:. ]+)|abs/)\s*(\d{4}\.\s*\d{4,5})(?:v\d+)?\b",
    re.IGNORECASE,
)
TAG = re.compile(r"\(\s*([1-9]\d{0,2}[a-z]?)\s*\)$")
CALL = re.compile(
    r"\b(?:eq(?:uation|n)?s?\.?|formula(?:e|s)?|inequalit(?:y|ies))\s*(?:no\.\s*)?\(?\s*([1-9]\d{0,2}[a-z]?)\b",
    re.IGNORECASE,
)
CONTEXT = re.compile(
    r"\b(?:see|combine|combining|into|from|in|by|following|like|using|above|apply|applying|of|obtain|satisfy|satisfies|solving|solve|according to|and|through|via|bound|objective|expression|condition|update|loss|constraints?|setting|problem|step|optimization|result|definition|both)\s*\(([1-9]\d{0,2}[a-z]?)\)",
    re.IGNORECASE,
)


def displays(page, two_col):
    for block in page.get_text(
        "dict", flags=pm.TEXTFLAGS_DICT & ~pm.TEXT_PRESERVE_IMAGES
    )["blocks"]:
        for line in block.get("lines", []):
            text = normalize(" ".join(s["text"] for s in line["spans"]))
            m = TAG.search(text)
            if not m:
                continue
            prefix = text[: m.start()].strip()
            right = line["bbox"][2] / page.rect.width
            margin = right > 0.69 or (two_col and 0.39 < right < 0.51)
            if margin and (
                not prefix
                or (len(prefix) <= 2 and not re.search(r"\w", prefix))
                or (
                    re.search(r"[=≈≤≥<>∑∏∫∈→←±×+∇√α-ω]", prefix)
                    and len(re.findall("[a-z]{3,}", prefix)) < 4
                )
            ):
                yield m[1]


def equations(paper, doc):
    tags = {}
    for i in range(min(paper.main_core_end_page, len(doc))):
        for num in displays(doc[i], paper.is_two_col):
            tags.setdefault(num, i + 1)
    if len(tags) < 2:
        return {}
    called = set()
    unknown_link = False
    for page in doc:
        text = normalize(page.get_text())
        called.update(n.lower() for rx in (CALL, CONTEXT) for n in rx.findall(text))
        tokens = page.get_text("words")
        for link in page.get_links():
            dest = link.get("nameddest") or ""
            target = link.get("page", -1) + 1
            if (
                target not in tags.values()
                or dest
                and not dest.lower().startswith("equation.")
            ):
                continue
            box = link["from"]
            label = "".join(
                w[4]
                for w in tokens
                if pm.Point(0.5 * (w[0] + w[2]), 0.5 * (w[1] + w[3])) in box
            ).strip("() .,")

            if tags.get(label) == target:
                called.add(label)
            elif dest.lower().startswith("equation."):
                number = dest.rsplit(".", 1)[-1]
                if tags.get(number) == target:
                    called.add(number)
                else:
                    unknown_link = True
    if unknown_link:
        return {}
    missing = [f"({num}) p.{page}" for num, page in tags.items() if num not in called]
    return {
        "eqfull.nocall_multi": (
            int(len(missing) == len(tags)),
            f"{len(tags)} detected main displays · No supported PDF call: "
            + (", ".join(missing) or "none"),
        )
    }


def bibliography(entries, doc):
    ids = defaultdict(list)
    for i, raw in enumerate(entries, 1):
        text = normalize(raw)
        for code in sorted({m[1].replace(" ", "") for m in ARXIV.finditer(text)}):
            ids[code].append((i, text))
    duplicates = []
    for code, items in ids.items():
        if len(items) < 2:
            continue
        places = []
        for i, text in items:
            # PDF columns can interleave the title with an arXiv label.
            # Quote only a contiguous author/year prefix verified on the page.
            year = re.search(
                r"\b(?:19|20)\d\d[a-z]?\b", text[: ARXIV.search(text).start()]
            )
            prefix = text[: year.end()] if year else ""
            pages = [p.number + 1 for p in doc if p.search_for(code)]
            exact = [n for n in pages if doc[n - 1].search_for(text)]
            pages = exact or pages
            verified = [n for n in pages if prefix and doc[n - 1].search_for(prefix)]
            location = (
                "p." + "/".join(map(str, verified or pages))
                if pages
                else "page unresolved"
            )
            places.append(
                f"entry {i} {location}" + (" " + quote(prefix) if verified else "")
            )
        duplicates.append(f"arXiv:{code} " + " · ".join(places))
    return (
        {
            "bsig.dup_arxiv": (
                len(duplicates),
                " · ".join(duplicates)
                or f"{len(entries)} extracted entries, no repeated ID",
            )
        }
        if entries
        else {}
    )


def proofread(paper):
    with pm.open(paper.path) as doc:
        return equations(paper, doc) | bibliography(paper.ref_entries, doc)


CELL = re.compile(r"([+−-]?(?:\d+(?:\.\d+)?|\.\d+))(%?)[*†‡]*")


def vectors(tables):
    seen = defaultdict(list)
    matches = []
    candidates = set()
    for t in tables:
        if t.zone not in ("main_core", "appendix"):
            continue
        for i, row in enumerate(t.cell_rows, 1):
            if not row or not re.search("[A-Za-z]", row[0]):
                continue
            if row[0] in getattr(t, "header_cells", ()):
                continue
            # Never silently compare a subset when a cell contains an
            # unparsed value, a missing marker or a second measurement.
            nums = [
                (j, m)
                for j, cell in enumerate(row[1:])
                if (m := CELL.fullmatch("".join(normalize(cell).split())))
            ]
            if len(nums) < 2 or len(nums) != len(row) - 1:
                continue
            values = tuple((Decimal(m[1].replace("−", "-")), m[2]) for _, m in nums)
            if len({n for n, _ in values}) < 2:
                continue
            name = normalize(row[0])
            where = prefix(t) + f"Table {t.caption_num} p.{t.page} row {i} {quote(name)}"
            candidates.add((id(t), name.casefold()))
            for table, label, old in seen[values]:
                if table is not t or label != name.casefold():
                    matches.append(
                        old
                        + " and "
                        + where
                        + " · "
                        + quote(", ".join(m[0] for _, m in nums))
                    )
            seen[values].append((t, name.casefold(), where))
    return (
        {
            "tvec.both_same_rounded_any": (
                int(bool(matches)),
                " · ".join(matches) or "No repeated extracted row vector",
            )
        }
        if len(candidates) >= 2
        else {}
    )
