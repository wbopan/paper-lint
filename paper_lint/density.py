"""Paragraph-level dependency parsing with physical-line verification."""

import re
import unicodedata
from functools import lru_cache
from itertools import pairwise

import numpy as np
import pymupdf as pm

from .visual_checks.geometry import columns, inside, text

HYPHEN = re.compile(r"(?<![\w-])[A-Za-z][a-z]+(?:-[a-z]{2,})+(?![\w-])")


@lru_cache(maxsize=1)
def parser():
    # Keep tokenizer exceptions local to this pipeline. The semantic checks
    # use spaCy's default sentence boundaries and named entities.
    import spacy

    model = spacy.load("en_core_web_sm", exclude=["ner"])
    for name in [
        "Eq.",
        "Eqs.",
        "Fig.",
        "Figs.",
        "Tab.",
        "Sec.",
        "Secs.",
        "Def.",
        "Thm.",
        "Prop.",
        "Alg.",
        "App.",
        "Apps.",
        "vs.",
        "i.e.",
        "e.g.",
        "cf.",
        "resp.",
        "approx.",
        "w.r.t.",
        "w.l.o.g.",
    ]:
        model.tokenizer.add_special_case(name, [{"ORTH": name}])
    return model


def pairs(s):
    for t in s:
        head = t.head
        if head.i != t.i + 1 or head.i >= s.end or t.dep_ not in ("amod", "compound"):
            continue
        if t.pos_ not in ("ADJ", "NOUN") or head.pos_ != "NOUN":
            continue
        if not re.fullmatch("[A-Za-z][a-z]+", t.text) or not re.fullmatch("[a-z]{2,}", head.text):
            continue
        a, b = t.idx - s.start_char, head.idx - s.start_char
        if (
            not s.text[a + len(t) : b].isspace()
            or (a and s.text[a - 1] == "-")
            or s.text[b + len(head) :].startswith("-")
        ):
            continue
        yield (t.lemma_ + " " + head.lemma_).lower(), t.dep_ == "compound" and t.pos_ == "NOUN"


def modifiers(s, printed):
    for phrase in s.noun_chunks:
        root = phrase.root
        if root.pos_ == "NOUN" and root.is_alpha:
            for m in HYPHEN.finditer(phrase.text):
                if m.end() + phrase.start_char < root.idx and m[0].lower() in printed:
                    yield m[0].lower()


def printed_modifiers(page, paper, cols):
    """Require visible ink throughout a word in the physical body text."""
    i = page.number + 1
    masks = [c.bbox for c in getattr(paper, "captions", []) + getattr(paper, "tables", []) if c.page == i]
    visible = {}
    for s in text(page):
        if "-" not in s["text"] or min(s["color"].to_bytes(3, "big")) >= 235:
            continue
        if cols and (
            not 0.8 * paper.body_size <= s["em"] <= 1.22 * paper.body_size
            or not any(inside(s, c) for c in cols)
        ):
            continue
        if any(inside(s, m) for m in masks):
            continue
        for m in HYPHEN.finditer(unicodedata.normalize("NFKC", s["text"])):
            visible.setdefault(m[0].lower(), []).append(pm.Rect(s["bbox"]))
    if not visible:
        return set()
    confirmed = set()
    dl = page.get_displaylist(annots=False)
    for x, y, u, v, word, *_ in page.get_text("words"):
        if "-" not in word:
            continue
        for m in HYPHEN.finditer(unicodedata.normalize("NFKC", word)):
            name = m[0].lower()
            if name not in visible or name in confirmed:
                continue
            box = pm.Rect(x, y, u, v)
            center = (box.tl + box.br) * 0.5
            if not any(c.contains(center) for c in visible[name]):
                continue
            if cols and not any(c.contains(center) for c in cols):
                continue
            pix = dl.get_pixmap(matrix=pm.Matrix(3, 3), clip=box, colorspace=pm.csGRAY)
            if pix.width < 3 or not pix.height:
                continue
            gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
            if all(
                np.ptp(tile) > 30 and np.mean(tile < 220) > 0.025 for tile in np.array_split(gray, 3, axis=1)
            ):
                confirmed.add(name)
    return confirmed


def measure(paper, known=None):
    paras = [q for q in paper.paragraphs if q.zone == "main_core"]
    printed = {}
    with pm.open(paper.path) as doc:
        cols = columns(paper, doc) if getattr(paper, "text_frame", None) else []
        for i in range(1, max((q.page_end for q in paras), default=0) + 1):
            printed[i] = printed_modifiers(doc[i - 1], paper, cols)

    vocab = set()
    rows = []
    docs = parser().pipe([paper.abstract_text or ""] + [q.text for q in paras], batch_size=24)
    for para, doc in zip([None, *paras], docs):
        for s in doc.sents:
            terms = list(pairs(s))
            vocab.update(k for k, _ in terms)
            if not para:
                continue
            n = sum(t.is_alpha for t in s)
            eligible = 8 <= n <= 60 and any(t.tag_ in {"VBD", "VBZ", "VBP", "MD"} for t in s)
            pages = range(para.page_start, para.page_end + 1)
            hy = set(modifiers(s, set().union(*(printed[j] for j in pages)))) if eligible else None
            loc = str(para.page_start) if len(pages) == 1 else f"{pages.start}–{pages.stop - 1}"
            rows.append(
                (para.section, hy, n, [k for k, nn in terms if nn], f"p.{loc} · {para.section}", s.text)
            )
    values, where = {}, {}
    best = -1
    for a, b in pairwise(rows):
        if a[0] != b[0] or a[1] is None or b[1] is None:
            continue
        names = a[1] | b[1]
        if len(names) > best:
            best = len(names)
            values["distinct_hyp2"] = best
            loc = a[4] if a[4] == b[4] else a[4] + " to " + b[4]
            where["distinct_hyp2"] = f"{loc} · {', '.join(sorted(names)) or 'No matches'} · {a[5]} {b[5]}"
    total = sum(r[2] for r in rows)
    if total:
        count = sum(len(r[3]) for r in rows)
        values["body_nn100"] = 100 * count / total
        spots = []
        for _, _, n, nn, loc, s in rows:
            if nn:
                fresh = [k for k in nn if not known or k not in known]
                spots.append((len(fresh), -n, f"{loc} · {', '.join(fresh or nn)} · {s}"))
        spots.sort(key=lambda v: v[:2], reverse=True)
        where["body_nn100"] = " · ".join([f"{count} pairs in {total} words"] + [t for _, _, t in spots[:3]])
    return values, where, sorted(vocab)
