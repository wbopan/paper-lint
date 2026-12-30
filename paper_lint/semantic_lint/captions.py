"""Dependency-linked compound runs in captions, counting hyphenated parts."""

import re

from ..layout import prefix


def stacks(doc):
    groups = list(re.finditer(r"\b[A-Za-z]+(?:[-‐‑][A-Za-z]+)*\b", doc.text))
    seen = len(doc.text)
    for r in reversed(range(len(groups))):
        a, b = groups[r].span()
        span = doc.char_span(a, b)
        if b > seen or not span or span[-1].pos_ not in {"PROPN", "NOUN"}:
            continue
        for word in reversed(groups[:r]):
            start, end = word.span()
            part = doc.char_span(start, end)
            if not part or not doc.text[end:a].isspace() or span[0].is_sent_start:
                break
            if not any(
                span.start <= t.head.i < span.end
                and (
                    t.dep_ == "compound"
                    or (t.dep_ == "nmod" and t.pos_ in {"NOUN", "PROPN"})
                    or (re.search("[-‐‑]", part.text) and t.dep_ in {"amod", "nmod", "npadvmod", "acl"})
                )
                for t in part
            ):
                break
            span = doc[part.start : span.end]
            a = start
        seen = a
        if any(t.pos_ == "PROPN" and (t.i != span.start or not t.is_title) for t in span):
            continue
        if len(re.findall("[A-Za-z]+", span.text)) >= 4:
            yield span.text


def caption_hits(paper, nlp, *, zones=("main_core", "appendix")):
    caps = [c for c in paper.captions if c.zone in zones and c.kind in {"figure", "table"}]
    return [
        prefix(cap) + f"{cap.kind.title()} {cap.num} p.{cap.page} “{phrase}”"
        for cap, doc in zip(caps, nlp.pipe([c.semantic_text or c.text for c in caps]))
        for phrase in stacks(doc)
    ]
