"""Literal framing signals. Prevalence is document frequency in fixed zone samples."""

import re
import unicodedata
from collections import Counter

from .layout import prefix, spot_blocks
from .writing_lint.stats import split_sentences

CORE = {
    "result(s)": 102,
    "performance": 86,
    "respectively": 76,
    "difference(s)": 75,
    "effect(s)": 66,
    "improvement(s)": 62,
}
# Only the general adverb recurred in multiple drafts with zero early matches.
RARE = {"cleanly": 0}
COMBINED = re.compile(r"\b(?:conclusions? and discussion|discussion and conclusions?)\b", re.IGNORECASE)
ABSTRACT = re.compile(r"\d\s*%|\bwe evaluate\b", re.IGNORECASE)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


FOLD = re.compile(r"\b(?:five|six|seven|eight|nine|ten)[-‐‑]?fold\b", re.I)
CROSS_VALIDATION = re.compile(
    r"[\s‐‑-]*(?:stratified\s+)?(?:cross[\s‐‑-]*validat\w*|cv)\b", re.I
)


def spelled_folds(paper):
    """Locate each spelled multiplier in prose, excluding validation folds."""
    positions = Counter()
    for p in spot_blocks(paper):
        section = "Abstract" if p.zone == "abstract" else p.section
        positions[section, p.page_start] += 1
        text = normalize(p.text)
        for match in FOLD.finditer(text):
            if CROSS_VALIDATION.match(text, match.end()):
                continue
            yield prefix(p) + f"p.{p.page_start} {section} ¶{positions[section, p.page_start]} **{match[0]}**"


def table_performance(paper):
    tables = [normalize(c.text) for c in paper.captions if c.zone == "main_core" and c.kind == "table"]
    if tables:
        return bool(re.search(r"\bperformance\b", " ".join(tables), re.IGNORECASE))


def framing(paper):
    heads = [h for h in paper.sections if h["zone"] in ("main_core", "post_conclusion")]
    titles = {normalize(h["title"]) for h in heads}
    combined = [f"p.{h['page']} “{h['title']}”" for h in heads if COMBINED.search(normalize(h["title"]))]
    caps = [c for c in paper.captions if c.zone == "main_core"]
    cap_text = [normalize(c.text) for c in caps]
    tokens, rare = set(), []
    for p in spot_blocks(paper):
        text = normalize(p.text)
        if not getattr(p, "caption", False) and (
            text in titles
            or re.match(r"^(Figure|Table) \d+:", text)
            or any(len(text) >= 12 and text in c for c in cap_text)
        ):
            continue
        if p.section and text.startswith(p.section + " "):
            text = text[len(p.section) :].strip()
        words = set(re.findall(r"\b[a-z]+\b", text.lower()))
        if p.zone == "main_core" and not getattr(p, "caption", False):
            tokens.update(words)
        for word, freq in RARE.items():
            if word in words:
                rare.extend(
                    f"{prefix(p)}p.{p.page_start} **{word}** ({freq}/102) “{s}”" if len(s) <= 85
                    else f"{prefix(p)}p.{p.page_start} {p.section} **{word}** ({freq}/102)"
                    for s in split_sentences(text)
                    if re.search(rf"\b{word}\b", s, re.IGNORECASE)
                )
    missing = [
        f"{k} ({n}/102)"
        for k, n in CORE.items()
        if not tokens.intersection({k.replace("(s)", ""), k.replace("(s)", "s")})
    ]
    table_gap = table_performance(paper) is False
    abstract = normalize(paper.abstract_text)
    quotes = []
    for i, sentence in enumerate(split_sentences(abstract), 1):
        if ABSTRACT.search(sentence):
            matches = re.findall(r"\d+(?:[.,]\d+)?\s*%|\bwe evaluate\b", sentence, re.I)
            quotes.append(f"Abstract s.{i} **" + ", ".join(matches) + "**")
    return missing, bool(table_gap), rare, quotes, combined
