"""Measurements shared by the reference builder and the live report."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby
from statistics import median

import pymupdf as pm

from .layout import prefix, spot_prose
from .writing_lint.stats import FUNC_WORDS


def figure_lines(page, region, body_size):
    clip = pm.Rect(region.bbox) & page.rect
    if clip.is_empty:
        return
    data = page.get_text("dict", clip=clip, flags=pm.TEXTFLAGS_DICT & ~pm.TEXT_PRESERVE_IMAGES)
    for block in data["blocks"]:
        for line in block.get("lines", []):
            spans = [
                s
                for s in line["spans"]
                if s["text"].strip() and s.get("alpha", 255) and 0 < s["size"] <= body_size * 1.3
            ]
            if spans:
                yield spans


def measure_labels(paper):
    labels = {}
    fonts = []

    def add(text, location, limit=8):
        text = " ".join(unicodedata.normalize("NFKC", text).split()).strip(' .,:;“”"')
        words = re.findall("[a-z]+", text.lower())
        if len(words) <= limit and re.search("[a-zA-Z]{2}", text) and len(text) <= 145:
            labels.setdefault(" ".join(words), f"{location} “{text}”")

    for h in paper.sections:
        if h["zone"] == "main_core":
            add(re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", h["title"]), f"p.{h['page']} heading", 20)
    for p in paper.paragraphs:
        if p.zone == "main_core":
            for text in [p.leadin_text, *p.inline_bold_phrases, *p.italic_phrases]:
                if text:
                    add(text, f"p.{p.page_start} {p.section}")
    for t in paper.tables:
        if t.zone == "main_core":
            for label in t.row_labels:
                add(
                    re.sub(r"\s*(?:\[[\d, ]+\]|\([^()]*\b(?:19|20)\d\d[a-z]?\))", "", label),
                    f"Table {t.caption_num} p.{t.page}",
                )
    with pm.open(paper.path) as doc:
        for f in paper.figure_regions:
            if f.zone not in ("main_core", "appendix"):
                continue
            loc = prefix(f) + f"Figure {f.caption_num} p.{f.page}"
            spans = []
            for line in figure_lines(doc[f.page - 1], f, paper.body_size):
                spans.extend(line)
                text = " ".join(s["text"].strip() for s in line)
                if f.zone == "main_core" and len(text) <= 55 and not re.search("[=<>→]", text):
                    add(text, loc, 6)
            if spans:
                sizes = [s["size"] for s in spans for ch in s["text"] if not ch.isspace()]
                families = Counter()
                for s in spans:
                    families[s["font"]] += len(s["text"].strip())
                small = min(spans, key=lambda s: s["size"])
                fonts.append(
                    {
                        "location": loc, "zone": f.zone,
                        "ratio": median(sizes) / paper.body_size,
                        "minimum": small["size"],
                        "text": small["text"],
                        "bbox": small["bbox"],
                        "families": dict(families.most_common()),
                    }
                )
    return labels, fonts


def naming_stats(labels, counts, member):
    own = Counter(w for name in labels for w in name.split()) if member else Counter()
    vocab = len(counts) - sum(counts.get(w) == n for w, n in own.items())
    den = sum(counts.values()) - sum(own.values()) + 0.5 * (vocab + 1)

    def bits(name):
        words = name.split()
        return sum(math.log2(den / (max(0, counts.get(w, 0) - own[w]) + 0.5)) for w in words) / len(words)

    scores = sorted(((bits(k), v) for k, v in labels.items()), reverse=True)
    share = 100 * sum(len(k.split()) == 2 for k in labels) / len(labels) if labels else None
    return share, scores


def phrase_bursts(paper):
    hits = defaultdict(list)
    for p in paper.paragraphs:
        if not spot_prose(p):
            continue
        chunks = [(p.page_start, p.text)]
        if p.page_start != p.page_end and p.line_pages:
            chunks = [
                (page, " ".join(t for _, t in lines))
                for page, lines in groupby(zip(p.line_pages, p.line_texts), key=lambda pair: pair[0])
            ]
        for page, text in chunks:
            original = text
            text = re.sub(r"\[[^\]]*\]|\([^()]*\b(?:19|20)\d\d[^()]*\)", lambda m: "…" * len(m[0]), text)
            text = re.sub(
                r"(?i)\b(?:in|see|from|of|to|as shown in)\s+(?:sections?|sec\.|figures?|fig\.|tables?|appendix)\s+\w+",
                lambda m: "…" * len(m[0]),
                text,
            )
            words = list(re.finditer(r"\b[A-Za-z]+\b", text))
            for i, word in enumerate(words):
                for n in (2, 3):
                    window = words[i : i + n]
                    if len(window) != n:
                        continue
                    a, b = word.start(), window[-1].end()
                    # Also accept clause-initial transitions delimited by a comma.
                    opener = not text[:a].strip() or text[:a].rstrip()[-1] in ".!?,"
                    transition = opener and text[b:].startswith(",") and word[0].lower() in FUNC_WORDS
                    if not transition and any(w[0].lower() not in FUNC_WORDS for w in window):
                        continue
                    if not re.fullmatch(r"[a-zA-Z\s]+", text[a:b]) or any(
                        not w[0].islower() for w in window[1:]
                    ):
                        continue
                    if word[0].isupper() or (not word[0].islower() and not opener):
                        continue
                    phrase = " ".join(text[a:b].lower().split())
                    hits[page, phrase].append((original, a))

    def examples(matches):
        quotes = []
        for text, start in matches:
            bounds = [0, *(m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", text)), len(text)]
            quote = next(text[i:j].strip() for i, j in zip(bounds, bounds[1:]) if i <= start < j)
            if quote not in quotes:
                quotes.append(quote)
            if len(quotes) == 2:
                break
        return quotes

    return [
        (page, phrase, len(samples), examples(samples))
        for (page, phrase), samples in hits.items()
        if len(samples) >= 4
        and not any(
            page == pg
            and len(other.split()) == 3
            and phrase in (" ".join(other.split()[:2]), " ".join(other.split()[1:]))
            and len(samples) == len(rest)
            for (pg, other), rest in hits.items()
        )
    ]
