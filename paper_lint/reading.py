"""Local reading pointers. Show the source passages without prescribing sentence boundaries."""

import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from math import log, sqrt
from pathlib import Path

import numpy as np

from .corpus import slices
from .density import parser
from .sections import role
from .writing_lint.stats import _COHERENCE_STOPWORDS, split_sentences

REFERENCE = Path(__file__).parent / "data" / "ref_reading.json"
MODIFIERS = {"amod", "compound", "nmod"}
CITATION = re.compile(r"\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)|\[[\d, –-]+\]")
PRAISE = re.compile(r"\b(simple|effective|elegant|powerful|versatile|novel|new|rich) and "
                    r"(simple|effective|elegant|powerful|versatile|novel|new|rich)\b(?!-)", re.I)
EVALUATION = re.compile(
    r"\b(?:evaluations?|evaluat(?:e|ed|ing)|tests?|ablations?|experiments?|empirical study|compare|assess|benchmarking)\b",
    re.I,
)
PREVIEW = re.compile(
    r"\b(?:we (?:also |further |empirically )?(?:evaluate|test|benchmark|compare|validate)\b"
    r"|(?:is|are|was|were) (?:evaluated|tested|benchmarked) (?:on|in|across|against)\b"
    r"|we (?:show|study|examine) how .+? compares?\b"
    r"|we (?:conduct|present|perform|report) (?:an? )?(?:\w+ ){0,3}(?:experiments|evaluations?|study)\b"
    r"|(?:in summary|to summarize|in sum), .+? (?:provide|offer|present)s? (?:a|an) "
    r"(?:\w+ ){0,2}(?:benchmark|study|evaluation|analysis)\b)", re.I
)
OUTCOME = re.compile(
    r"\b(?:find|found|observe|observed|results?|show(?:s|ed)? that|demonstrate\w*|prove\w*|"
    r"achiev\w*|outperform\w*|match\w*|improve[sd]?|reduc\w*|exceed\w*|competitive|better|"
    r"worse|higher|lower|faster|slower|unlike|whereas|but|although|first|without)\b|[%×]", re.I
)


def _new_list(doc, seen):
    """Require plain, coordinated noun heads with their own premodifiers."""
    heads = {t for t in doc if t.pos_ == "NOUN" and t.dep_ not in MODIFIERS | {"poss"}
             and t.is_alpha and t.is_ascii and t.is_lower and len(t.lemma_) >= 3}
    fresh = {t for t in heads if t.lemma_ not in seen}
    seen.update(t.lemma_ for t in heads)
    for root in doc:
        if root not in heads or root.dep_ == "conj" or not root.conjuncts:
            continue
        group = sorted([root, *root.conjuncts], key=lambda t: t.i)
        if not heads.issuperset(group):
            continue
        # A dependency arc can span whole clauses. Reject such lists.
        for left, right in pairwise(group):
            gap = list(doc[left.i + 1:right.i])
            if gap and gap[0].text == ",":
                gap.pop(0)
            elif right != group[-1]:
                break
            if right == group[-1]:
                if not gap or gap[0].lower_ not in {"and", "or", "nor"}:
                    break
                gap.pop(0)
            if any(t.pos_ not in {"DET", "NUM", "ADJ", "ADV"} and t.dep_ not in MODIFIERS for t in gap):
                break
        else:
            phrases = {}
            for t in group:
                if t not in fresh:
                    continue
                i = t.i
                while (i and doc[i - 1].dep_ in MODIFIERS and doc[i - 1].is_lower
                       and doc[i - 1].is_alpha and t.is_ancestor(doc[i - 1])):
                    i -= 1
                # Discontinuous modifiers can hide a clause boundary.
                if any(x.i < i and x.dep_ in MODIFIERS for x in t.lefts):
                    continue
                if i < t.i and doc[t.i - 1].head == t:
                    phrases[t.lemma_] = doc[i:t.i + 1].text
            if len(phrases) >= 2:
                return ", ".join(f"“{p}”" for p in phrases.values())


def abstract_run(text):
    sentences = split_sentences(text)
    seen, current, best = set(), [], []
    for number, doc in enumerate(parser().pipe(sentences), 1):
        phrases = _new_list(doc, seen)
        if not phrases or not any(t.pos_ in {"VERB", "AUX"} for t in doc):
            current = []
            continue
        current.append(f"sentence {number} {phrases}")
        if len(current) > len(best):
            best = current.copy()
    return len(best) if len(sentences) >= 2 else None, " · ".join(best)


def closing(intro):
    # Scan backwards, through release statements and other housekeeping, up
    # to the latest outcome cue. Measure all evaluation mentions for P90,
    # but show only explicit inventories and paper-type summaries.
    remaining, tail = 200, []
    for where, sentence in reversed(intro):
        remaining -= len(sentence.split())
        if remaining < 0 or OUTCOME.search(sentence):
            break
        if re.search(r"\b(?:release|code|scripts?|supplementary)\b", sentence, re.I):
            continue
        if PREVIEW.search(sentence) or EVALUATION.search(sentence):
            tail.append((where, sentence))
    # A single measurement plan often defines scope the reader still needs.
    words = sum(len(s.split()) for _, s in tail)
    if len(tail) == 1 and not re.search(r"\b(?:in summary|to summarize|in sum),", tail[0][1], re.I):
        return words, ""
    if not all(PREVIEW.search(s) for _, s in tail):
        return words, ""
    return words, " · ".join(f"{w} “{s}”" for w, s in reversed(tail))


def parallel(paragraphs):
    """Maximize the weaker TF-IDF cosine in a pair of consecutive sentences."""
    windows = defaultdict(list)
    words, df = [], Counter()
    for label, where, sentences in paragraphs:
        if label not in ("Introduction", "Related Work"):
            continue
        first = len(words)
        for s in sentences:
            tokens = re.findall(r"[a-z]{3,}", CITATION.sub("", s).lower())
            words.append([t for t in tokens if t not in _COHERENCE_STOPWORDS])
            df.update(set(words[-1]))
        for j, (a, b) in enumerate(pairwise(sentences)):
            if all(len(words[k]) >= 3 for k in (first + j, first + j + 1)) and b.endswith((".", "?", "!")):
                windows[label].append((first + j, where, a, b))
    if not windows["Introduction"] or not windows["Related Work"]:
        return None, ""
    vectors = []
    for tokens in words:
        v = {w: n * (1 + log((len(words) + 1) / (df[w] + 1))) for w, n in Counter(tokens).items()}
        norm = sqrt(sum(x * x for x in v.values()))
        vectors.append({w: x / norm for w, x in v.items()})

    def cosine(i, j):
        return sum(x * vectors[j].get(w, 0) for w, x in vectors[i].items())

    triples = [set(zip(row, row[1:], row[2:])) for row in words]
    peak, site = 0, ""
    for i, p, a, b in windows["Introduction"]:
        for j, q, c, d in windows["Related Work"]:
            if (a, b) == (c, d):  # Leave identical passages to the duplicate prose check.
                continue
            value = min(cosine(i, j), cosine(i + 1, j + 1))
            if value > peak:
                peak = value
                # The peak alone can reflect topic overlap. Require a distinct
                # shared phrase for each step before showing a passage.
                first = triples[i] & triples[j]
                second = triples[i + 1] & triples[j + 1]
                site = ""
                if first and second and len(first | second) >= 2:
                    site = f"{p} “{a} {b}” · {q} “{c} {d}”"
    return round(peak, 6), site


def measure(paper):
    abstract = next((p.page_start for p in paper.paragraphs if p.zone == "abstract"), None)
    place = f"Abstract p.{abstract}" if abstract else "Abstract"
    entries = [("Abstract", place, split_sentences(paper.abstract_text))]
    for p in paper.paragraphs:
        if p.zone != "main_core":
            continue
        label = "Introduction" if re.fullmatch(r"1\.? Motivation", p.section, re.I) else role(p.section)
        if label in {"Introduction", "Related Work", "Conclusion"}:
            pages = str(p.page_start) if p.page_start == p.page_end else f"{p.page_start}–{p.page_end}"
            entries.append((label, f"{label} p.{pages}", split_sentences(p.text)))

    values, sites, praise, intro = {}, {}, defaultdict(list), []
    run, location = abstract_run(paper.abstract_text)
    if run is not None:
        values["abstract"], sites["abstract"] = run, f"{place} {location}"
    sentence_numbers = Counter()
    for label, where, sentences in entries:
        if label == "Related Work":
            continue
        for sentence in sentences:
            sentence_numbers[label] += 1
            if label == "Introduction":
                intro.append((where, sentence))
            if re.search(r"\b(?:but|while|though|although|not|yet|however)\b", sentence, re.I):
                continue
            for match in PRAISE.finditer(sentence):
                site = f"{where} sentence {sentence_numbers[label]} “{match[0]}”"
                praise[match[0].lower()].append((label, site))
    if intro:
        values["preview"], sites["preview"] = closing(intro)
    repeated = max((rows for rows in praise.values() if len({r[0] for r in rows}) >= 2),
                   key=len, default=[])
    values["praise"] = len(repeated)
    sites["praise"] = " · ".join(s for _, s in repeated)
    peak, location = parallel(entries)
    if peak is not None:
        values["parallel"], sites["parallel"] = peak, location
    return values, sites


RULES = {
    "abstract": (
        "Consecutive lists of new concepts", "sentences",
        "Adjacent sentences each coordinate at least two modified nouns with distinct new heads.",
        "Several new labels arrive together.",
        "Keep necessary lists. If the contrast is hard to follow, trim secondary labels.",
    ),
    "preview": (
        "Introduction closing preview", "words",
        "Count words in sentences mentioning evaluation in the final 200 words, stopping at any outcome cue. "
        "Only repeated previews or a summary of the paper type qualify.",
        "The introduction ends by describing the evaluation or the type of paper.",
        "Keep scope that matters. Otherwise trim the preview or replace it with a finding already in the paper.",
    ),
    "praise": (
        "Repeated appraisal", "mentions",
        "The same evaluative adjective pair appears at least three times across the abstract, introduction or conclusion.",
        "Repeating an appraisal can obscure what the method does.",
        "Try removing only the repeated adjectives. Keep technical distinctions and assumptions.",
    ),
    "parallel": (
        "Parallel passages in the introduction and related work", "similarity",
        "Both sentences share a three-word sequence with their counterparts after filtering common words. "
        "The score is the lower of the two TF-IDF similarities for the closest passage pair.",
        "These passages cover similar material in the same order.",
        "Compare the second passage with the first. Keep new evidence, comparisons and necessary background.",
    ),
}


def reference(rows, ref_slice):
    groups = slices(rows)
    if (len(rows) != 171 or len({r["digest"] for r in rows}) != 171
            or len(groups["all"]) != 149 or len(groups["systems"]) != 22
            or any(not {"abstract", "preview", "praise"} <= r["values"].keys()
                   or not all(map(np.isfinite, r["values"].values())) for r in rows)):
        raise ValueError("Invalid reading reference")
    return groups[ref_slice]


def reading_checks(paper, ref_slice="all", digest=None):
    from .checks import IMPROVE, check

    values, sites = measure(paper)
    refs = reference(json.loads(REFERENCE.read_text()), ref_slice)
    rows = []
    for key, (title, unit, criterion, why, advice) in RULES.items():
        if not sites.get(key):
            continue
        value = values[key]
        if (key == "abstract" and value < 2) or (key == "praise" and value < 3):
            continue
        sample = [r["values"][key] for r in refs if r["digest"] != digest and key in r["values"]]
        if not sample:
            continue
        upper = np.percentile(sample, 90)
        if value <= upper:
            continue
        info = f"{value:.3g} {unit} (P90 {upper:.3g}, n={len(sample)})"
        row = check(f"RD.{key}", title, IMPROVE, info, why, sites[key], criterion)
        row["suggestion"] = advice
        rows.append(row)
    return rows
