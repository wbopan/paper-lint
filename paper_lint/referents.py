"""Review pointers with two visible readings. A match does not establish identity."""

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean
from typing import NamedTuple

from .layout import prefix, spot_prose
from .writing_lint.stats import split_sentences


class Passage(NamedTuple):
    source: str
    text: str

    def quote(self):
        return f'{self.source} “{self.text}”'


def _sentences(p):
    pages = f"p.{p.page_start}" if p.page_start == p.page_end else f"pp.{p.page_start}–{p.page_end}"
    by_page = defaultdict(list)
    if p.page_start != p.page_end:
        for number, line in zip(p.line_pages, p.line_texts):
            by_page[number].append(line)
    for s in split_sentences(p.text):
        found = [page for page, lines in by_page.items() if s in " ".join(lines)]
        place = f"p.{found[0]}" if len(found) == 1 else pages
        yield Passage(f"{prefix(p)}{place} {p.section}".strip(), s)


_NAME = re.compile(r"(?<![\w-])[A-Z][a-zA-Z0-9]+(?:-[a-zA-Z0-9]+|\.\d+)*(?![\w-])")
_SKIP = set("the we both all for in to by of it if as or on these this that our when with and "
            "an at from unlike only each appendix table figure section theorem proof lemma".split())


def _names(rows):
    names = defaultdict(list)
    slots = defaultdict(dict)
    for row in rows:
        terms = []
        for m in _NAME.finditer(row.text):
            if m[0].lower() in _SKIP or row.text[m.end():].startswith(" et al."):
                continue
            start = m.start()
            if terms and row.text[terms[-1][1]:start] == " ":
                start = terms.pop()[0]
            terms.append((start, m.end(), row.text[start:m.end()]))
        for word in dict.fromkeys(t[2] for t in terms):
            names[word].append(row)
        for (_, end, a), (start, _, b) in zip(terms, terms[1:]):
            link = row.text[end:start].strip()
            if link in ("and", "or"):
                slots[a].setdefault(("left", link, b), row)
                slots[b].setdefault(("right", link, a), row)
    return names, slots


def _name_pairs(main, appendix):
    """Only compare exclusive names in the same position beside a shared name."""
    a, sa = _names(main)
    b, sb = _names(appendix)
    left = [w for w in a if w not in b and len(a[w]) >= 2]
    right = [w for w in b if w not in a and len(b[w]) >= 2]
    candidates = [(x, y, slot) for x in left if x in sa for slot in sa[x]
                  for y in right if y in sb and slot in sb[y]]
    if not candidates:
        return

    # Match each sentence to its closest masked context on the other side.
    # Averaging in both directions avoids rewarding frequently repeated labels.
    vectors = defaultdict(list)
    df = Counter()
    for name in left + right:
        for row in a.get(name) or b[name]:
            context = re.sub(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", "", row.text)
            words = Counter(re.findall(r"[a-z0-9]{2,}", context.lower()))
            vectors[name].append(words)
            df.update(words.keys())
    n = sum(map(len, vectors.values()))
    for group in vectors.values():
        for vec in group:
            for w in vec:
                vec[w] *= 1 + math.log((1 + n) / (1 + df[w]))
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1
            for w in vec:
                vec[w] /= norm

    @lru_cache(None)
    def alignment(x, y):
        xs, ys = vectors[x], vectors[y]
        ax, ay = [0.0] * len(xs), [0.0] * len(ys)
        for i, u in enumerate(xs):
            for j, v in enumerate(ys):
                score = sum(value * v[w] for w, value in u.items())
                ax[i], ay[j] = max(ax[i], score), max(ay[j], score)
        return mean(ax) + mean(ay)

    def best(name, options):
        scores = {other: alignment(*sorted((name, other))) for other in options}
        top = max(scores.values())
        return [w for w in options if top and scores[w] == top]

    from spacy.lang.en.stop_words import STOP_WORDS

    def cues(name):
        return {w for vec in vectors[name] for w in vec if w not in STOP_WORDS}

    seen = set()
    for x, y, slot in candidates:
        if (x, y) in seen or best(x, right) != [y] or best(y, left) != [x]:
            continue
        if not (cues(x) & cues(y)) - set(re.findall(r"[a-z0-9]+", slot[2].lower())):
            continue
        if any(re.search(r"(?:\bet al\. \(\d{4}\) \(" + re.escape(name) + r"\)|"
                         + re.escape(name) + r" \(\w+ et al\., \d{4}\))", row.text)
               for name, rows in ((x, a[x]), (y, b[y])) for row in rows):
            continue
        seen.add((x, y))
        yield x, y, sa[x][slot], sb[y][slot]


def _phrases(rows):
    """Two repeated ordinary words with matching left AND right contexts."""
    contexts = defaultdict(dict)
    counts = Counter()
    for row in rows:
        words = row.text.split()
        for i, (a, b) in enumerate(zip(words, words[1:])):
            b = b.rstrip(".,")
            if len(a) < 4 or len(b) < 4 or not (a + b).isalpha() or not (a + b).islower():
                continue
            term = a + " " + b
            counts[term] += 1
            if i >= 3:
                contexts[term][("before", *words[i-3:i])] = row
            if i + 5 <= len(words):
                contexts[term][("after", *words[i+2:i+5])] = row
    return counts, contexts


def _phrase_pairs(main, appendix):
    a, ca = _phrases(main)
    b, cb = _phrases(appendix)
    edges = defaultdict(set)
    for x in a:
        if a[x] >= 2 and x not in b:
            for edge in ca[x]:
                edges[edge].add(x)
    for y in b:
        if b[y] < 2 or y in a:
            continue
        for edge, row in cb[y].items():
            if edge[0] != "before" or len(edges[edge]) != 1:
                continue
            x, = edges[edge]
            if not (set(x.split()) & set(y.split())) and any(
                e[0] == "after" and e in ca[x] and cb[y][e] != row and ca[x][e] != ca[x][edge]
                for e in cb[y]
            ):
                yield x, y, ca[x][edge], row
                break


def _table_pairs(tables):
    # Require one distinct modifier per zone and a distinctive compound head.
    variants = {"main_core": defaultdict(dict), "appendix": defaultdict(dict)}
    for t in tables:
        if t.zone not in variants:
            continue
        for label in t.row_labels + [c for row in t.cell_rows[:2] for c in row]:
            m = re.fullmatch(r"([A-Z][a-zA-Z-]+) ([A-Z]\w+(?:-\w+)+)(?: \([^()]*\))?", label)
            if m:
                variants[t.zone][m[2]][m[1]] = Passage(f"Table {t.caption_num} p.{t.page}", label)
    for head, a in variants["main_core"].items():
        b = variants["appendix"].get(head, {})
        if len(a) == len(b) == 1 and a.keys() != b.keys():
            x, y = next(iter(a)), next(iter(b))
            yield f"{x} {head}", f"{y} {head}", a[x], b[y]


def _relatives(rows):
    from .semantic_lint.model import nlp

    chain = re.compile(r"\b(?:for|to|with|alongside|in|against|over)\b.*\b(?:that|which) ")
    candidates = [r for r in rows if len(r.text.split()) <= 60 and chain.search(r.text)]
    for row, doc in zip(candidates, nlp.pipe([r.text for r in candidates])):
        for rel in doc:
            if rel.i < 2 or rel.text not in ("that", "which") or rel.dep_ != "nsubj" or rel.head.dep_ != "relcl":
                continue
            near = doc[rel.i - 1 - (doc[rel.i - 1].text == ",")]
            if near.head.text == "as" or near.dep_ != "pobj" or near.tag_ not in ("NN", "NNS"):
                continue
            far = near.head.head
            modified = far.dep_ == "amod"
            if modified:
                far = far.head
            if far.tag_ != near.tag_ or rel.head.head not in (near, far):
                continue
            if rel.head.tag_ != ("VBZ" if near.tag_ == "NN" else "VBP"):
                continue
            # Plain "of" chains are common. Keep competing named measures
            # or an intervening adjective phrase followed by a possessive.
            if far.lemma_ != near.lemma_ and not (
                modified and any(t.dep_ == "poss" for t in rel.head.subtree)
            ):
                continue

            def noun(t):
                return doc[t.i - 1:t.i + 1].text if t.i and doc[t.i - 1].dep_ == "amod" else t.text

            if noun(far) != noun(near) and "instead" not in row.text:
                yield f"{noun(far)} or {noun(near)}? {row.quote()}"


def _percentages(main, appendix):
    from .semantic_lint.model import nlp

    def population(doc, start):
        return next((chunk for chunk in doc.noun_chunks if chunk.start_char == start
                     and chunk.root.tag_ == "NNS" and chunk.root.head.text == "of"), None)

    explicit = defaultdict(list)
    for row in main + appendix:
        for m in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?%) of ", row.text):
            explicit[m[1]].append((m.end(), row))
    for row in main:
        m = re.search(r"% of (.+?), (?:and|but) (\d+(?:\.\d+)?%) (?!of )", row.text)
        if not m or m[2] not in explicit:
            continue
        doc = nlp(row.text)
        first = population(doc, m.start(1))
        if not first or not any(t.idx == m.end(2) - 1 and t.dep_ in ("nsubj", "nsubjpass") for t in doc):
            continue
        # Matching digits alone do not establish a second population.
        cues = {t.lower_ for t in doc if t.idx >= m.end() and t.is_alpha and not t.is_stop}
        for start, other in explicit[m[2]]:
            if other == row:
                continue
            source = nlp(other.text)
            second = population(source, start)
            if not second or second.root.lemma_ == first.root.lemma_:
                continue
            if cues.intersection(t.lower_ for t in source if t.idx >= second.end_char):
                yield f"{m[2]} of {first.text} or {second.text}? {row.quote()} / {other.quote()}"


def _demonstratives(parsed):
    """A percentage switches to a new row after a quantified comparison."""
    for p in parsed.paragraphs:
        if not spot_prose(p) or "% of these " not in p.text:
            continue
        rows = list(_sentences(p))
        for i, row in enumerate(rows):
            m = re.search(r"(\d+(?:\.\d+)?%) of these ([a-z]+s)\b", row.text)
            if not m:
                continue
            prior = next((r for r in reversed(rows[:i]) if re.search(
                r"\b\d+ (?:shared |common )?" + m[2] + r"\b", r.text)), None)
            if not prior:
                continue
            for t in parsed.tables:
                header = next((r for r in t.cell_rows if len(r) > 1 and r[1].lower().startswith(
                    ("valid ", "eligible ", "accepted ", "completed "))), None)
                if not header:
                    continue
                counts = {r[0]: r[1] for r in t.cell_rows if len(r) == len(header) and r[1].isdigit()
                          and re.search(r"[A-Z]", r[0])}

                def labels(text):
                    text = text.replace("- ", "-")
                    return {k for k in counts if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", text)}

                old, new = labels(prior.text), labels(row.text)
                if len(old) >= 2 and len(new) == 1 and old.isdisjoint(new):
                    label, = new
                    yield (f"{m[1]} of the earlier {m[2]} or {label}’s {counts[label]} {header[1].lower()} "
                           f"(Table {t.caption_num} p.{t.page})? {prior.quote()} / {row.quote()}")
                    break


def referent_checks(parsed):
    from .checks import IMPROVE, check, counted

    main = [s for p in parsed.paragraphs if p.zone == "main_core" for s in _sentences(p)]
    appendix = [s for p in parsed.paragraphs if p.zone == "appendix" for s in _sentences(p)]
    targets = [s for p in parsed.paragraphs if spot_prose(p) for s in _sentences(p)]
    drift = [f"{x} / {y} · {a.quote()} / {b.quote()}" for x, y, a, b in (
        *_name_pairs(main, appendix), *_phrase_pairs(main, appendix), *_table_pairs(parsed.tables)
    )]
    results = []
    for key, title, items, reason, criterion, action in (
        ("TERM.variant_drift", "Main and appendix labels", drift,
         "Different names may suggest different variants.",
         "Compare names sharing a parallel context or a compound table label.",
         "Reuse one name only if the definitions and settings agree."),
        ("REF.relative", "Relative clause attachment", list(_relatives(targets)),
         "Two nouns fit the relative clause.",
         "Check competing nouns with matching grammatical number.",
         "Move the clause next to its intended subject if needed."),
        ("REF.denominator", "Percentage references", [*_percentages(targets, []), *_demonstratives(parsed)],
         "The same percentage can refer to different populations.",
         "Compare an implicit population with a second named candidate.",
         "Check the count before choosing a more precise noun."),
    ):
        if items:
            entry = check(key, title, IMPROVE, counted(items, "pair"), reason, " · ".join(items), criterion)
            entry["suggestion"] = action
            results.append(entry)
    return results
