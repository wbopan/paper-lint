"""Descriptive syntax and discourse checks on the existing PDF prose view."""

import re
from collections import Counter

from .framing import normalize
from .layout import prefix, spot_blocks
from .sections import role
from .writing_lint.stats import split_sentences

ARC = "arc.cli_1000_pre_peer_missing"
DEPS = {
    "nsubj",
    "nsubjpass",
    "csubj",
    "csubjpass",
    "dobj",
    "obj",
    "dative",
    "attr",
    "oprd",
    "acomp",
    "ccomp",
    "xcomp",
    "advcl",
    "aux",
    "auxpass",
    "mark",
    "relcl",
    "acl",
    "advmod",
    "npadvmod",
    "prep",
    "agent",
    "expl",
    "neg",
    "amod",
    "compound",
    "det",
    "nummod",
    "poss",
    "pobj",
    "pcomp",
    "cc",
    "conj",
    "predet",
    "quantmod",
    "prt",
}
WORD = re.compile(r"\b[A-Za-z]+(?:[’'][A-Za-z]+)?(?:-[A-Za-z]+)*\b", re.ASCII)
MODALS = ["can", "could", "may", "might", "will", "would", "shall", "should", "must"]
POSSIBLE = re.compile(
    r"\b(?:possibly|possible|potentially|perhaps|plausible|plausibly|conceivably|seemingly|likely|unlikely)\b",
    re.IGNORECASE,
)
AUTHOR = r"[A-ZÀ-Þ][\w’'\-]+(?: et al\.| (?:and|&) [A-ZÀ-Þ][\w’'\-]+)?"
YEAR = r"(?:19|20)\d\d[a-z]?"
CITE = re.compile(
    rf"\[(?:[\d,; –—-]+|[A-Z][A-Za-z+]+\d\d[a-z]?)\]|\b{AUTHOR}(?:,? +| *\( *){YEAR}\b"
)
AUTHOR_YEAR = re.compile(rf"\b{AUTHOR}(?:,? +| *\( *){YEAR}\b")
KEY = r"[A-Z][A-Za-z+]*\d\d[a-z]?"
CITATION_KEY = re.compile(rf"\[({KEY})\]")
KEY_GROUP = re.compile(rf"\[({KEY}(?:\s*[,;]\s*{KEY})*)\]")
NUMBERED_ENTRY = re.compile(r"^[ \t]*\[([1-9]\d{0,2})\][ \t]+\S", re.MULTILINE)
NUMBER_GROUP = re.compile(r"\[([1-9]\d{0,2}(?:\s*[,;–—-]\s*[1-9]\d{0,2})*)\]")
INTERVAL = re.compile(
    r"(?:\b(?:interval|range|domain)(?:\s+of)?|[∈=])\s*$", re.IGNORECASE
)
RESULT_HEADING = re.compile(
    r"\b(?:results?|findings|case studies|case study|downstream)\b", re.IGNORECASE
)
FORMAL = re.compile(r"^(?:lemma|theorem|proposition|corollary|proof)\b", re.IGNORECASE)
EMPIRICAL = re.compile(
    r"\b(?:experiment\w*|empirical|evaluation|ablation\w*)\b", re.IGNORECASE
)
DOUBLE = re.compile(rf"\b({AUTHOR})\s+\(\1,?\s+{YEAR}(?:;[^()]*)?\)")
FIGURE = re.compile(r"\bFig(?:ure)?s?\.?\s*[A-Z]?\d+[a-z]?\b", re.IGNORECASE)
APP = re.compile(r"(?i:\bappendix\s+|\bapp\.\s*)(?:[A-Z]|\d+)(?:\.\d+)*\b")
MATH_RE = re.compile(
    r"(?i)\b(?:theorem|lemma|corollary|proof|theorems|lemmas|prove|proven|conjecture|assumptions?|proposition|suppose|denotes?|defined as|definition|recall that|le[t] [a-z]|eq\.|equations?|q\.e\.d|inequality|positive integer|if and only if)\b|[∥≠⊥≈⟨∈∃α-ω∀±≥≤><=∂∇√∑∏×∝⊆→∞⇒ΣΑ-Ω]"
)
BLACK = re.compile(
    r"(?i)\b(?:proof|theorem|lemma|proposition|corollary|assumption|theory|theoretical|mathematical|notation|formulation)\b"
)
NAMER = re.compile(
    r"^(?:(?:[A-Z][A-Za-z]+(?:-[A-Z][A-Za-z]+)?)[ ]+){1,5}\([A-Z][A-Za-z0-9-]*\)[,.:]?\s+|^(?:[A-Z][A-Z0-9_-]{1,}|[A-Z][a-z]+[A-Z][A-Za-z]*)\b[,.:]?\s+"
)
PREFIX = re.compile(
    r"(?i)^(?:(?:in (?:this|the|our) (?:paper|work|study|article|research)|to (?:address|overcome|solve|tackle) (?:this|these|the) (?:problems?|challenges?|issues?|limitations?)|to (?:this|that) end|here|in summary|specifically|however)(?:\s*[,.:]\s*|\s+))?(?:(?:(?:we|(?:the|this|our) (?:work|paper|study)) (?:here |first |also |further )?(?:propose|proposes|present|presents|describe|describes|introduce|introduces|develop|develops|provide|provides|study|explore|examine|investigate|design|show|demonstrate|evaluate|contribute|build)(?: an?| the| our)?)\s+)?"
)
OPEN_WORD = re.compile(r"\d+(?:[.,]\d+)*%?|[a-zA-Z]+(?:[-’'][a-zA-Z]+)*")
VERBS = r"(?:show|present|report|detail|describe|contain|include|explain|provide|give|offer|discuss|list|prove|establish|cover|illustrate|indicate|demonstrate|summari[sz]e|outline|unpack|give|hold|specify|compare|set|document|note|verify|record|contain|analy[sz]e|explore|compare|define|state|collect|highlight|quantify|confirm|examine|break|place|test|plot|contrast|display|trace|depict|repeat|revisit|extend|supply|add|reproduce|visuali[sz]e|include|elaborate)"
ENDING = (
    r"(?:(?:"
    + VERBS
    + r")s?|(?:verifie|supplie|specifie|quantifie|establishe|discusse)s)"
)
ACTIVE = re.compile(
    r"(?i)^\s+(?:(?:also|further|additionally|then|clearly|first|below|directly|here)\s+)*(?P<act>"
    + ENDING
    + r")\b"
)
LEFT = re.compile(
    r"(?i)(?:^|[.(;:,]|[,;:]\s*(?:and|but|yet|while|whereas)|\b(?:and|but|also|yet|while|whereas|then|although|though|as|since|because|however|instead|that|whether))\s*$"
)
PASSIVE = re.compile(
    r"(?i)(?P<phrase>\bas (?:(?:we have|can be|is|was|already|also|clearly|further|briefly|fully|previously|later|formally) )*(?P<v>provided|presented|reported|shown|summari[sz]ed|displayed|illustrated|described|listed|explained|discussed|given|seen|depicted|proven?|proved|noted|observed|defined|stated|established|detailed|demonstrated|specified|found|confirmed|verified|documented|outlined|examined) (?:in|by|from|on)(?: the)?)\s*$"
)
READER = re.compile(
    r"(?i)(?P<phrase>\b(?:(?:please )?(?:see|refer to|consult|cf\.?|look at|compare with)|(?:we )?refer (?:(?:the |interested )?readers?) to)(?: also)?(?: the| our)?)\s*$"
)
FOREIGN = re.compile(
    r"^\s+(?:of|in|from|by)\s+(?:[A-Z][a-zA-Z-]{1,}(?:\s+et al\.|\s*\(?20\d{2}|\s+(?:and|&))|\[\d|their\b|the (?:papers?|work|authors?|original)\b)"
)
OTHER = re.compile(
    r"(?i)\b(?:as well|such|regard(?:ed)?|known|denoted|referred to|viewed|defined|understood|see|used|described|treated|represented|expressed|called|serves?|acting|categorized)\s*$"
)
FOLLOW = re.compile(r"(?i)\b(?:the|our|its|their|a|these|those)\s*$")
NEXT = re.compile(
    r"(?i)^\s*(?:[:,.;]|(?:sections?|steps?|paragraphs?|results?|items?|components?|table|figure|example|arguments?|properties|three|two|four|five|[1-9])\b)"
)
COMPARISONS = {
    "follow": r"follow(?:ing|s|ed)?",
    "as_in": r"as in",
    "as_suggested": r"as (?:suggested|reported|described|proposed|done|used|explained|introduced|shown|presented|outlined|studied|defined|discussed|discovered|recommended|suggested|explored|analy[sz]ed|noted|demonstrated)(?: in| by)?",
    "according": r"according to",
    "align": r"(?:consistent|in line|aligned|in accordance|in agreement|in accord|compatible) with",
    "same": r"(?:the )?same (?:as|procedure|protocol|setup|settings?|hyperparameters?|evaluation|experiment|architecture|parameters?|way|manner|notation|training|models?|data ?sets?|metric)",
    "like": r"(?:un)?like|similar(?:ly)? to|inspired by|analogous to|akin to|identical to",
    "based": r"based on|built on|building (?:on|upon)|builds? on|adopt(?:ed)? from|borrow(?:ed)? from|adapt(?:ed)? from",
    "origin": r"(?:proposed|given|taken|obtained|derived|introduced|studied|defined|described|used|reported|suggested|shown|outlined|designed|presented|developed|recommended|published|released|suggested|provided|considered|discussed|established|explored|supported|adopted|inspired|created) (?:by|in|from)",
}
CUES = {
    k: re.compile(r"(?<![A-Za-z-])(?:" + v + r")\b", re.IGNORECASE)
    for k, v in COMPARISONS.items()
}


def words(text):
    return [w for w in WORD.findall(text.lower()) if len(w) > 1 or w in {"i", "a"}]


def location(p, fragment):
    """Map a unique printed span across line wraps. Keep the range on ambiguity."""
    start, end = p.page_start, p.page_end
    lines = getattr(p, "line_texts", [])
    pages = getattr(p, "line_pages", [])
    if start != end and lines and len(lines) == len(pages):

        def compact(s):
            return re.sub(r"[\s‐‑-]", "", normalize(s))

        text = "".join(compact(s) for s in lines)
        needle = compact(fragment)
        if needle and text.count(needle) == 1:
            index = [page for line, page in zip(lines, pages) for _ in compact(line)]
            i = text.index(needle)
            start, end = index[i], index[i + len(needle) - 1]
    return f"p.{start}" if start == end else f"pp.{start}–{end}"


def quote(text):
    return "**" + re.sub(r"([\\*`<>])", r"\\\1", normalize(text).strip()) + "**"


def profile(arcs, width=1000):
    """Fraction of contiguous windows containing each type, counting each start once."""
    n = len(arcs) - width + 1
    if n <= 0:
        return {}
    counts, last = Counter(), {}
    for i, key in enumerate(arcs):
        counts[key] += max(
            0, min(i + 1, n) - max(0, i - width + 1, last.get(key, -1) + 1)
        )
        last[key] = i
    return {key: count / n for key, count in sorted(counts.items())}


def arc_comparison(target, peers):
    """Weight each missing relation by its mean presence in peer windows."""
    totals = Counter()
    for peer in peers:
        totals.update(peer)

    def gap(row, weights):
        return 100 * (
            1 - sum(v * weights[k] for k, v in row.items()) / sum(weights.values())
        )

    absent = [k for k, _ in totals.most_common() if k not in target]
    names = [
        k.replace("~", " ").replace(">", " → ").replace("<", " ← ") for k in absent[:5]
    ]
    detail = "Mean peer coverage missing per 1,000 arcs (%) · Absent throughout (head, side, relation, dependent): "
    return (gap(target, totals), detail + (", ".join(names) or "none")), [
        gap(p, totals - Counter(p)) for p in peers
    ]


def lexical_have(t):
    if t.lower_ not in {"has", "have"} or t.pos_ != "VERB" or t.lemma_ != "have":
        return False
    following = next(
        (x for x in t.doc[t.i + 1 :] if x.tag_ not in {"RB", "RBR", "RBS"}), None
    )
    return (following is None or following.tag_ != "VBN") and any(
        x.dep_ in {"dobj", "obj", "pobj", "attr", "oprd"} for x in t.rights
    )


class Syntax:
    def __init__(self, source):
        self.source = source
        self.arcs = []
        self.have = self.total = 0
        self.run = []
        self.longest = []
        self.every = []

    def observe(self, row, doc, usable, clean):
        self.total += len(words(clean))
        for t in doc:
            h = t.head
            if t.dep_ in DEPS and h != t and usable(t.text) and usable(h.text):
                self.arcs.append(
                    h.pos_ + (">" if t.i > h.i else "<") + t.dep_ + "~" + t.pos_
                )
            self.have += lexical_have(t)
        self.subjects(doc, row["para"])

    def subjects(self, doc, index):
        for t in doc:
            h = t.head
            if (
                t.lower_ == "every"
                and t.dep_ in {"det", "predet", "quantmod"}
                and h.pos_ in {"NOUN", "PROPN"}
                and WORD.fullmatch(h.text)
                and h.dep_ in {"nsubj", "nsubjpass"}
            ):
                # Use whitespace boundaries so a token cut cannot split a compound.
                snippet = " ".join(doc[t.i :].text.split()[:12])
                page = location(self.source[index], snippet) if self.source else ""
                self.every.append(f"{page} {quote(snippet)}")

    def cadence(self, row, pure):
        if not pure or (
            self.run
            and (
                self.run[-1]["i"] + 1 != row["i"] or self.run[-1]["para"] != row["para"]
            )
        ):
            self.run = []
        if pure:
            self.run.append(row)
            if len(self.run) > len(self.longest):
                self.longest = self.run.copy()

    def description(self):
        n = len(self.longest)
        label = f"Longest pure NOUN → VERB run: {n} sentence" + ("" if n == 1 else "s")
        if n:
            first = self.longest[0]
            span = " ".join(r["s"] for r in self.longest)
            page = (
                location(self.source[first["para"]], span)
                if self.source
                else f"p.{first['p']}"
            )
            label += f" in {first['sec']} {page}"
        return label


def comparison(s):
    for name, rx in CUES.items():
        for m in rx.finditer(s):
            before, after = s[: m.start()], s[m.end() :]
            if name == "as_in" and OTHER.search(before):
                continue
            if name == "follow" and (
                re.search(r"\bas\s*$", before, re.IGNORECASE)
                or m[0].lower() == "following"
                and (FOLLOW.search(before) or NEXT.match(after))
            ):
                continue
            if re.match(
                r"\s*(?:the )?(?:fig(?:ure)?s?\.?|tables?|sections?|appendix)\s*[A-Z0-9]",
                after,
                re.IGNORECASE,
            ):
                continue
            return True
    return False


def app_phrase(s, m):
    left, right = s[: m.start()], s[m.end() :]
    if FOREIGN.search(right):
        return
    passive = PASSIVE.search(left)
    if passive:
        return s[passive.start() : m.end()]
    act = ACTIVE.match(right)
    if not act or READER.search(left):
        return
    if re.search(
        r"\b(?:in|of|by|to|from|on|for|see|using|at|near|and|with)(?: the| our)?\s*$",
        left,
        re.IGNORECASE,
    ) and not LEFT.search(left):
        return
    verb = act["act"].lower()
    if verb.endswith("s") and verb not in {"discuss", "contrast", "address"}:
        return s[m.start() : m.end() + act.end()]


def opening(abstract, intro):
    source = split_sentences(normalize(abstract))
    targets = [(p, s) for p in intro for s in split_sentences(normalize(p.text))[:1]]
    if not source or not targets:
        return {}
    vocab = {
        w.lower()
        for s in source + [s for _, s in targets]
        for w in OPEN_WORD.findall(s)
    }

    def encode(s):
        def join(m):
            word = m[1] + m[2]
            return (
                word
                if word.lower() in vocab
                and m[2].lower() not in {"and", "or", "nor", "but"}
                else m[0]
            )

        s = re.sub(r"\b([a-zA-Z]+)[‐‑-]\s+([a-zA-Z]+)\b", join, s)
        s = normalize(
            re.sub(r"\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)|\[[\d, –—-]+\]", "", s)
        )
        s = NAMER.sub("", PREFIX.sub("", s))
        return s, [
            (m[0].lower().replace("-", "").replace("’", "'"), m.end())
            for m in OPEN_WORD.finditer(s)
        ]

    best, detail = 0, "No shared opening"
    encoded = [(p, *encode(raw)) for p, raw in targets]
    for _, a in map(encode, source):
        for p, text, b in encoded:
            for count, ((x, _), (y, stop)) in enumerate(zip(a, b), 1):
                if x != y:
                    break
                if count > best:
                    span = text[:stop].strip()
                    best, detail = (
                        count,
                        f"Abstract and {p.section} {location(p, span)} · {quote(span)}",
                    )
    return {"chapter1.name_para_k": (best, detail)}


def grouped(paper):
    heads = {
        m[1]: h["title"]
        for h in paper.sections
        if h["zone"] == "main_core" and (m := re.match(r"^(\d+)\.?\s", h["title"]))
    }
    for i, p in enumerate(q for q in paper.paragraphs if q.zone == "main_core"):
        m = re.match(r"^(\d+)\b", p.section)
        title = heads.get(m[1], p.section) if m else p.section
        group = role(title) or role(p.section)
        if group != "Method" and re.search(
            r"\b(?:experiments?|evaluation|results?)\b", title, re.IGNORECASE
        ):
            group = "Experiments"
        elif re.search(r"\bmotivation\b", title, re.IGNORECASE):
            group = "Introduction"
        yield i, p, title, group


def citation_count(paper, text):
    """Count citation groups, validating numeric labels against the bibliography."""
    # The PDF parser groups alphanumeric labels with author-year papers.
    # Check the printed keys, even when several entries share a PDF block.
    count = 0
    if groups := KEY_GROUP.findall(text):
        labels = set(CITATION_KEY.findall(paper.ref_raw_text))
        count = sum(
            all(key.strip() in labels for key in re.split("[,;]", group))
            for group in groups
        )
    if paper.citation_style != "numbered":
        count += len(AUTHOR_YEAR.findall(text))
        if paper.ref_numbers:
            return count
    valid = paper.ref_numbers
    # Short bibliographies can lack both a numbered style and parsed labels.
    # Only trust consecutive entry headers, never infer a range from body text.
    if not valid and NUMBER_GROUP.search(text):
        numbers = [int(n) for n in NUMBERED_ENTRY.findall(paper.ref_raw_text)]
        if len(numbers) >= 2 and numbers == list(range(1, len(numbers) + 1)):
            valid = set(numbers)
    if not valid:
        return count
    for match in NUMBER_GROUP.finditer(text):
        if INTERVAL.search(text[: match.start()]):
            continue
        for part in re.split("[,;]", match[1]):
            ends = [int(x) for x in re.split("[–—-]", part)]
            if (
                len(ends) > 2
                or ends[0] > ends[-1]
                or not all(x in valid for x in range(ends[0], ends[-1] + 1))
            ):
                break
        else:
            count += 1
    return count


def evaluation_sections(paper):
    """Return only the headings whose prose is actually counted.

    A generic Results heading can introduce proofs. Exclude those sections
    unless the heading or its parent explicitly identifies an empirical study.
    """
    formal = {
        p.section
        for p in paper.paragraphs
        if p.zone == "main_core" and FORMAL.match(normalize(p.text))
    }
    titles = set()
    for _, p, parent, group in grouped(paper):
        if group != "Experiments":
            continue
        headings = parent + " " + p.section
        if not EMPIRICAL.search(headings) and (
            not RESULT_HEADING.search(headings)
            or BLACK.search(headings)
            or p.section in formal
        ):
            continue
        titles.add(p.section)
    return titles


def results_placement(paper):
    total = inside = 0
    seen = False
    titles = evaluation_sections(paper)
    for _, p, _, _ in grouped(paper):
        count = len(re.findall(r"\bresults?\b", normalize(p.text), re.IGNORECASE))
        total += count
        if p.section in titles:
            seen = True
            inside += count
    return (
        f"result(s) in extracted evaluation prose: {inside}, elsewhere: {total - inside}"
        if seen
        else f"result(s) in body: {total}, no evaluation prose identified"
    )


def body(paper, syntax):
    from .patterns import URL
    from .semantic_lint.model import nlp

    intro, apps, doubles, other = [], [], [], []
    modals, evaluation = Counter(), Counter()
    titles = evaluation_sections(paper)
    mentions, starts = Counter(), Counter()
    sentences = possible = eligible = comparisons = total = 0
    figures = initial = labels = 0
    for block in spot_blocks(paper):
        for m in DOUBLE.finditer(normalize(block.text)):
            doubles.append(f"{prefix(block)}{location(block, m[0])} {quote(m[0])}")
    for i, p, title, group in grouped(paper):
        if group == "Introduction":
            intro.append(p)
        text = normalize(p.text)
        if p.section in titles and words(text):
            evaluation[p.section] += citation_count(paper, text)
        for raw in split_sentences(p.text):
            s = URL.sub(" ", CITE.sub(" ", normalize(raw)))
            tokens = words(s)
            if not tokens:
                continue
            sentences += 1
            total += len(tokens)
            if "every" in tokens and (
                len(p.text.split()) < 12 or not 8 <= len(raw.split()) <= 60
            ):
                other.append((raw, i))
            modals.update(
                "can" if w == "cannot" else w
                for w in tokens
                if w in MODALS or w == "cannot"
            )
            possible += bool(POSSIBLE.search(s))
            if (
                group not in {"Introduction", "Related Work", "Conclusion"}
                and not BLACK.search(p.section)
                and not MATH_RE.search(s)
            ):
                eligible += 1
                comparisons += comparison(s)
            for m in FIGURE.finditer(s):
                figures += 1
                mentions[title] += 1
                if not WORD.search(s[: m.start()]):
                    initial += 1
                    starts[title] += 1
            for m in APP.finditer(s):
                labels += 1
                phrase = app_phrase(s, m)
                if phrase:
                    apps.append(f"{location(p, phrase)} {quote(phrase)}")
    for doc, i in nlp.pipe(other, as_tuples=True):
        syntax.subjects(doc, i)
    out = opening(paper.abstract_text, intro)
    out["call.double"] = (
        len(doubles),
        " · ".join(doubles) or "No adjacent repeats in extracted prose",
    )
    if syntax.total:
        out["port.cli_syn_hv"] = (
            1000 * syntax.have / syntax.total,
            f"{syntax.have} occurrences in {syntax.total} eligible words",
        )
    if total:
        out["joint.sub_subject_every"] = (
            1000 * len(syntax.every) / total,
            f"{len(syntax.every)} in {total} words · "
            + (" · ".join(syntax.every[:5]) or "No matches"),
        )
    if sentences:
        out["mark.body_possible"] = (
            100 * possible / sentences,
            f"{possible}/{sentences} body sentences",
        )
    # An external appendix mention alone does not establish that the PDF
    # contains a numbered appendix.
    numbered = any(
        h["zone"] == "appendix"
        and re.match(
            r"^(?:(?:Appendix|APPENDIX)\s+)?(?:[A-Z]|\d+)(?:\.\d+)*\b", h["title"]
        )
        for h in paper.sections
    )
    if labels and numbered:
        out["label.app_local"] = (
            len(apps),
            f"{labels} numbered appendix mentions · "
            + (" · ".join(apps) or "No reporting phrases"),
        )
    if modals:
        out["choice.Body.literal.mw"] = (
            (modals["may"] + modals["would"]) / sum(modals.values()),
            ", ".join(f"{k}={modals[k]}" for k in MODALS),
        )
    if eligible:
        out["compare.recovered_notheory_any"] = (
            100 * comparisons / eligible,
            f"{comparisons}/{eligible} eligible middle-section sentences",
        )
    if figures:
        out["capref.figure_all_initial"] = (
            initial / figures,
            f"{initial}/{figures} extracted figure mentions · "
            + ", ".join(f"{k} {starts[k]}/{n}" for k, n in mentions.items()),
        )
    if evaluation:
        out["cover.eval_absent"] = (
            int(not any(evaluation.values())),
            ", ".join(f"{k}: {v} citation matches" for k, v in evaluation.items()),
        )
    return out
