"""Local English dependency checks on every eligible sentence."""

import re

import numpy as np
import spacy

from ..writing_lint.stats import split_sentences

nlp = spacy.load("en_core_web_sm")


def paragraphs(paper):
    return [
        (q.section, q.page_start, split_sentences(q.text), q.text)
        for q in paper.paragraphs
        if q.zone == "main_core"
    ]


def measure(paras, observe=None):
    S = []
    i = 0
    for pi, (sec, p, ss, t) in enumerate(paras):
        for s in ss:
            if len(t.split()) >= 12 and 8 <= len(s.split()) <= 60:
                S.append(dict(s=s, i=i, para=pi, sec=sec, p=p))
            i += 1
    verbs = []
    for r, doc in zip(S, nlp.pipe([s["s"] for s in S], batch_size=32)):
        if observe is not None:
            observe(r, doc)
        for t in doc:
            if t.pos_ != "VERB" or t.lemma_.lower() in {"be", "do", "have"} or not t.is_alpha:
                continue
            sub = next((x for x in t.children if x.dep_ in {"nsubj", "nsubjpass"}), None)
            ina = sub is not None and sub.pos_ in {"NOUN", "PROPN"} and sub.ent_type_ != "PERSON"
            deps = {c.dep_ for c in t.children}
            v = dict(
                **r,
                off=t.idx,
                verb=t.text,
                lemma=t.lemma_.lower(),
                subject=sub.text if sub is not None else None,
                inanim=ina,
                trans=bool(deps & {"obj", "dobj"}),
                passive=bool(deps & {"nsubjpass", "auxpass"}),
            )
            verbs.append(v)
    nouns = [x for x in verbs if x["inanim"]]
    words = [x["lemma"] for x in verbs]
    n = min(50, len(words))

    def mean(values):
        return float(np.mean(values)) if len(values) else None

    metrics = dict(
        spacy_passive_pct=mean([100 * x["passive"] for x in verbs]),
        spacy_verb_mattr50=mean(
            [len(set(words[i : i + n])) / n for i in range(len(words) - n + 1)] if n else []
        ),
        spacy_inanim_trans_pct=mean([100 * x["trans"] for x in nouns]),
    )
    return metrics, verbs


def verb_evidence(verbs):
    """Select witnesses from each measurement's own population before truncation."""
    def two(items):
        found = {}
        for item in items:
            found.setdefault(item["s"], item)
            if len(found) == 2:
                break
        return list(found.values())

    # Show a repeated lemma within a MATTR window, or distinct verbs if none repeats.
    recent = {}
    variety = two(verbs)
    for i, v in enumerate(verbs):
        j = recent.get(v["lemma"])
        if j is not None and i - j < 50 and verbs[j]["s"] != v["s"]:
            variety = [verbs[j], v]
            break
        recent[v["lemma"]] = i
    return {
        "spacy_passive_pct": two(v for v in verbs if v["passive"]),
        "spacy_verb_mattr50": variety,
        "spacy_inanim_trans_pct": two(v for v in verbs if v["inanim"] and v["trans"]),
    }


def clean(s):
    s = re.sub(r"\[[\d,; –-]+\]|\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)", " ", s)
    return " ".join(s.split())


def key(s):
    return " ".join(re.findall("[a-z]+", s.lower()))


def phrases(doc):
    for c in doc.noun_chunks:
        if c.root.pos_ not in {"NOUN", "PROPN"}:
            continue
        start = c.start
        while start < c.end and doc[start].pos_ in {
            "DET",
            "PRON",
            "NUM",
            "PUNCT",
            "SPACE",
        }:
            start += 1
        for end in [c.end] + [
            p.right_edge.i + 1 for p in c.root.children if p.dep_ == "prep" and p.i == c.end
        ]:
            if end <= start or end - start > 10:
                continue
            s = doc[start:end].text.lower()
            if 2 <= len(key(s).split()) <= 7 and not re.search(r"[^A-Za-z -]", s):
                yield s, c.root.lemma_.lower()
