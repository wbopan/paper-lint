"""Local SciBERT diagnostics. Only imported on request."""

import hashlib
import re

import numpy as np
import spacy
import torch
from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

from ..writing_lint.stats import split_sentences

MODEL = "allenai/scibert_scivocab_uncased"
CONFIG = "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
WEIGHTS = "7455e7e122a25ed9e2ddb583f08e2de175bfcae7"
torch.set_num_threads(3)
nlp = spacy.load("en_core_web_sm")
tok = BertTokenizerFast.from_pretrained(
    MODEL,
    revision=CONFIG,
    local_files_only=True,
    do_lower_case=True,
    model_max_length=512,
)
model = BertForMaskedLM.from_pretrained(
    MODEL,
    revision=WEIGHTS,
    local_files_only=True,
    use_safetensors=True,
    config=BertConfig.from_pretrained(MODEL, revision=CONFIG, local_files_only=True),
).eval()


def paragraphs(paper):
    return [
        (q.section, q.page_start, split_sentences(q.text), q.text)
        for q in paper.paragraphs
        if q.zone == "main_core"
    ]


def selected_sentences(sentences):
    indices = range(len(sentences))
    if len(sentences) <= 400:
        return set(indices)
    return set(sorted(indices, key=lambda i: hashlib.sha256(sentences[i].encode()).digest())[:400])


@torch.inference_mode()
def measure(paras):
    S = []
    i = 0
    for pi, (sec, p, ss, t) in enumerate(paras):
        for s in ss:
            if len(t.split()) >= 12 and 8 <= len(s.split()) <= 60:
                S.append(dict(s=s, i=i, para=pi, sec=sec, p=p))
            i += 1
    chosen = selected_sentences([r["s"] for r in S])
    verbs = []
    rows = []
    for j, (r, doc) in enumerate(zip(S, nlp.pipe([s["s"] for s in S], batch_size=32))):
        candidates = []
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
            if j in chosen:
                candidates.append(v)
        if not candidates:
            continue
        enc = tok(r["s"], return_offsets_mapping=True)
        for v in candidates:
            if len(enc["input_ids"]) > 512:
                continue
            span = (v["off"], v["off"] + len(v["verb"]))
            if span not in enc["offset_mapping"]:
                continue
            loc = enc["offset_mapping"].index(span)
            ids = enc["input_ids"].copy()
            true = ids[loc]
            if tok.convert_ids_to_tokens(true) != v["verb"].lower():
                continue
            ids[loc] = tok.mask_token_id
            rows.append((ids, loc, true, v))
    rows.sort(key=lambda x: len(x[0]))
    for start in range(0, len(rows), 16):
        b = rows[start : start + 16]
        L = len(b[-1][0])
        x = torch.tensor([ids + [0] * (L - len(ids)) for ids, *_ in b])
        hidden = model.bert(input_ids=x, attention_mask=x.ne(0).long()).last_hidden_state
        logits = model.cls(hidden[torch.arange(len(b)), [a[1] for a in b]])
        lp = logits.log_softmax(-1)
        for row, (_, loc, true, v) in zip(lp, b):
            v["surp"] = -float(row[true])
    scored = sorted((x for x in verbs if "surp" in x), key=lambda x: -x["surp"])
    nouns = [x for x in verbs if x["inanim"]]
    scores = np.array([x["surp"] for x in scored])
    words = [x["lemma"] for x in verbs]
    n = min(50, len(words))

    def mean(values):
        return float(np.mean(values)) if len(values) else None

    metrics = dict(
        scibert_all_verb_surp_p90=float(np.percentile(scores, 90)) if len(scores) else None,
        scibert_all_verb_hi8_pct=mean(100 * (scores > 8)),
        scibert_inanim_verb_surp_mean=mean([x["surp"] for x in scored if x["inanim"]]),
        spacy_verb_mattr50=mean(
            [len(set(words[i : i + n])) / n for i in range(len(words) - n + 1)] if n else []
        ),
        spacy_inanim_trans_pct=mean([100 * x["trans"] for x in nouns]),
    )
    return metrics, verbs


def verb_evidence(metrics, verbs):
    """Select witnesses from each measurement's own population before truncation."""
    scored = sorted((v for v in verbs if "surp" in v), key=lambda v: -v["surp"])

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
    p90 = metrics["scibert_all_verb_surp_p90"]
    return {
        "scibert_all_verb_surp_p90": two(sorted(
            (v for v in scored if v["surp"] >= p90), key=lambda v: v["surp"])),
        "scibert_all_verb_hi8_pct": two(v for v in scored if v["surp"] > 8),
        "scibert_inanim_verb_surp_mean": two(v for v in scored if v["inanim"]),
        "spacy_verb_mattr50": variety,
        "spacy_inanim_trans_pct": two(v for v in verbs if v["inanim"] and v["trans"]),
    }


def clean(s):
    s = re.sub(r"\[[\d,; –-]+\]|\([^()]*\b(?:19|20)\d\d[a-z]?\b[^()]*\)", " ", s)
    return " ".join(s.split())


def key(s):
    return " ".join(re.findall("[a-z]+", s.lower()))


@torch.inference_mode()
def embed(texts):
    # non-overlapping chunks, token-weighted pool
    parts = [
        (i, t[j : j + 510])
        for i, t in enumerate(tok(texts, add_special_tokens=False)["input_ids"])
        for j in range(0, len(t), 510)
    ]
    parts.sort(key=lambda q: len(q[1]))
    vec = np.zeros((len(texts), 768), np.float32)
    while parts:
        n = 16 if len(parts[-1][1]) < 80 else 4
        batch = parts[-n:]
        del parts[-n:]
        ids = [[tok.cls_token_id] + a + [tok.sep_token_id] for i, a in batch]
        L = max(map(len, ids))
        x = torch.tensor([a + [0] * (L - len(a)) for a in ids])
        out = model.bert(input_ids=x, attention_mask=x.ne(0).long()).last_hidden_state
        for (i, a), row in zip(batch, out):
            vec[i] += row[1 : 1 + len(a)].sum(0).numpy()
    return vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-10)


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
