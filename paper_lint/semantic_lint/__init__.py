"""Optional local language diagnostics, independent of the publication gate."""

import json
import math
from collections import defaultdict
from pathlib import Path

from ..diagnostics import distribution

WHY = {
    "spacy_inanim_trans_pct": "A non-person subject acting on an object can leave readers unsure who performed a step.",
    "spacy_verb_mattr50": "Repetition and frequent verb changes both affect whether readers recognize recurring operations.",
    "scibert_inanim_verb_surp_mean": "An unfamiliar subject and verb pairing may obscure the technical relationship.",
    "scibert_all_verb_surp_p90": "A few unusual verbs can slow readers down at important steps.",
    "scibert_all_verb_hi8_pct": "Frequent unexpected verbs may make relationships harder to anticipate.",
}


def retrieval(paras):
    from .model import clean, embed, key, nlp, phrases

    rows = []
    for sec, p, ss, _ in paras:
        for s in ss:
            rows.append(dict(i=len(rows), section=sec, page=p, quote=s))
    good = [r for r in rows if len(key(clean(r["quote"])).split()) >= 7]
    if not good:
        return [], {}
    texts = [clean(r["quote"]) for r in good]
    groups = defaultdict(lambda: defaultdict(list))
    for r, doc in zip(good, nlp.pipe(texts, batch_size=32)):
        for phrase, head in sorted(set(phrases(doc))):
            if "et al" not in phrase:
                groups[head][phrase].append(dict(page=r["page"], section=r["section"], sentence=r["i"] + 1))
    index = {
        h: dict(forms)
        for h, forms in groups.items()
        if len(forms) > 1 and len({x["section"] for v in forms.values() for x in v}) > 1
    }
    vec = embed(texts)
    keys = list(map(key, texts))
    best = []
    for i, r in enumerate(good):
        scores = vec[:i] @ vec[i]
        for j in scores.argsort()[::-1]:
            if r["i"] - good[j]["i"] < 2 or keys[j] == keys[i]:
                continue
            if len(best) == 5 and scores[j] <= best[-1]["cosine"]:
                break
            best.append(dict(cosine=float(scores[j]), left=good[j], right=r))
            best.sort(key=lambda x: -x["cosine"])
            del best[5:]
    return best, index


def read_reference(scope, count):
    try:
        refs = json.loads((Path(__file__).parents[1] / "data/ref_semantic_stats.json").read_text())[scope]
        if refs.keys() != WHY.keys() or any(
            len(values) != count or sorted(values) != values or not all(map(math.isfinite, values))
            for values in refs.values()
        ):
            raise ValueError("missing or invalid measurements")
        return refs
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid semantic baseline for {scope}: {error}") from error


def run(paper, scope, refs):
    from .model import measure, paragraphs, nlp, verb_evidence
    from .captions import caption_hits

    paras = paragraphs(paper)
    metrics, verbs = measure(paras)
    examples = verb_evidence(metrics, verbs)
    pairs, index = retrieval(paras)
    rows = []
    for k, v in metrics.items():
        if v is None:
            continue
        dist = distribution(v, refs[k])
        tier = "INFO" if dist["p5"] <= v <= dist["p95"] else "WARN"
        rows.append(
            dict(
                key=k,
                value=v,
                reference=dist,
                percentile=dist["percentile"],
                tier=tier,
                slice=scope,
                criterion="Outside P5–P95, advisory only",
                why=WHY[k],
                examples=examples[k],
                localization="Main body",
            )
        )
    return dict(
        status="OK",
        comparisons=rows,
        missing=[k for k, v in metrics.items() if v is None],
        surprising=sorted((v for v in verbs if "surp" in v and v["subject"]),
                          key=lambda v: -v["surp"])[:10],
        caption_hits=caption_hits(paper, nlp),
        retrieval_only=dict(pairs=pairs, shared_heads=index),
    )
