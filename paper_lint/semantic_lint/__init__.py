"""Default local language diagnostics."""

import json
import math
from collections import defaultdict
from pathlib import Path

from ..evidence import verb_summary
from ..diagnostics import TIGHT, band, distribution

WHY = {
    "spacy_inanim_trans_pct": "A non-person subject acting on an object can leave readers unsure who performed a step.",
    "spacy_verb_mattr50": "Repetition and frequent verb changes both affect whether readers recognize recurring operations.",
    "spacy_passive_pct": "Passive verbs can obscure who performs a step when the actor matters.",
}


def retrieval(paras):
    from .model import clean, key, nlp, phrases

    rows = []
    for sec, p, ss, _ in paras:
        for s in ss:
            rows.append(dict(i=len(rows), section=sec, page=p, quote=s))
    good = [r for r in rows if len(key(clean(r["quote"])).split()) >= 7]
    if not good:
        return {}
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
    return index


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

    from ..patterns import Prose

    paras = paragraphs(paper)
    prose = Prose(paras, paper)
    metrics, verbs = measure(paras, prose.observe)
    patterns, arcs = prose.extended(paper)
    examples = verb_evidence(verbs)
    summaries = verb_summary(verbs)
    index = retrieval(paras)
    rows = []
    for k, v in metrics.items():
        if v is None:
            continue
        dist = distribution(v, refs[k])
        status, criterion = band(v, dist, tight=k in TIGHT)
        rows.append(
            dict(
                key=k,
                value=v,
                reference=dist,
                percentile=dist["percentile"],
                tier="INFO" if status == "PASS" else "WARN",
                status=status,
                slice=scope,
                criterion=criterion,
                why=WHY[k],
                examples=examples[k],
                localization=summaries[k],
                evidence_scope="section_attribution",
            )
        )
    main_hits = caption_hits(paper, nlp, zones=("main_core",))
    appendix_hits = caption_hits(paper, nlp, zones=("appendix",))
    return dict(
        status="OK",
        comparisons=rows,
        patterns=patterns, arc_profile=arcs,
        missing=[k for k, v in metrics.items() if v is None],
        caption_hits=main_hits + appendix_hits,
        main_caption_stack_count=len(main_hits),
        retrieval_only=dict(shared_heads=index),
    )
