"""Pure 2020–2023 corpus statistical language model & local chaining (zero hardcoded wordlists).

Implements two empirically validated, topic-resistant, zero-blacklist writing signals:
  1. `word_lm_h2` / `word_lm_sent_sd`: smoothed word-bigram cross-entropy (bits/token)
     estimated strictly from 2020–2023 Oral/Spotlight papers (strict LOO on reference papers).
     Also localizes the highest-surprisal sentences and unexpected transitions in Layer 2
     without any hardcoded AI cliché or verb blacklist.
  2. `echo_delta_pct`: local progressive content-word chaining — fraction of non-closed-class
     tokens reused from sentence t-1 minus reuse from sentence t-5 (percentage points).
"""
from __future__ import annotations

import collections
import gzip
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

CLOSED_CLASS_WORDS: frozenset[str] = frozenset({
    # Articles & determiners
    "a", "an", "the", "this", "these", "those", "each", "every", "both", "either",
    "neither", "all", "another", "any", "some", "such", "no",
    # Pronouns
    "he", "she", "it", "they", "him", "her", "them", "his", "its", "their", "hers",
    "theirs", "himself", "herself", "itself", "themselves",
    "i", "we", "you", "me", "us", "my", "our", "your", "mine", "ours", "yours",
    "myself", "ourselves", "yourself", "yourselves",
    # Auxiliaries & modals
    "am", "is", "are", "was", "were", "be", "being", "been",
    "have", "has", "had", "having", "do", "did", "does", "doing", "done",
    "can", "could", "shall", "should", "will", "would", "may", "might", "must",
    # Prepositions
    "in", "on", "at", "by", "for", "from", "of", "with", "into", "upon", "within",
    "without", "under", "over", "across", "between", "among", "through", "via",
    "about", "around", "beyond", "against", "along", "before", "after", "during",
    "per", "above", "below", "out", "off", "behind", "toward", "towards", "near",
    "throughout", "despite", "except", "beside", "inside", "outside", "until", "past",
    # Conjunctions, subordinators, wh-words, negation, infinitive
    "and", "but", "nor", "or", "yet", "so",
    "that", "if", "whether", "although", "though", "while", "whereas", "because",
    "since", "as", "than", "unless", "when", "once", "whenever", "wherever",
    "what", "which", "who", "whom", "whose", "how", "where", "why",
    "not", "to", "#",
})

_LM_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def tokenize_lm_sentence(sent_no_cites: str) -> list[str]:
    """Tokenize a citation-stripped sentence into lowercase words and '#' numeric placeholders."""
    raw = _LM_TOKEN_RE.findall(sent_no_cites.lower())
    if len(raw) < 5 or not any(tok[0].isalpha() for tok in raw):
        return []
    return ["#" if tok[0].isdigit() else tok for tok in raw]


def compute_echo_delta_pct(token_sents: list[list[str]]) -> float:
    """Compute local progressive chaining: content-word reuse(t-1) - reuse(t-5) in percentage points."""
    if len(token_sents) < 8:
        return float("nan")
    content = [[w for w in s if w not in CLOSED_CLASS_WORDS and len(w) >= 2] for s in token_sents]
    sets = [set(c) for c in content]
    deltas: list[int] = []
    for i in range(5, len(token_sents)):
        s_prev1 = sets[i - 1]
        s_prev5 = sets[i - 5]
        for w in content[i]:
            deltas.append((1 if w in s_prev1 else 0) - (1 if w in s_prev5 else 0))
    if not deltas:
        return float("nan")
    return round(float(np.mean(deltas)) * 100.0, 3)


def build_word_lm_data(doc_sents_list: list[list[list[str]]]) -> dict[str, Any]:
    """Build exact 2020–2023 bigram LM counts from reference document token-sentence lists.

    Vocabulary keeps all token types appearing in >=2 reference documents (plus '#' if >=2 docs);
    index 0 = <BOS>, index 1 = <UNK>, indices 2..V = sorted vocabulary tokens.
    """
    df: collections.Counter[str] = collections.Counter()
    for sents in doc_sents_list:
        seen = {w for s in sents for w in s}
        for w in seen:
            df[w] += 1
    vocab = sorted(w for w, c in df.items() if c >= 2)
    v2i = {w: idx + 2 for idx, w in enumerate(vocab)}

    uni = [0] * (len(vocab) + 2)
    prev_c = [0] * (len(vocab) + 2)
    bi: collections.Counter[tuple[int, int]] = collections.Counter()

    for sents in doc_sents_list:
        for s in sents:
            if not s:
                continue
            p = 0
            for tok in s:
                wi = v2i.get(tok, 1)
                uni[wi] += 1
                prev_c[p] += 1
                bi[(p, wi)] += 1
                p = wi

    return {
        "n_docs": len(doc_sents_list),
        "vocab": vocab,
        "v2i": v2i,
        "uni": uni,
        "prev_c": prev_c,
        "bi": dict(bi),
        "total_tokens": sum(uni[1:]),
    }


def save_word_lm(lm_data: dict[str, Any], path: Path) -> None:
    """Serialize exact 2020–2023 bigram LM into a compact (~530 KB) gzipped text table."""
    vocab: list[str] = lm_data["vocab"]
    uni: list[int] = lm_data["uni"]
    prev_c: list[int] = lm_data["prev_c"]
    bi: dict[tuple[int, int], int] = lm_data["bi"]

    lines = [
        f"v1\t{lm_data['n_docs']}",
        "\t".join(vocab),
        ",".join(str(x) for x in uni[1:]),
        ",".join(str(x) for x in prev_c),
    ]
    by_p: dict[int, list[str]] = collections.defaultdict(list)
    for (p, w), c in bi.items():
        if c > 0:
            by_p[p].append(f"{w}:{c}")
    for p in sorted(by_p):
        lines.append(f"{p}\t" + " ".join(by_p[p]))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress("\n".join(lines).encode(), mtime=0))


def load_word_lm(path: Path) -> dict[str, Any]:
    """Load compact gzipped 2020–2023 bigram LM (~15-30 ms)."""
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        lines = gz.read().splitlines()
    hdr = lines[0].split("\t")
    n_docs = int(hdr[1]) if len(hdr) > 1 else 0
    vocab = lines[1].split("\t") if lines[1] else []
    v2i = {w: idx + 2 for idx, w in enumerate(vocab)}
    uni = [0] + [int(x) for x in lines[2].split(",") if x]
    prev_c = [int(x) for x in lines[3].split(",") if x]
    bi: dict[tuple[int, int], int] = {}
    for ln in lines[4:]:
        if not ln:
            continue
        p_str, rest = ln.split("\t", 1)
        p = int(p_str)
        for item in rest.split(" "):
            w_str, c_str = item.split(":", 1)
            bi[(p, int(w_str))] = int(c_str)
    return {
        "n_docs": n_docs,
        "vocab": vocab,
        "v2i": v2i,
        "uni": uni,
        "prev_c": prev_c,
        "bi": bi,
        "total_tokens": sum(uni[1:]),
    }


def score_word_lm(
    sent_records: list[dict[str, Any]],
    lm_data: dict[str, Any],
    doc_df_ref: dict[str, int] | None = None,
    is_in_ref_corpus: bool = False,
    section_scores=None,
) -> dict[str, Any]:
    """Score smoothed word-bigram cross-entropy against the 2020–2023 corpus LM.

    sent_records: list of {"page": int, "section": str, "quote": str, "tokens": list[str]}.
    When is_in_ref_corpus=True, performs strict leave-one-out subtraction of this paper's
    own unigram, bigram, and DF=2 vocabulary counts so reference calibration is unbiased.
    """
    valid_recs = [r for r in sent_records if r.get("tokens")]
    if not valid_recs:
        return {
            "word_lm_h2": float("nan"),
            "word_lm_sent_sd": float("nan"),
            "top_surprising_sents": [],
        }

    v2i: dict[str, int] = lm_data["v2i"]
    uni: list[int] = lm_data["uni"]
    prev_c: list[int] = lm_data["prev_c"]
    bi: dict[tuple[int, int], int] = lm_data["bi"]

    # For strict LOO calibration on a corpus document, subtract its own counts and drop words with DF==2 -> <UNK>
    sub_uni: collections.Counter[int] = collections.Counter()
    sub_prev: collections.Counter[int] = collections.Counter()
    sub_bi: collections.Counter[tuple[int, int]] = collections.Counter()
    dropped_vocab_ids: set[int] = set()
    sub_total = 0

    if is_in_ref_corpus:
        doc_seen: set[str] = set()
        for r in valid_recs:
            p = 0
            for tok in r["tokens"]:
                doc_seen.add(tok)
                wi = v2i.get(tok, 1)
                sub_uni[wi] += 1
                sub_prev[p] += 1
                sub_bi[(p, wi)] += 1
                sub_total += 1
                p = wi
        if doc_df_ref:
            for tok in doc_seen:
                if doc_df_ref.get(tok, 0) <= 2 and tok in v2i:
                    dropped_vocab_ids.add(v2i[tok])

    vocab_size = (len(lm_data["vocab"]) - len(dropped_vocab_ids)) + 1  # known types + <UNK>
    total_toks = max(1, lm_data["total_tokens"] - sub_total)
    denom_uni = total_toks + 0.5 * vocab_size

    all_h: list[float] = []
    sent_means: list[float] = []
    sent_scored: list[dict[str, Any]] = []

    for r in valid_recs:
        toks = r["tokens"]
        p = 0
        prev_raw = "<BOS>"
        hs: list[float] = []
        odd_pairs: list[tuple[float, str]] = []
        for tok in toks:
            wi = v2i.get(tok, 1)
            if wi in dropped_vocab_ids:
                wi = 1
            if wi >= 2:
                # Score ONLY in-vocabulary 2020–2023 tokens (prevents both OOV gibberish <UNK> discounts
                # and unfair topic penalties on novel post-2022 system/benchmark names).
                u_cnt = max(0, uni[wi] - sub_uni.get(wi, 0))
                pu = (u_cnt + 0.5) / denom_uni
                if p == 1:
                    pb = pu
                else:
                    pc_cnt = max(0, prev_c[p] - sub_prev.get(p, 0))
                    b_cnt = max(0, bi.get((p, wi), 0) - sub_bi.get((p, wi), 0))
                    pb = (b_cnt + 10.0 * pu) / (pc_cnt + 10.0)
                h = -math.log2(max(pb, 1e-12))
                hs.append(h)
                all_h.append(h)
                if p > 1 and tok != "#" and prev_raw != "#" and h >= 13.5:
                    odd_pairs.append((h, f"{prev_raw} {tok}"))
            p = wi
            prev_raw = tok

        if hs:
            sm = float(np.mean(hs))
            sent_means.append(sm)
            if section_scores is not None:
                # Reuse token scores after whole-paper exclusion.
                section_scores.setdefault(r.get("section", ""), []).extend(hs)
            if len(toks) >= 8 and len(hs) >= 5:
                odd_pairs.sort(key=lambda x: -x[0])
                sent_scored.append({
                    "page": r.get("page", 0),
                    "section": r.get("section", ""),
                    "h2": round(sm, 2),
                    "odd_bigrams": [bg for _, bg in odd_pairs[:4]],
                    "quote": r.get("quote", "")[:180],
                })

    if not all_h:
        return {
            "word_lm_h2": float("nan"),
            "word_lm_sent_sd": float("nan"),
            "top_surprising_sents": [],
        }
    sent_scored.sort(key=lambda d: -d["h2"])
    return {
        "word_lm_h2": round(float(np.mean(all_h)), 4),
        "word_lm_sent_sd": round(float(np.std(sent_means)), 4) if sent_means else float("nan"),
        "top_surprising_sents": sent_scored[:10],
    }
