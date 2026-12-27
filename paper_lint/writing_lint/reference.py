"""Pre-2022 reference quantile comparison, LOO lexical/bigram rarity, and 9-family orthogonal scorecard."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .stats import METRIC_SPECS

# 9 orthogonal writing-quality families (eliminates Spearman |r|>0.85 double-counting in pass gate)
ORTHOGONAL_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "breathing_room",
        "name": "Natural Language Breathing Room",
        "metrics": ["func_word_alpha_pct", "para_func_word_p10", "sec_func_word_min", "aux_modal_alpha_pct", "mean_alpha_word_len"],
        "fix_hint": "Restore natural English prose connective skeleton (articles, auxiliaries, prepositions) across EVERY section instead of telegraphic noun-phrase stacks.",
    },
    {
        "id": "number_load",
        "name": "Number Load & Scoreboard Density",
        "metrics": ["body_nums_per_100w", "sec_num_density_max", "abstract_nums_per_100w", "scoreboard_per_1000w", "decimal_num_pct", "table_num_echo_pct"],
        "fix_hint": "Keep exact digits in tables; narrate trends and relative magnitudes in prose (e.g., 'As shown in Table 1, ...') instead of inline scoreboards.",
    },
    {
        "id": "concept_friction",
        "name": "Concept Load & Implicit Jargon",
        "metrics": ["sent_concepts_mean", "unseen_bigram_per_1000w", "paren_char_share_pct", "mono_char_pct", "hyphen_compound_per_1000w"],
        "fix_hint": "Unpack dense multi-concept sentences and unfamiliar 2-word compound phrases into plain words; keep code identifiers out of main prose.",
    },
    {
        "id": "defensive_stat_clutter",
        "name": "Main-Body Defensive & Statistical Clutter",
        "metrics": ["defensive_sent_pct", "stat_clutter_per_1000w"],
        "fix_hint": "Move bootstrap CIs, P10/P50/P90/p-values, robustness checks, and preemptive caveats to the Appendix (where long detailed tables are welcome).",
    },
    {
        "id": "figure_table_restraint",
        "name": "Figure & Table Restraint (Main Body)",
        "metrics": ["caption_words_mean", "caption_nums_per_cap", "fig_words_mean", "fig_nums_mean", "fig_dot_abbr_mean", "table_metric_dims_mean", "table_hdr_dot_abbr_pct", "tab_cell_words_mean"],
        "fix_hint": "Keep one main takeaway per figure/table, shorten captions, expand truncated dot-abbreviations (e.g. 'Abst.', 'Manuf.'), and avoid prose-heavy table cells.",
    },
    {
        "id": "rhythm_focus",
        "name": "Sentence Rhythm, Tails & Paragraph Focus",
        "metrics": ["short_sent_frac", "long_sent_frac", "sent_tail_tackon_pct", "para_metric_dims_mean", "commas_per_sent", "para_open_2num_pct", "hotspot_sent_pct"],
        "fix_hint": "Avoid fragmented <10w choppiness or overstuffed >35w sentences and trailing tack-ons; start paragraphs with the main claim rather than raw numbers; keep one dimension per paragraph.",
    },
    {
        "id": "lexical_voice",
        "name": "Lexical Naturalness, Compressibility & Author Voice",
        "metrics": ["vocab_surprisal_loo", "corpus_rare_verb_adj_per_1000w", "figurative_verb_per_1000w", "prose_zlib_2k", "causal_per_1000w", "signpost_per_1000w"],
        "fix_hint": "Use plain abstract technical verbs ('show, improve, reduce, transfer') and natural lexical repetition instead of vivid imagery and nonstop novel phrasing; connect claims with explicit causal reasoning and reader signposts.",
    },
    {
        "id": "syntactic_cadence",
        "name": "Syntactic Naturalness, Grounding & Anaphora",
        "metrics": ["comma_pivot_pct", "spatial_prep_pct", "pronoun_opener_pct", "bare_opener_pct", "gerund_opener_pct", "copula_sent_pct", "infinitive_to_per_1000w", "end_appendix_pct", "indef_article_share_pct", "coord_sent_pct", "nodet_sent_pct"],
        "fix_hint": "Keep referring back to established objects with 'the/this/it' instead of re-introducing fresh 'a/an' or determiner-free abstract clauses; reduce ', while/whereas/yet' pivots and multi-clause 'and/or/but' chaining; use plain prepositions and simple 'is/are' clauses.",
    },
    {
        "id": "citation_lineage",
        "name": "Citation Depth, Spread & Scholarly Lineage",
        "metrics": ["total_references", "cite_groups_per_1000w", "zero_cite_section_frac", "ref_classic_5yr_pct", "narrative_cite_pct", "rw_cite_share_pct", "cite_top_sec_share_pct", "cite_recite3_pct", "cite_unique_ratio_pct"],
        "fix_hint": "Ground claims in foundational (>=5 yr) literature across Intro/Method/Eval instead of quarantining citations in Related Work; cite distinct works across your bibliography and re-engage core anchor works with narrative \\citet{} discussions.",
    },
]

_NOUN_FALSE_VERB_BLACKLIST = {
    "gate", "gates", "string", "strings", "ring", "rings", "thing", "things", "king", "wing",
    "state", "states", "rate", "rates", "date", "dates", "plate", "slate", "crate", "mate",
    "climate", "template", "substrate", "candidate", "certificate", "predicate", "coordinate",
    "estimate", "aggregate", "delegate", "surrogate", "attribute", "minute", "compute",
    "housing", "routing", "setting", "meeting", "listing", "heading", "warning", "padding",
    "timing", "scaling", "training", "testing", "scoring", "grading", "building", "coding",
    "parsing", "logging", "caching", "ranking", "loading", "editing", "writing", "reading",
    "finding", "binding", "mapping", "opening", "closing", "meaning", "feeling", "ceiling",
}


def compute_corpus_lexical_rarity(
    word_counts: dict[str, int],
    n_main_words: int,
    ref_vocab: dict[str, Any],
    is_in_ref_corpus: bool = False,
) -> dict[str, Any]:
    """Compute empirical out-of-genre vocabulary metrics against pre-2022 Oral/Spotlight DF table."""
    n_docs = max(1, ref_vocab.get("n_docs", 1) - (1 if is_in_ref_corpus else 0))
    df_map: dict[str, int] = ref_vocab.get("df", {})
    verb_adj_re = re.compile(
        r"(?:ed|ing|ly|ize|izes|ized|izing|ise|ises|ised|ify|ifies|ified|ated|ating|ates|ful|less|ous|ive)$"
    )

    rare_toks = 0
    total_toks = max(1, sum(word_counts.values()))
    unseen_types = 0
    rare_verb_like_toks = 0
    surprisal_sum = 0.0
    flagged = []

    for w, cnt in word_counts.items():
        raw_df = df_map.get(w, 0)
        adj_df = max(0, raw_df - (1 if is_in_ref_corpus and raw_df > 0 else 0))
        df_frac = adj_df / n_docs
        surprisal_sum += cnt * (-math.log((adj_df + 0.5) / (n_docs + 1.0)))
        if df_frac < 0.05:
            rare_toks += cnt
            if len(w) >= 5 and w not in _NOUN_FALSE_VERB_BLACKLIST and verb_adj_re.search(w):
                rare_verb_like_toks += cnt
                flagged.append((w, cnt, adj_df, round(df_frac * 100, 1)))
        if df_frac <= 0.02:
            unseen_types += 1

    flagged.sort(key=lambda x: (-x[1], x[2], x[0]))
    return {
        "corpus_rare_word_pct": round(rare_toks / total_toks * 100, 2),
        "corpus_rare_verb_adj_per_1000w": round(rare_verb_like_toks / max(1, n_main_words) * 1000, 2),
        "corpus_unseen_types_per_1000w": round(unseen_types / max(1, n_main_words) * 1000, 2),
        "vocab_surprisal_loo": round(surprisal_sum / total_toks, 3),
        "top_rare_verb_adj_words": [
            {"word": w, "count": cnt, "pre2022_df": df, "pre2022_df_pct": pct}
            for (w, cnt, df, pct) in flagged[:25]
        ],
    }


def compute_bigram_novelty(
    bigram_counts: dict[str, int],
    n_main_words: int,
    ref_bigrams: dict[str, Any],
    is_in_ref_corpus: bool = False,
) -> dict[str, Any]:
    """Measure implicit novel 2-word compound concepts (DF==0 in pre-2022 corpus, e.g. 'staged attack').

    Uses strict leave-one-out subtraction when scoring papers inside the pre-2022 corpus.
    """
    df_map: dict[str, int] = ref_bigrams.get("df", {})
    unseen_occ = 0
    unseen_rep: list[tuple[str, int]] = []
    for bg, cnt in bigram_counts.items():
        raw_df = df_map.get(bg, 0)
        adj_df = max(0, raw_df - (1 if is_in_ref_corpus and raw_df > 0 else 0))
        if adj_df <= 0:
            unseen_occ += cnt
            if cnt >= 2:
                unseen_rep.append((bg, cnt))
    unseen_rep.sort(key=lambda x: (-x[1], x[0]))
    mw = max(1, n_main_words)
    return {
        "unseen_bigram_per_1000w": round(unseen_occ / mw * 1000.0, 2),
        "unseen_rep_bigram_per_1000w": round(len(unseen_rep) / mw * 1000.0, 2),
        "top_unseen_bigrams": [{"phrase": bg, "count": cnt} for bg, cnt in unseen_rep[:20]],
    }


def compare_against_reference(
    paper_metrics: dict[str, Any],
    ref_stats: dict[str, Any],
    group_key: str = "all",
) -> list[dict[str, Any]]:
    """Score each metric against pre-2022 reference quantiles (p10/p25/p50/p75/p90)."""
    dist_map = ref_stats.get(group_key, ref_stats.get("all", {}))
    rows = []
    for key, group, label, direction in METRIC_SPECS:
        val = paper_metrics.get(key)
        ref = dist_map.get(key)
        if val is None or (isinstance(val, float) and math.isnan(val)) or not ref:
            continue
        vals_sorted = ref.get("sorted_values")
        if vals_sorted:
            arr = np.array(vals_sorted, dtype=float)
            pct = float((arr < val).mean() * 100.0 + 0.5 * (arr == val).mean() * 100.0)
        else:
            pct = float("nan")
        p10, p25, p50, p75, p90 = ref["p10"], ref["p25"], ref["p50"], ref["p75"], ref["p90"]
        status = "PASS"
        if direction == "high_bad":
            if val > p90:
                status = "FAIL"
            elif val > p75:
                status = "WARN"
        elif direction == "low_bad":
            if val < p10:
                status = "FAIL"
            elif val < p25:
                status = "WARN"
        elif direction == "both":
            if val < p10 or val > p90:
                status = "WARN"
        rows.append({
            "key": key,
            "group": group,
            "label": label,
            "direction": direction,
            "value": round(float(val), 3),
            "ref_n": int(ref.get("n", 0)),
            "p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90,
            "percentile": round(pct, 1),
            "status": status,
        })
    return rows


def evaluate_orthogonal_families(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate correlated Layer 3 metrics into 8 orthogonal writing-quality families.

    A family is marked:
      - FAIL if >=2 metrics in the family fail (or >=1 extreme outlier at P>=97 / P<=3 and >=50% of family fails)
      - WARN if >=1 metric fails or >=50% warn
      - PASS otherwise
    """
    by_key = {c["key"]: c for c in comparisons}
    families_out = []
    n_fail = 0
    n_warn = 0
    for fam in ORTHOGONAL_FAMILIES:
        present = [by_key[k] for k in fam["metrics"] if k in by_key]
        if not present:
            families_out.append({
                "id": fam["id"], "name": fam["name"], "status": "NA",
                "n_present": 0, "n_fail": 0, "n_warn": 0, "failing": [], "fix_hint": fam["fix_hint"],
            })
            continue
        fails = [c for c in present if c["status"] == "FAIL"]
        warns = [c for c in present if c["status"] == "WARN"]
        extreme_fails = [
            c for c in fails
            if (c["direction"] == "high_bad" and c["percentile"] >= 97.0)
            or (c["direction"] == "low_bad" and c["percentile"] <= 3.0)
        ]
        # Family fails when multiple orthogonal signals in that family break P10/P90,
        # OR for 2-metric families when at least 1 is an extreme P>=97 / P<=3 outlier.
        if len(fails) >= 2 or (len(present) <= 2 and len(extreme_fails) >= 1):
            st = "FAIL"
            n_fail += 1
        elif len(fails) >= 1 or (len(warns) >= max(2, math.ceil(len(present) * 0.5))):
            st = "WARN"
            n_warn += 1
        else:
            st = "PASS"
        families_out.append({
            "id": fam["id"],
            "name": fam["name"],
            "status": st,
            "n_present": len(present),
            "n_fail": len(fails),
            "n_warn": len(warns),
            "failing": [
                {
                    "key": c["key"], "label": c["label"], "value": c["value"],
                    "p10": c["p10"], "p50": c["p50"], "p90": c["p90"], "percentile": c["percentile"],
                }
                for c in sorted(fails, key=lambda x: abs(x["percentile"] - 50), reverse=True)
            ],
            "fix_hint": fam["fix_hint"],
        })
    return {
        "n_families_fail": n_fail,
        "n_families_warn": n_warn,
        "n_families_total": len(ORTHOGONAL_FAMILIES),
        "families": families_out,
    }
