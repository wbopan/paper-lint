"""2020–2023 distributional fidelity, LOO lexical/bigram stats, and 8-family orthogonal scorecard.

Zero hardcoded open-class AI wordlists and zero subjective directional stereotypes:
  - Interior distributions use both tails except for upper-only density and friction measurements:
      EXTREME: <= P2 or >= P98 (or outside 2020–2023 [min, max]) — top spotlight
      FAIL:    < P5 or > P95 (5% low + 5% high = 10% tail)      — counts toward family gate
      WARN:    P5..P10 or P90..P95                              — explicitly surfaced for polishing
  - Zero-inflated boundary distributions (2020–2023 P10 == 0, where 0 is the normal mode):
      EXTREME: >= P98 (or > 2020–2023 max)
      FAIL:    > P90 (10% upper tail)
      WARN:    > P75 (and > 0)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from ..corpus import VENUES
from ..diagnostics import writing_reason
from .stats import METRIC_SPECS
from .word_lm import load_word_lm, score_word_lm

# Low counts of these signals do not warrant adding complexity to a paper.
UPPER_ONLY = {
    "unexplained_acronym_rate", "modifier_stack_per_1000w", "scoreboard_per_1000w",
    "sent_num_max", "triadic_list_per_1000w", "contrastive_frame_per_1000w",
    "without_sent_pct", "because_open_pct", "unseen_bigram_per_1000w",
    "unseen_rep_bigram_per_1000w", "vocab_surprisal_loo", "word_lm_sent_sd", "sent_concepts_mean",
}


# 8 orthogonal, zero-blacklist writing-quality families (no collinear duplicates within a family)
ORTHOGONAL_FAMILIES: list[dict[str, Any]] = [
    {
        "id": "breathing_room",
        "name": "Natural Language Breathing Room",
        "metrics": ["func_word_alpha_pct", "para_func_word_p10", "sec_func_word_min", "aux_modal_alpha_pct", "mean_alpha_word_len"],
        "fix_hint": "Match 2020–2023 prose connective skeleton (articles, auxiliaries, prepositions, word length) across every section instead of telegraphic noun stacks or padded fluff.",
    },
    {
        "id": "number_load",
        "name": "Number Load, Scoreboards & Statistical Clutter",
        "metrics": ["body_nums_per_100w", "sec_num_density_max", "abstract_nums_per_100w", "scoreboard_per_1000w", "decimal_num_pct", "table_num_echo_pct", "stat_clutter_per_1000w", "spelled_frac_per_1000w"],
        "fix_hint": "Keep exact digits and CI/P90/p-value audits in tables or the Appendix; narrate clear trends in main prose without inline scoreboards or awkward spelled-out fractions ('three fifths').",
    },
    {
        "id": "concept_friction",
        "name": "Concept Load, Parentheticals & Code Primitives",
        "metrics": ["sent_concepts_mean", "unseen_bigram_per_1000w", "paren_char_share_pct", "mono_char_pct", "hyphen_compound_per_1000w", "tfidf_core_hapax_pct"],
        "fix_hint": "Keep concept load, novel 2-word compounds, parentheticals, and naming consistency within the 2020–2023 distribution; keep code identifiers out of main prose.",
    },
    {
        "id": "figure_table_restraint",
        "name": "Figure & Table Restraint (Main Body)",
        "metrics": ["caption_words_mean", "caption_nums_per_cap", "fig_words_mean", "fig_nums_mean", "fig_dot_abbr_mean", "table_hdr_dot_abbr_pct", "tab_cell_words_mean"],
        "fix_hint": "Keep one main takeaway per figure/table, descriptive concise captions, plain full header labels (no truncated 'Fin.'/'Tok.' abbreviations), and compact table cells.",
    },
    {
        "id": "rhythm_coherence",
        "name": "Sentence Rhythm, Tails & Local Chaining",
        "metrics": ["short_sent_frac", "long_sent_frac", "sent_len_std", "para_words_std", "sent_tail_tackon_pct", "para_local_coherence", "echo_delta_pct", "commas_per_sent"],
        "fix_hint": "Preserve natural sentence- and paragraph-length variety (avoid over-flattening every sentence to ~18w); chain consecutive sentences locally (t-1 echo > t-5 echo) instead of jumping across topics.",
    },
    {
        "id": "lexical_lm",
        "name": "2020–2023 Language Model & Compressibility",
        "metrics": ["word_lm_h2", "word_lm_sent_sd", "prose_zlib_2k", "mattr_100", "triadic_list_per_1000w"],
        "fix_hint": "Prefer plain, natural scientific wording and consistent term reuse aligned with 2020–2023 papers (check the high-surprisal sentences in Layer 2) instead of novel figurative phrasing or nonstop 'X, Y, and Z' triads.",
    },
    {
        "id": "syntactic_cadence",
        "name": "Closed-Class Syntax, Grounding & Discourse",
        "metrics": [
            "because_open_pct", "without_sent_pct", "latin_abbr_sent_pct", "vague_quant_per_1000w",
            "comma_pivot_pct", "spatial_prep_pct", "pronoun_opener_pct", "copula_sent_pct",
            "indef_article_share_pct", "coord_sent_pct", "end_appendix_pct",
        ],
        "fix_hint": "Align closed-class grammar with 2020–2023 papers: refer back to established objects ('the/this/it'), avoid repetitive 'Because...' openers and 'without ...' qualifiers, keep natural scholarly markers ('e.g./i.e./several'), and vary clause connectives.",
    },
    {
        "id": "citation_lineage",
        "name": "Citation Depth, Spread & Scholarly Lineage",
        "metrics": ["total_references", "cite_groups_per_1000w", "zero_cite_section_frac", "ref_classic_5yr_pct", "narrative_cite_pct", "rw_cite_share_pct", "cite_top_sec_share_pct", "cite_recite3_pct"],
        "fix_hint": "Ground claims in foundational (>=5 yr) literature across Intro/Method/Eval instead of quarantining citations in Related Work; re-engage core anchor papers with narrative citations.",
    },
]


def compute_corpus_lexical_rarity(
    word_counts: dict[str, int],
    n_main_words: int,
    ref_vocab: dict[str, Any],
    is_in_ref_corpus: bool = False,
) -> dict[str, Any]:
    """Compute pure empirical out-of-genre vocabulary surprisal against 2020–2023 Oral/Spotlight DF table."""
    n_docs = max(1, ref_vocab.get("n_docs", 1) - (1 if is_in_ref_corpus else 0))
    df_map: dict[str, int] = ref_vocab.get("df", {})

    rare_toks = 0
    total_toks = max(1, sum(word_counts.values()))
    unseen_types = 0
    surprisal_sum = 0.0

    for w, cnt in word_counts.items():
        raw_df = df_map.get(w, 0)
        adj_df = max(0, raw_df - (1 if is_in_ref_corpus and raw_df > 0 else 0))
        df_frac = adj_df / n_docs
        surprisal_sum += cnt * (-math.log((adj_df + 0.5) / (n_docs + 1.0)))
        if df_frac < 0.05:
            rare_toks += cnt
        if df_frac <= 0.02:
            unseen_types += 1

    return {
        "corpus_rare_word_pct": round(rare_toks / total_toks * 100, 2),
        "corpus_unseen_types_per_1000w": round(unseen_types / max(1, n_main_words) * 1000, 2),
        "vocab_surprisal_loo": round(surprisal_sum / total_toks, 3),
    }


def compute_bigram_novelty(
    bigram_counts: dict[str, int],
    n_main_words: int,
    ref_bigrams: dict[str, Any],
    is_in_ref_corpus: bool = False,
) -> dict[str, Any]:
    """Measure implicit novel 2-word compound concepts (DF==0 in 2020–2023 corpus, e.g. 'staged attack').

    Uses strict leave-one-out subtraction when scoring papers inside the 2020–2023 corpus.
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


def compute_core_term_variants(
    core_noun_mod_counts: dict[str, dict[str, int]],
    core_noun_tf: dict[str, int],
    ref_vocab: dict[str, Any],
    is_in_ref_corpus: bool = False,
) -> dict[str, Any]:
    """Identify paper-specific TF-IDF core nouns that cycle through many pre-modifiers (zero-wordlist)."""
    n_docs = max(1, ref_vocab.get("n_docs", 1) - (1 if is_in_ref_corpus else 0))
    df_map: dict[str, int] = ref_vocab.get("df", {})
    scored: list[tuple[float, str, dict[str, int]]] = []
    for head, mods in core_noun_mod_counts.items():
        tot_mod = sum(mods.values())
        if tot_mod < 4:
            continue
        raw_df = df_map.get(head, 0)
        adj_df = max(0, raw_df - (1 if is_in_ref_corpus and raw_df > 0 else 0))
        if (adj_df / n_docs) >= 0.50:
            continue
        idf = math.log((n_docs + 1.0) / (adj_df + 1.0))
        tf = core_noun_tf.get(head, tot_mod)
        scored.append((tf * idf, head, mods))
    scored.sort(key=lambda x: -x[0])
    top_core = scored[:8]
    if not top_core:
        return {"tfidf_core_hapax_pct": float("nan"), "core_term_variants": []}

    tot_occ = sum(sum(m.values()) for _, _, m in top_core)
    tot_hapax = sum(1 for _, _, m in top_core for v in m.values() if v == 1)
    hapax_pct = round(tot_hapax / max(1, tot_occ) * 100.0, 2)

    variants = []
    for _, head, mods in top_core:
        if len(mods) >= 4:
            top_m = sorted(mods.items(), key=lambda x: (-x[1], x[0]))[:7]
            variants.append({
                "head": head,
                "total_modified": sum(mods.values()),
                "unique_modifiers": len(mods),
                "variants": [f"{m} {head} ({c}x)" for m, c in top_m],
            })
    return {
        "tfidf_core_hapax_pct": hapax_pct,
        "core_term_variants": variants[:8],
    }


MIN_REFERENCE_PAPERS = 20
BASELINE_FILES = ("ref_vocab.json", "ref_bigrams.json.gz", "ref_word_lm.txt.gz", "ref_stats.json")


SLICES = tuple(VENUES)


def validate_generation(directory, stats, lm):
    meta = stats["meta"]
    required = {r[0] for r in METRIC_SPECS}
    for family in ORTHOGONAL_FAMILIES:
        required.update(family["metrics"])
    for name in SLICES:
        group = stats[name]
        if not required.intersection(group):
            raise ValueError(f"No comparable writing metrics for {name}")
        if required - group.keys():
            raise ValueError(f"Incomplete {name} metrics")
        for key in required:
            row = group[key]
            values = row["sorted_values"]
            bounds = [
                row[k] for k in ("min", "p2", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p98", "max")
            ]
            if (
                not 5 <= len(values) == row["n"] <= meta["slice_counts"][name]
                or sorted(values) != values
                or sorted(bounds) != bounds
                or not all(math.isfinite(x) for x in values + bounds)
            ):
                raise ValueError(f"Invalid distribution for {name}/{key}")
    gate = meta["orthogonal_gate_calibration"]
    cap = gate["max_extreme_outliers"]
    if (type(cap) is not int or not 0 <= cap <= 9
            or gate["joint_pass_count"] != gate["joint_pass_by_cap"][str(cap)]
            or gate["joint_pass_rate_pct"] != round(100 * (gate["joint_pass_count"] / gate["n_papers"]), 2)):
        raise ValueError("Inconsistent joint gate calibration")
    if meta["schema"] != "1.3.0":
        raise ValueError("Unsupported baseline schema")
    for name in BASELINE_FILES:
        if name != "ref_stats.json" and meta["files"][name] != pdf_digest(directory / name):
            raise ValueError(f"Checksum mismatch for {name}")
    unsigned = {**stats, "meta": {k: v for k, v in meta.items() if k != "sha256_prefix"}}
    payload = json.dumps(unsigned, indent=2, ensure_ascii=False).encode()
    if hashlib.sha256(payload).hexdigest()[:12] != meta["sha256_prefix"]:
        raise ValueError("Statistics checksum mismatch")
    if [len(lm["bi"]), lm["total_tokens"]] != meta["lm_counts"]:
        raise ValueError("Invalid LM counts")
    left = [0] * len(lm["uni"])
    right = left.copy()
    for (a, b), count in lm["bi"].items():
        if min(a, b, count - 1) < 0:
            raise ValueError("Invalid LM transition")
        left[a] += count
        right[b] += count
    if left != lm["prev_c"] or right != lm["uni"]:
        raise ValueError("Inconsistent LM marginals")


def load_baseline(directory: Path):
    """Read one complete writing baseline. Small venue slices are allowed."""
    missing = [name for name in BASELINE_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError("Missing 2020–2023 baseline files: " + ", ".join(missing))
    try:
        generation = directory.stat()
        stats = json.loads((directory / "ref_stats.json").read_text(encoding="utf-8"))
        vocab = json.loads((directory / "ref_vocab.json").read_text(encoding="utf-8"))
        with gzip.open(directory / "ref_bigrams.json.gz", "rt", encoding="utf-8") as gz:
            bigrams = json.load(gz)
        lm = load_word_lm(directory / "ref_word_lm.txt.gz")
        validate_generation(directory, stats, lm)
        if directory.stat().st_ino != generation.st_ino:
            raise ValueError("Reference data changed during reading. Retry the comparison.")
        meta = stats["meta"]
        n = meta["parsed_valid"]
        if n < MIN_REFERENCE_PAPERS:
            raise ValueError(f"Only {n} reference papers, need at least {MIN_REFERENCE_PAPERS}")
        counts = (meta["slice_counts"]["all"], meta["orthogonal_gate_calibration"]["n_papers"],
                  vocab["n_docs"], len(vocab["pdf_sha256"]), bigrams["n_docs"], lm["n_docs"])
        if any(count != n for count in counts):
            raise ValueError(f"Inconsistent baseline counts: expected {n}, got {counts}")
        if (not stats["all"] or not vocab["df"] or not bigrams["df"] or not lm["bi"]
                or not lm["vocab"] or vocab["lm_token_df"].keys() != lm["v2i"].keys()
                or len(lm["uni"]) != len(lm["vocab"]) + 2 or len(lm["prev_c"]) != len(lm["uni"])
                or len(vocab["df"]) != vocab["n_unique_words"]
                or len(bigrams["df"]) != bigrams["n_unique_bigrams"]):
            raise ValueError("Empty or incomplete reference distributions")
    except (OSError, EOFError, ValueError, ArithmeticError, KeyError, TypeError, IndexError, AttributeError, zlib.error) as exc:
        raise ValueError(f"Invalid writing baseline: {exc}") from exc
    return stats, vocab, bigrams, lm


def pdf_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_corpus_metrics(metrics, evidence, vocab, bigrams, lm, digest):
    """Use the same document exclusion for calibration, CLI and --compare."""
    member = digest in vocab["pdf_sha256"]
    words = metrics["main_words"]
    metrics.update(compute_corpus_lexical_rarity(evidence["lower_word_counts"], words, vocab, member))
    metrics.update(compute_bigram_novelty(evidence["content_bigram_counts"], words, bigrams, member))
    metrics.update(compute_core_term_variants(
        evidence.get("core_noun_mod_counts", {}), evidence.get("core_noun_tf", {}), vocab, member
    ))
    metrics.update(score_word_lm(
        evidence.get("lm_sent_records", []), lm,
        doc_df_ref=vocab["lm_token_df"] if member else None, is_in_ref_corpus=member
    ))
    for key in ("top_unseen_bigrams", "core_term_variants", "top_surprising_sents"):
        evidence[key] = metrics.pop(key)


def compare_against_reference(
    paper_metrics: dict[str, Any],
    ref_stats: dict[str, Any],
    group_key: str = "all",
) -> list[dict[str, Any]]:
    """Score each metric via pure 2020–2023 two-sided distributional fidelity (3 tiers: EXTREME / FAIL / WARN)."""
    dist_map = ref_stats.get(group_key, ref_stats.get("all", {}))
    rows = []
    for key, group, label, mode in METRIC_SPECS:
        val = paper_metrics.get(key)
        ref = dist_map.get(key)
        if val is None or (isinstance(val, float) and math.isnan(val)) or not ref:
            continue
        fval = float(val)
        vals_sorted = ref.get("sorted_values")
        if vals_sorted:
            arr = np.array(vals_sorted, dtype=float)
            pct = float((arr < fval).mean() * 100.0 + 0.5 * (arr == fval).mean() * 100.0)
            ref_min = float(arr[0])
            ref_max = float(arr[-1])
            p5 = float(ref["p5"] if "p5" in ref else np.percentile(arr, 5))
            p95 = float(ref["p95"] if "p95" in ref else np.percentile(arr, 95))
        else:
            pct = float("nan")
            ref_min = float(ref.get("min", ref["p10"]))
            ref_max = float(ref.get("max", ref["p90"]))
            p5 = float(ref.get("p5", ref["p10"]))
            p95 = float(ref.get("p95", ref["p90"]))

        p10, p25, p50, p75, p90 = ref["p10"], ref["p25"], ref["p50"], ref["p75"], ref["p90"]
        p2, p98 = ref.get("p2", ref_min), ref.get("p98", ref_max)
        if vals_sorted and ("p2" not in ref or "p98" not in ref):
            p2, p98 = map(float, np.percentile(arr, [2, 98]))
        zero_inflated = (p10 <= 0.0 and ref_min >= 0.0)

        status = "PASS"
        side = "OK"
        is_extreme = False

        # Midrank is descriptive only. Gate on the same interpolated
        # thresholds as the report, including ties at the boundaries.
        if mode == "info":
            status = "INFO"
            if key not in UPPER_ONLY and not zero_inflated and fval < p10:
                side = "LOW"
            elif fval > p90:
                side = "HIGH"
        elif mode == "fidelity":
            if key not in UPPER_ONLY and not zero_inflated and fval < p5:
                status, side = "FAIL", "LOW"
                is_extreme = fval <= p2
            elif fval > (p90 if zero_inflated else p95):
                status, side = "FAIL", "HIGH"
                is_extreme = fval >= p98
            elif key not in UPPER_ONLY and not zero_inflated and fval < p10:
                status, side = "WARN", "LOW"
            elif fval > (p75 if zero_inflated else p90):
                status, side = "WARN", "HIGH"

        rows.append({
            "key": key,
            "group": group,
            "label": label,
            "mode": mode,
            "zero_inflated": zero_inflated,
            "side": side,
            "is_extreme": is_extreme,
            "value": fval,
            "p2": p2, "p98": p98,
            "ref_n": int(ref.get("n", 0)),
            "min": round(ref_min, 4),
            "p5": round(p5, 4),
            "p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90,
            "p95": round(p95, 4),
            "max": round(ref_max, 4),
            "percentile": pct,
            "reference": {"p75": p75, "p90": p90} if zero_inflated else {"p5":p5, "p50":p50, "p95":p95},
            "tier": "EXTREME" if is_extreme else status,
            "slice": group_key,
            "criterion": ("Descriptive only" if mode=="info" else
                          "FAIL >P90, WARN >P75, extreme at P98" if zero_inflated else
                          "FAIL >P95, WARN >P90, extreme at P98" if key in UPPER_ONLY else
                          "FAIL outside P5–P95, WARN outer P10–P90 bands, extreme at P2/P98"),
            "why": writing_reason(key,group,side),
            "localization": label,
            "status": status,
        })
    return rows


def joint_gate(families, ref_stats):
    """All active fidelity metrics count, including those outside the eight families."""
    calibration = ref_stats["meta"]["orthogonal_gate_calibration"]
    cap = calibration["max_extreme_outliers"]
    extreme = families["n_extreme_total"]
    failed = families["n_families_fail"]
    return {
        "max_extreme_outliers": cap,
        "extreme_limit_exceeded": extreme > cap,
        "joint_pass": failed <= 2 and extreme <= cap,
    }


def evaluate_orthogonal_families(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Layer 3 two-sided distributional fidelity metrics into 8 orthogonal families.

    Also spotlights all EXTREME outliers (<=P2 or >=P98, or outside 2020–2023 [min, max])
    and explicitly exposes WARN (P5-P10 / P90-P95) borderline drifts per family.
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
                "n_present": 0, "n_fail": 0, "n_warn": 0, "n_extreme": 0,
                "failing": [], "warning": [], "fix_hint": fam["fix_hint"],
            })
            continue
        fails = [c for c in present if c["status"] == "FAIL"]
        warns = [c for c in present if c["status"] == "WARN"]
        extremes = [c for c in fails if c.get("is_extreme")]

        # Binomial size normalization across 8 families
        need_fails = 3 if len(present) >= 9 else 2
        if len(fails) >= need_fails:
            st = "FAIL"
            n_fail += 1
        elif len(fails) >= 1 or len(warns) >= 2:
            st = "WARN"
            n_warn += 1
        else:
            st = "PASS"

        def _pack(c: dict[str, Any]) -> dict[str, Any]:
            return {
                "key": c["key"], "label": c["label"], "value": c["value"],
                "side": c["side"], "is_extreme": c.get("is_extreme", False),
                "p5": c["p5"], "p10": c["p10"], "p50": c["p50"], "p90": c["p90"], "p95": c["p95"],
                "percentile": c["percentile"],
            }

        families_out.append({
            "id": fam["id"],
            "name": fam["name"],
            "status": st,
            "n_present": len(present),
            "n_fail": len(fails),
            "n_warn": len(warns),
            "n_extreme": len(extremes),
            "failing": [_pack(c) for c in sorted(fails, key=lambda x: abs(x["percentile"] - 50), reverse=True)],
            "warning": [_pack(c) for c in sorted(warns, key=lambda x: abs(x["percentile"] - 50), reverse=True)],
            "fix_hint": fam["fix_hint"],
        })

    # Collect all extreme 2020–2023 outliers across gated family metrics (P0-P2 / P98-P100 spotlight)
    gated_keys = {k for fam in ORTHOGONAL_FAMILIES for k in fam["metrics"]}
    all_extremes = [
        {
            "key": c["key"], "label": c["label"], "value": c["value"],
            "side": c["side"], "p5": c["p5"], "p50": c["p50"], "p95": c["p95"],
            "min": c["min"], "max": c["max"], "percentile": c["percentile"],
            "in_family": c["key"] in gated_keys,
        }
        for c in comparisons
        if c["mode"] == "fidelity" and c.get("is_extreme")
    ]
    all_extremes.sort(key=lambda x: (not x["in_family"], -abs(x["percentile"] - 50)))

    return {
        "n_families_fail": n_fail,
        "n_families_warn": n_warn,
        "n_families_total": len(ORTHOGONAL_FAMILIES),
        "n_extreme_total": len(all_extremes),
        "n_extreme_in_families": sum(1 for x in all_extremes if x["in_family"]),
        "extreme_outliers": all_extremes,
        "families": families_out,
    }
