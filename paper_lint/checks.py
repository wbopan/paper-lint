"""One reader-facing check per editing decision."""

from collections import Counter
from statistics import median

import numpy as np

from .diagnostics import REASONS, distribution, locate
from .local import measure_labels, naming_stats, phrase_bursts
from .writing_lint.reference import UPPER_ONLY

REVISION = "Needs Revision"
IMPROVE = "Can Be Improved"
GOOD = "Good"
INCOMPLETE = "Incomplete"
ORDER = (REVISION, IMPROVE, GOOD)

# Show one representative per related set. The gate still sees every observation.
WRITING = {
    "Abstract length": "abstract_words",
    "Numbers in the abstract": "abstract_nums_per_100w",
    "Numerical density": "body_nums_per_100w intro_nums_per_100w sec_num_density_max decimal_num_pct spelled_num_per_1000w spelled_frac_per_1000w",
    "Clusters of numbers": "sent_num_p90 sent_num_max sent_num_burst_rate para_num_max para_num_burst_rate para_open_2num_pct",
    "Inline comparisons": "scoreboard_per_1000w stat_clutter_per_1000w",
    "Numbers repeated in the conclusion": "abs_concl_num_overlap",
    "Concepts per sentence": "sent_concepts_mean sent_concepts_p90 sent_concept_overload_pct modifier_stack_per_1000w",
    "Unfamiliar word pairs": "unseen_bigram_per_1000w unseen_rep_bigram_per_1000w",
    "Terminology reuse": "coined_terms_per_1000w oneoff_term_pct tfidf_core_hapax_pct acronym_types_per_1000w",
    "Code in prose": "mono_char_pct mono_tokens_per_1000w code_ident_per_1000w",
    "Emphasis and lists": "inline_bold_pct inline_bold_phrases_per_1000w list_para_frac leadin_para_frac",
    "Compound words": "hyphen_compound_per_1000w mean_alpha_word_len",
    "Parenthetical detail": "non_cite_parens_per_100w paren_char_share_pct",
    "Figure and table captions": "caption_words_mean caption_words_max cap_word_share_pct caption_nums_per_cap",
    "Table dimensions": "table_cols_mean table_cols_max table_rows_mean table_rows_max table_cells_max table_numeric_cells_mean",
    "Table cell labels": "tab_cell_words_mean tab_long_cell_pct table_hdr_dot_abbr_pct table_cell_dot_abbr_pct",
    "Table spacing and type": "table_font_ratio table_row_spacing_ratio table_col_gap_p25_ratio",
    "Table color": "table_n_fill_colors table_colored_text_pct",
    "Figure annotations": "fig_words_mean fig_nums_mean fig_dot_abbr_mean",
    "Table values repeated in prose": "table_num_echo_pct prose_table_echo_per_1000w",
    "Bibliography size": "total_references refs_per_main_page",
    "Citation frequency": "cites_per_1000w cite_groups_per_1000w intro_cites_per_1000w zero_cite_section_frac",
    "Source mix": "ref_median_age_yrs ref_classic_5yr_pct ref_arxiv_pct ref_web_only_pct",
    "Citation groups": "cite_laundry_list_pct cite_max_group_size narrative_cite_pct",
    "Citation distribution": "cite_recite3_pct cite_gini cite_top_sec_share_pct cite_unique_ratio_pct rw_cite_share_pct",
    "Sentence rhythm": "sent_len_mean sent_len_std sent_len_cv short_sent_frac long_sent_frac",
    "Paragraph rhythm": "para_words_mean para_words_std short_para_frac para_3to4_sent_pct para_first_shortest_pct",
    "Punctuation": "colon_per_1000w emdash_per_1000w commas_per_sent ge4_comma_sent_pct comma_pivot_pct",
    "Sentence endings": "participle_tail_per_1000w sent_tail_tackon_pct end_appendix_pct",
    "Connections between sentences": "para_local_coherence para_jumpy_pct echo_delta_pct",
    "Transitions": "contrastive_frame_per_1000w causal_per_1000w signpost_per_1000w because_open_pct without_sent_pct latin_abbr_sent_pct",
    "Function words": "func_word_alpha_pct para_func_word_p10 para_func_word_iqr sec_func_word_min aux_modal_alpha_pct fw_bigram_sim_pct",
    "Sentence openings": "pronoun_opener_pct bare_opener_pct gerund_opener_pct article_opener_pct first_person_we_per_1000w",
    "Clause structure": "spatial_prep_pct copula_sent_pct passive_be_per_1000w infinitive_to_per_1000w coord_sent_pct of_prep_share_pct triadic_list_per_1000w",
    "Determiners": "indef_article_share_pct vague_quant_per_1000w",
    "Word predictability": "word_lm_h2 word_lm_sent_sd vocab_surprisal_loo",
    "Vocabulary variation": "prose_zlib_2k prose_zlib_clean_16k mattr_100",
    "Section heading length": "sec_head_words_mean",
}
CORE = UPPER_ONLY | {
    "word_lm_h2",
    "mattr_100",
    "prose_zlib_2k",
    "prose_zlib_clean_16k",
    "func_word_alpha_pct",
    "of_prep_share_pct",
    "fw_bigram_sim_pct",
    "para_local_coherence",
    "echo_delta_pct",
    "abstract_nums_per_100w",
    "infinitive_to_per_1000w",
    "para_words_std",
}


def check(key, title, status, value, why, where, polish):
    return {
        "id": key,
        "title": title,
        "status": status,
        "blocks_gate": status == REVISION or (polish and status == IMPROVE),
        "value_and_range": value,
        "why": why,
        "where": where,
    }


def verdict(checks, errors):
    counts = Counter(x["status"] for x in checks)
    status = INCOMPLETE if errors else next((s for s in ORDER if counts[s]), GOOD)
    return {
        "status": status,
        "counts": {s: counts[s] for s in ORDER},
        "errors": errors,
        "exit_code_strict": 2 if errors else int(status == REVISION),
        "exit_code_polish": 2 if errors else int(status != GOOD),
    }


def writing_checks(paper, ts, refs, polish):
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    gate = ts["orthogonal_families"]
    blocking = {
        x["key"]
        for f in gate["families"]
        if f["status"] == "FAIL"
        for x in f["failing"]
        if gate["n_families_fail"] > 2
    }
    if gate["extreme_limit_exceeded"]:
        blocking.update(x["key"] for x in gate["extreme_outliers"])
    rows = {}
    for row in ts["comparisons"]:
        k = row["key"]
        low, high = (0, row["p75"]) if row["zero_inflated"] else (row["p10"], row["p90"])
        band = "P75" if row["zero_inflated"] else "P10–P90"
        if polish and k in CORE:
            low, high = np.percentile(refs[ts["slice"]][k]["sorted_values"], [15, 85])
            band = "P15–P85"
        if k in UPPER_ONLY or row["zero_inflated"]:
            low = 0
            band = "≤" + band.split("–")[-1]
        value = row["value"]
        status = (
            REVISION if k in blocking else IMPROVE if row["is_extreme"] or not low <= value <= high else GOOD
        )
        rows[k] = (
            status,
            row,
            f"{row['label']} {value:g} (P{row['percentile']:.0f}), {band} [{low:.4g}, {high:.4g}]",
        )
    targets = WRITING.copy()
    if polish:
        targets["Acronyms at first use"] = "unexplained_acronym_rate"
    for title, keys in targets.items():
        candidates = [rows[k] for k in keys.split() if k in rows]
        if not candidates:
            continue
        status, row, summary = min(
            candidates,
            key=lambda x: (ORDER.index(x[0]), not x[1]["is_extreme"], -abs(x[1]["percentile"] - 50)),
        )
        if row["is_extreme"]:
            summary += " · EXTREME"
        yield check(
            row["key"], title, status, summary, row["why"], locate(row, paper, ts["evidence"], body), polish
        )
    parens = ts["evidence"].get("table_long_row_parens", [])
    if parens:
        p90 = refs[ts["slice"]]["table_row_paren_max_words"]["p90"]
        yield check(
            "table_row_parens",
            "Parentheses in row labels",
            IMPROVE,
            f"{max(x['paren_words'] for x in parens)} words, 2020–2023 P90={p90:g}w",
            "Readers can lose their place when a row label contains a long qualification.",
            " · ".join(f"{x['table']} p.{x['page']} {x['quote']}" for x in parens),
            polish,
        )


def local_checks(paper, result, refs, polish, venue):
    labels, fonts = measure_labels(paper)
    local = refs["local"]
    member = local["venues"].get(result["paper"]["sha256"])
    scope = venue or member or result["coverage"]["slice"]
    raw = result["raw_metrics"]
    if "writing" in result["pillars_enabled"]:
        share, ranked = naming_stats(labels, local["name_counts"], bool(member))
        raw["naming_two_word_share"] = share
        raw["naming_rarest_labels"] = ranked[:5]
        if share is not None:
            lo, hi = np.percentile(local["two_word_share"], [10, 90])
            examples = [v for k, v in labels.items() if len(k.split()) == 2]
            yield check(
                "naming_two_word_share",
                "Two-word names",
                GOOD if lo <= share <= hi else IMPROVE,
                f"{share:.1f}% of {len(labels)} labels, all P10–P90 [{lo:.1f}, {hi:.1f}]%",
                "Similar names can make distinct steps difficult to tell apart.",
                " · ".join((examples or list(labels.values()))[:3]),
                polish,
            )
            yield check(
                "naming_rarest_labels",
                "Least familiar names",
                GOOD,
                f"{ranked[0][0]:.2f} bits per word at most, descriptive only",
                "Specialized names may need a definition before readers can use them.",
                " · ".join(f"{v} ({n:.2f} bits)" for n, v in ranked[:5]),
                polish,
            )
        bursts = phrase_bursts(paper)
        raw["local_phrase_burst"] = bursts
        yield check(
            "local_phrase_burst",
            "Repeated phrases on one page",
            IMPROVE if bursts else GOOD,
            f"{len(bursts)} phrases occurring ≥4 times on one page",
            "A repeated transition can make successive claims sound interchangeable.",
            " · ".join(f"p.{p} “{s}” ×{n} — {' / '.join(q)}" for p, s, n, q in bursts)
            or f"pp.1–{paper.main_core_end_page}",
            polish,
        )
    if "figure" in result["pillars_enabled"] and fonts:
        pool = local["font_ratios"][scope]
        for f in fonts:
            f["reference"] = distribution(f["ratio"], pool)
        raw["figure_fonts"] = fonts
        small = min(fonts, key=lambda f: f["minimum"])
        value = median(f["ratio"] for f in fonts)
        pct = distribution(value, pool)["percentile"]
        source_warnings = [
            f["rel_path"]
            for f in result["figlint"]["figures"]
            if f["zone"] == "main" and any(x["rule"] == "FG.font_size" for x in f.get("zlab_fig_flags", []))
        ]
        yield check(
            "FG.font_size",
            "Figure type at print size",
            IMPROVE if small["minimum"] < 5 or source_warnings else GOOD,
            f"Median figure/body ratio {value:.2f} ({scope} P{pct:.0f}), minimum {small['minimum']:.2f} pt (review below 5 pt)",
            "Small labels are difficult to read at the paper’s printed scale.",
            f"{small['location']} “{small['text']}” · "
            + " · ".join(
                f"{f['location']} {f['ratio']:.2f}× P{f['reference']['percentile']:.0f} "
                + ", ".join(f"{name} ({n})" for name, n in f["families"].items())
                for f in fonts
            )
            + (" · source " + ", ".join(source_warnings) if source_warnings else ""),
            polish,
        )


def findings(result, paper):
    """Collect hard defects and localized messages before merging by check."""
    ts = result["text_stats"]
    fig = result["figlint"]
    for x in result["zlab"]["findings"] + ts["evidence"].get("degenerate_prose_flags", []):
        if x["rule"] == "FG.4" and any(
            y["rule"] == "LY.float_rhythm"
            and y["tier"] == "WARN"
            and any(f["id"] == x["search"] and (f["distance"] or 0) >= 2 for f in y["floats"])
            for y in result["layout_findings"]
        ):
            continue
        if x["rule"] == "FG.2" and any(
            f["status"] == "RASTER_ONLY" and f["rel_path"] in x["message"] for f in fig["figures"]
        ):
            continue
        if x["severity"] != "INFO":
            yield x
    for x in result["layout_findings"]:
        if x["rule"] == "FG.raster_wrapped" and fig["status"] != "PDF_ONLY_PARTIAL":
            continue
        if x["tier"] in ("WARN", "FAIL") or x["rule"] == "FG.shadow_gradient":
            yield x
    for f in fig["figures"]:
        loc = " ".join(filter(None, [f.get("label"), f["rel_path"], f.get("source_loc")]))
        main = f["zone"] == "main"
        if not main:
            loc = "Appendix · " + loc
        for x in f.get("zlab_fig_flags", []):
            if x["severity"] == "INFO" or (
                x["rule"] == "FG.font_size" and "figure_fonts" in result["raw_metrics"]
            ):
                continue
            yield dict(
                x,
                location=loc,
                severity=x["severity"] if main else "INFO",
                raw_severity=x["severity"],
                zone=f["zone"],
                blocks_gate=main and x["severity"] == "FAIL",
                category="Figure/Table",
            )
        if f.get("error"):
            yield {
                "rule": "FG.file",
                "location": loc,
                "message": f["error"],
                "severity": "FAIL" if main else "INFO",
            }
        if f.get("n_outside", 0) >= 5:
            yield {
                "rule": "FG.style",
                "location": loc,
                "message": f"{f['n_outside']} style measures outside the reference band (limit 6)",
                "severity": ("FAIL" if f["n_outside"] >= 7 else "WARN") if main else "INFO",
                "category": "Figure/Table",
            }
    for x in fig["consistency_flags"]:
        if x["severity"] != "INFO":
            yield dict(x, location=x["message"], category="Figure/Table")
    for x in (result["llm"] or {}).get("findings", []):
        yield dict(x, message=x["issue"], rule="review." + x["rule"], severity="WARN", category="Language")


def fixed_checks(result, paper, polish):
    groups = {}
    rows = list(findings(result, paper))
    result["raw_findings"] = rows
    for x in rows:
        key = x["rule"]
        category = x.get("category", "Integrity")
        if key.startswith(("L.", "LA.", "F.", "S.", "SUB.", "C.", "P.")) and x["severity"] == "WARN":
            key = "review." + category.lower().replace("/", "_").replace(" ", "_")
        groups.setdefault(key, []).append(x)
    for key, items in groups.items():
        x = min(items, key=lambda x: ("FAIL", "WARN", "INFO").index(x["severity"]))
        status = {"FAIL": REVISION, "WARN": IMPROVE, "INFO": GOOD}[x["severity"]]
        category = x.get("category", "Integrity")
        why = x.get("why") or REASONS.get(category, REASONS["Integrity"])
        seen = {}
        for item in items:
            if item["severity"] == "INFO" and status != GOOD:
                continue
            loc = item.get("location") or ""
            quote = item.get("search") or ""
            if quote and quote not in loc:
                loc = (loc + " " + quote).strip()
            loc = loc or f"pp.1–{paper.main_core_end_page}"
            msg = item["message"]
            seen.setdefault(msg, []).append(loc)
        first = next(iter(seen))
        where = " · ".join(
            ("" if msg == first else msg + " ") + ", ".join(dict.fromkeys(locs)) for msg, locs in seen.items()
        )
        title = (
            category
            if key.startswith("review.") or key[-1].isdigit()
            else key.split(".")[-1].replace("_", " ").capitalize()
        )
        yield check(key, title, status, first, why, where, polish)


def semantic_checks(sem, polish):
    hits = sem["caption_hits"]
    yield check(
        "semantic_caption_noun_stack",
        "Compound nouns in captions",
        IMPROVE if hits else GOOD,
        f"{len(hits)} stacks of ≥4 components",
        "Readers may need to unpack several modifiers to identify the subject.",
        " · ".join(hits) or "Main figure and table captions",
        polish,
    )
    titles = {
        "scibert_all_verb_surp_p90": "Least predictable verbs",
        "scibert_all_verb_hi8_pct": "Share of unexpected verbs",
        "scibert_inanim_verb_surp_mean": "Verb choice for non-person subjects",
        "spacy_verb_mattr50": "Verb variety",
        "spacy_inanim_trans_pct": "Transitive verbs with non-person subjects",
    }
    for x in sem["comparisons"]:
        ref = x["reference"]
        yield check(
            x["key"],
            titles[x["key"]],
            IMPROVE if x["tier"] == "WARN" else GOOD,
            f"{x['value']:.3g}, P5–P95 [{ref['p5']:.3g}, {ref['p95']:.3g}]",
            x["why"],
            " · ".join(f"p.{v['p']} {v['s']}" for v in sem["surprising"][:2]) or "Main prose",
            polish,
        )


def collect(result, paper, refs, polish, venue):
    ts = result["text_stats"]
    checks = []
    if ts["status"] == "OK":
        checks.extend(writing_checks(paper, ts, refs, polish))
    if refs and paper.parse_integrity_ok and {"figure", "writing"}.intersection(result["pillars_enabled"]):
        checks.extend(local_checks(paper, result, refs, polish, venue))
    checks.extend(fixed_checks(result, paper, polish))
    sem = result["semantic"]
    if sem and sem["status"] == "OK":
        checks.extend(semantic_checks(sem, polish))
    return sorted(checks, key=lambda x: ORDER.index(x["status"]))
