"""Reader-facing explanations and evidence. Fixed rules have no invented ranks."""

import numpy as np


def distribution(value, sample):
    arr = np.asarray(sample, dtype=float)
    levels = (5, 10, 15, 50, 75, 85, 90, 95)
    result = {f"p{n}": float(v) for n, v in zip(levels, np.percentile(arr, levels))}
    result.update(n=len(arr), percentile=float(100 * ((arr < value).mean() + 0.5 * (arr == value).mean())))
    return result


REASONS = {
    "Layout": "A detached line or crowded margin interrupts the path from one thought to the next.",
    "Formatting": "Inconsistent typography makes readers stop to decide whether a difference carries meaning.",
    "Citations": "Readers need an unambiguous link between a claim and its source.",
    "Integrity": "When the extracted and visible paper disagree, readers and automated checks may evaluate different claims.",
    "Language": "Ambiguous phrasing makes readers reconstruct the intended claim.",
    "Structure": "Readers skimming the page rely on headings and paragraph boundaries to find the argument.",
    "Length/Budget": "Space devoted to one section changes how readily readers can find the main result.",
    "Figure/Table": "Readers need to match labels to visual marks and the surrounding explanation at print size.",
    "Appendix": "Readers following a detail out of the main text need a clear route to the supporting evidence.",
    "Project": "Missing source material makes the displayed result difficult to reproduce.",
    "colour": "Color competes with the data when several marks appear equally prominent.",
    "type": "Uneven printed type can obscure the distinction between labels and annotations.",
    "line": "Stroke weights determine which traces readers see first.",
    "layout": "The spacing between marks changes which elements readers perceive as a group.",
    "content": "Reading many labels can obscure the visual trend.",
}


def writing_reason(key, group, side):
    low = side == "LOW"
    if key == "abs_concl_num_overlap":
        return "Repeating the same numbers from the abstract in the conclusion can leave readers unsure what the results mean."
    if key.startswith(("scoreboard", "decimal_num", "para_open_")):
        return "Readers need to know what is being compared before they can interpret a string of scores."
    if key in ("main_figures_count", "main_tables_count", "visuals_per_main_page"):
        return "The number of visuals affects how often readers switch between the argument and supporting evidence."
    if key in ("table_row_spacing_ratio", "table_col_gap_p25_ratio", "table_font_ratio"):
        return "Type size and spacing help readers track a value across a row and align it with the right header."
    if key.startswith(("para_metric_", "para_multi_dim", "high_entropy")):
        return "When a paragraph changes measures, readers have to keep track of which comparison each value supports."
    if key.startswith(("sent_concept", "top_concept", "modifier_stack")):
        return "Readers may have to unpack several technical terms before they reach the claim."
    if key.startswith(("end_appendix", "signpost")):
        return "Cross-references and signposts affect how easily readers can follow the argument across sections."
    if key.startswith(("spatial_prep", "of_prep")):
        return "Prepositions tell readers how the objects in a technical description relate to one another."
    if key == "mean_alpha_word_len":
        return "Long technical words and short abbreviations can both slow readers who are new to the terminology."
    if key.startswith(("colon_", "semicolon_", "emdash_", "comma", "ge4_comma")):
        return "Punctuation shapes how readers separate the main claim from related details."
    if key.startswith(("widow_", "hyphen_broken")):
        return REASONS["Layout"]
    if key.startswith(("unexplained_acronym", "core_term", "top_unseen_bigram")):
        return REASONS["Language"]
    if key == "top_surprising_sents":
        return "An unfamiliar word pairing can make readers pause to resolve its meaning."
    if key.startswith(("sentence_hotspot", "hotspot_sent", "defensive_prose")):
        return "Several details or qualifications in one sentence can obscure the main claim."
    if key.startswith("abstract"):
        return "Readers need enough context to interpret the result before encountering details or individual scores."
    if "echo" in key and "table" in key:
        return (
            "Repeating table cells in prose makes readers search for the interpretation behind the numbers."
        )
    if group == "numbers":
        return (
            "Readers may struggle to gauge the size of an effect without concrete anchors."
            if low
            else "Readers have to hold several values in memory before they can compare the results."
        )
    if group != "fig_table" and ("paren" in key or "tail" in key):
        return "Qualifiers can interrupt a claim or change its meaning after readers have already interpreted it."
    if group == "terms_code":
        return (
            "Readers may lose track of which names refer to the same object."
            if not low
            else "Readers need stable, recognizable terms for recurring technical objects."
        )
    if key.startswith("cap"):
        return "A caption must orient someone who jumps directly to the figure without rereading the surrounding section."
    if group == "fig_table":
        return (
            "Sparse labels may leave comparisons unexplained."
            if low
            else "Dense annotations can slow the scan from labels to the main comparison."
        )
    if group == "citations":
        return "Citation placement and coverage affect how easily readers can trace a specific claim back to prior work."
    if group == "macro_budget":
        return "The space given to each part changes how quickly readers can find the motivation, method and evidence."
    if "coherence" in key or "jumpy" in key or "echo" in key or key == "causal_per_1000w":
        return (
            "Readers follow the argument by connecting a familiar subject to the next piece of information."
        )
    if any(w in key for w in ("lm_", "zlib", "mattr", "surprisal")):
        return (
            "Frequent changes in wording can make the same idea look new."
            if not low
            else "Repeated wording can make distinct claims sound interchangeable."
        )
    if "std" in key or "len_cv" in key:
        return (
            "Uniform lengths can hide shifts in emphasis."
            if low
            else "Abrupt changes of pace can bury the main point in a long passage."
        )
    if "func_word" in key or "article" in key or "det_" in key or "aux_" in key:
        return "Readers rely on grammatical cues to distinguish established objects from new ones and see how they relate."
    if "sent" in key or "para" in key:
        return "Sentence and paragraph boundaries signal where readers can pause and integrate a claim."
    return "Repeated clause patterns can flatten the distinction between a claim, its reason and its qualification."


TIGHT = {
    "abstract_words", "abstract_nums_per_100w", "func_word_alpha_pct", "para_func_word_p10",
    "para_func_word_iqr", "sec_func_word_min", "aux_modal_alpha_pct", "of_prep_share_pct",
    "fw_bigram_sim_pct", "para_local_coherence", "echo_delta_pct", "contrastive_frame_per_1000w",
    "triadic_list_per_1000w", "infinitive_to_per_1000w", "sent_num_burst_rate",
    "sent_concept_overload_pct", "prose_table_echo_per_1000w", "caption_words_mean",
    "caption_words_max", "caption_stacks", "spacy_inanim_trans_pct", "spacy_verb_mattr50",
}


def band(value, ref, *, tight=False, upper=False):
    """Inclusive inner and outer bounds, with an optional one-sided tail."""
    a = 15 if tight else 10
    b = 100 - a
    lo, hi = ref[f"p{a}"], ref[f"p{b}"]
    if upper:
        criterion = f"Good ≤P{b} ({hi:g}), revise >P95 ({ref['p95']:g})"
    else:
        criterion = (f"Good [P{a}, P{b}] [{lo:g}, {hi:g}], "
                     f"revise outside P5–P95 [{ref['p5']:g}, {ref['p95']:g}]")
    if value > ref["p95"] or (not upper and value < ref["p5"]):
        return "FAIL", criterion
    if value > hi or (not upper and value < lo):
        return "WARN", criterion
    return "PASS", criterion
