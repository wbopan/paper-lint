"""One reader-facing check per editing decision."""

import re
from statistics import median

import numpy as np

from .diagnostics import REASONS, band, distribution
from .evidence import locate, scope, section_metrics
from .local import measure_labels, naming_stats, phrase_bursts
from .sections import BALANCE_ROLES, imbalance, measure_sections

REVISION = "Needs Revision"
IMPROVE = "Can Be Improved"
GOOD = "Good"
ORDER = (REVISION, IMPROVE, GOOD)
STATUS = {"FAIL": REVISION, "WARN": IMPROVE, "PASS": GOOD}

# Show the strongest measured signal for each feature.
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
HIGH_FEATURES = {
    "Word predictability", "Vocabulary variation", "Unfamiliar word pairs",
    "Connections between sentences", "Function words", "Clause structure", "Transitions",
    "Abstract length", "Numbers in the abstract", "Numerical density", "Clusters of numbers",
    "Concepts per sentence", "Figure and table captions", "Table values repeated in prose",
}
HIGH_IDS = {"arc.cli_1000_pre_peer_missing", "call.double", "tvec.both_same_rounded_any", "bsig.dup_arxiv",
            "reader_cue_sent_pct", "spacy_noun_subject_verb_pct", "click.main_leak",
            "FG.contrast", "FG.font_size", "FG.text_overload",
            "spacy_inanim_trans_pct"}

ADVICE = {
    "SEC.balance": "Check whether each section has enough space for its main claim.",
    "SEC.conclusion": "Keep the main takeaway easy to find.",
    "SEC.rw_distinct_cites": "Group papers by the distinction they establish.",
    "SEC.footnotes": "Keep essential qualifications near the claim.",
    "LEX.pre2023_missing": "Check whether the prose names the comparison explicitly.",
    "LEX.spelled_fold": "Write the multiplier in digits, e.g. 5×, 7× or 10×.",
    "LEX.modern_overused": "State what separates the cases or what succeeded.",
    "LEX.abstract_framing": "Keep the comparison that best explains the contribution.",
    "SEC.heading_style": "Use Conclusion if the section only summarizes the work.",
    "FG.full_width_only": "Check whether a simpler figure remains legible in one column.",
    "TB.layout_density": "Check placement and inspect the original table at print size, including shading.",
    "TB.multi_theme": "Consider separate tables if the panels answer different questions.",
    "TERM.label_consistency": "Use one label if both refer to the same measurement.",
    "numbers": "State what the values compare and keep the relevant denominator nearby.",
    "terms_code": "Define new terms at first use and reuse precise names consistently.",
    "fig_table": "Check the labels and takeaway at printed size.",
    "citations": "Verify that each claim points to its most relevant source.",
    "prose_ai": "Read the passage in context and clarify the link between claims.",
    "Function words": "Check whether the verbs make agency and uncertainty clear.",
    "Clause structure": "Make the subject of each linked clause easy to identify.",
    "Clusters of numbers": "Pair the main comparison with its interpretation.",
    "Concepts per sentence": "Check that readers can identify the head noun and its modifiers.",
    "Table values repeated in prose": "Use the prose to explain the comparison in the table.",
    "Abstract length": "Check that the question, approach and finding are easy to locate.",
    "FG.text_overload": "Check whether secondary labels obscure the main comparison.",
    "LY.float_rhythm": "Check the distance between each float and its first mention.",
    "LY.page_widow": "Check the paragraph across the page break.",
    "LY.dangling_cite": "Keep the citation with the clause it supports.",
    "S.2": "Check that each paragraph develops one idea.",
    "L.9": "Expand unfamiliar acronyms at first use.",
    "Word predictability": "Check for inconsistent terms across sections.",
    "Vocabulary variation": "Keep key terms consistent and check repeated generic phrasing.",
    "Unfamiliar word pairs": "Explain unfamiliar pairings where they first appear.",
    "Sentence rhythm": "Read the longest sentences for unclear clause boundaries.",
    "Paragraph rhythm": "Keep each explanation with the claim it supports.",
    "Connections between sentences": "Make the logical link to the preceding sentence explicit.",
    "Transitions": "Check whether each transition reflects the actual relation between claims.",
    "FG.font_size": "Read the smallest label at printed size.",
    "FG.contrast": "Increase the contrast between the label and its background.",
    "FG.shadow_gradient": "Check if shading makes the marks harder to distinguish.",
    "naming_two_word_share": "Check that similar names identify distinct concepts.",
    "naming_rarest_labels": "Define unfamiliar names when first introduced.",
    "local_phrase_burst": "Check for redundant transitions on the indicated page.",
    "spacy_passive_pct": "Name the actor where the distinction matters.",
    "spacy_verb_mattr50": "Use consistent verbs for the same operation.",
    "semantic_caption_noun_stack": "Spell out how the modifiers relate to the head noun.",
    "table_row_parens": "Consider moving a long qualification into a table note.",
    "AP.4": "Check the target label and rebuild the document.",
    "C.7": "Verify the cited key against the bibliography and rebuild.",
    "IN.duplicate_prose": "Compare the repeated passages before removing any duplicate.",
    "IN.invalid_cites": "Check the citation against the printed reference list.",
    "IN.compile": "Fix the compiler error and rebuild.",
    "SUB.1": "Check the final column and use available space for relevant missing evidence.",
    "LA.1a": "Rephrase the paragraph so its final line carries more of the sentence.",
    "LA.1b": "Reflow the paragraph to keep its final word intact.",
    "IN.page_limit": "Verify the last main-text page against the submission limit.",
}


def counted(items, noun):
    return f"{len(items)} {noun}" + ("" if len(items) == 1 else "s")


def check(key, title, status, value, why, where, criterion, *, hard=False, group="", writing=False):
    evidence_scope = scope(key, writing)
    if evidence_scope == "document":
        where = "Document-level distribution" + (" · " + where if where else "")
    elif evidence_scope == "point" and "**" not in where:
        where = re.sub(r"“([^”]+)”", r"**\1**", where)
        if "**" not in where:
            where = re.sub(r"(?:Fig\.|Figure|Table) \d+,? p\.\d+", r"**\g<0>**", where)
            if key.startswith("FG.") and "**" not in where:
                where = re.sub(r"\bfig:[^\s]+", r"**\g<0>**", where)
            if "**" not in where and status != GOOD and where != "No exact location recovered":
                where = f"**{where}**"
    suggestion = ADVICE.get(key) or ADVICE.get(title) or ADVICE.get(group)
    if not suggestion:
        if key.startswith("spacy_"):
            suggestion = "Check which actors perform the recurring actions."
        elif key.startswith(("FG.", "LY.")):
            suggestion = "Inspect the marked area at the final page size."
        else:
            suggestion = "Check the highlighted passage in context."
    return {
        "id": key, "title": title, "status": status, "evidence_scope": evidence_scope,
        "priority": "High" if hard or key in HIGH_IDS or title in HIGH_FEATURES else "Mid",
        "blocks_gate": hard,
        "value_and_range": value, "where": where, "criterion": criterion,
        "why": why, "suggestion": suggestion,
    }


def summary(checks):
    return {
        "high": sum(x["priority"] == "High" and x["status"] != GOOD for x in checks),
        "mid": sum(x["priority"] == "Mid" and x["status"] != GOOD for x in checks),
        "good": sum(x["status"] == GOOD for x in checks),
    }


def writing_checks(paper, ts, tex=None):
    sections = section_metrics(paper, ts["evidence"], tex) if ts["evidence"] else {}
    rows = {r["key"]: r for r in ts["comparisons"]}
    for r in rows.values():
        r["evidence_scope"] = scope(r["key"], writing=True)
    for title, keys in WRITING.items():
        applicable = [rows[k] for k in keys.split() if k in rows]
        if not applicable:
            continue
        row = min(applicable, key=lambda x: (
            ("FAIL", "WARN", "PASS").index(x["status"]), -abs(x["percentile"] - 50)
        ))
        key = row["key"]
        status, criterion = STATUS[row["status"]], row["criterion"]
        result = check(
            key, title, status,
            f"{row['label']} {row['value']:g} (P{row['percentile']:.1f}, n={row['ref_n']})",
            row["why"], locate(row, paper, ts["evidence"], sections), criterion, group=row["group"], writing=True,
        )
        row.update(localization=result["where"], evidence_scope=result["evidence_scope"])
        yield result


def local_checks(paper, result, refs, venue):
    ts = result["text_stats"]
    parens = ts["evidence"].get("table_long_row_parens", [])
    max_words = result["raw_metrics"].get("table_row_paren_max_words")
    if parens:
        max_words = max(x["paren_words"] for x in parens)
    if max_words is not None and np.isfinite(max_words):
        p90 = refs[ts["slice"]]["table_row_paren_max_words"]["p90"]
        yield check(
            "table_row_parens",
            "Parentheses in row labels",
            IMPROVE if max_words >= 4 else GOOD,
            f"{max_words:g} words, 2020–2023 P90={p90:g}w",
            "Readers can lose their place when a row label contains a long qualification.",
            " · ".join(f"{x['table']} p.{x['page']} {x['quote']}" for x in parens)
            or "No long row qualifications",
            "≤3 words",
        )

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
                f"{share:.1f}% of {len(labels)} labels",
                "Similar names can make distinct steps difficult to tell apart.",
                " · ".join(examples[:3]) or "No two-word labels",
                f"all P10–P90 [{lo:.1f}, {hi:.1f}]%",
            )
            yield check(
                "naming_rarest_labels",
                "Least familiar names",
                GOOD,
                f"{ranked[0][0]:.2f} bits per word at most, descriptive only",
                "Specialized names may need a definition before readers can use them.",
                " · ".join(f"{v} ({n:.2f} bits)" for n, v in ranked[:5]),
                "Descriptive ranking by word surprisal",
            )
        freq = local["phrase_papers"]
        n = refs["meta"]["parsed_valid"]
        bursts = sorted(
            (hit for hit in phrase_bursts(paper) if freq.get(hit[1], 0) * 100 < 5 * n),
            key=lambda hit: (freq.get(hit[1], 0), hit[0], hit[1]),
        )
        raw["local_phrase_burst"] = bursts
        yield check(
            "local_phrase_burst",
            "Repeated phrases on one page",
            IMPROVE if bursts else GOOD,
            f"{counted(bursts, 'phrase')} occurring ≥4 times on one page",
            "A repeated transition can make successive claims sound interchangeable.",
            " · ".join(f"p.{p} “{s}” ×{count} ({freq.get(s, 0)}/{n} papers)" for p, s, count, _ in bursts)
            or f"pp.1–{paper.main_core_end_page}",
            "≥4 on one page and seen in <5% of reference papers",
        )
    if "figure" in result["pillars_enabled"] and fonts:
        pool = local["font_ratios"][scope]
        for f in fonts:
            f["reference"] = distribution(f["ratio"], pool)
        raw["figure_fonts"] = fonts
        small = min(fonts, key=lambda f: f["minimum"])
        ratios = [f["ratio"] for f in fonts if f["zone"] == "main_core"]
        value = median(ratios) if ratios else None
        pct = distribution(value, pool)["percentile"] if value is not None else None
        source_warnings = [
            ("Appendix · " if f["zone"] == "appendix" else "") + f["rel_path"] + " " + f.get("source_loc", "")
            for f in result["figlint"]["figures"]
            if any(x["rule"] == "FG.font_size" for x in f.get("zlab_fig_flags", []))
        ]
        yield check(
            "FG.font_size",
            "Figure type at print size",
            IMPROVE if small["minimum"] < 5 or source_warnings else GOOD,
            (f"Median figure/body ratio {value:.2f} ({scope} P{pct:.0f}), " if value is not None else "") + f"minimum {small['minimum']:.2f} pt (review below 5 pt)",
            "Small labels are difficult to read at the paper’s printed scale.",
            " · ".join(
                f"{f['location']} “{f['text']}” {f['minimum']:.2f} pt, {f['ratio']:.2f}× P{f['reference']['percentile']:.0f}"
                for f in sorted(fonts, key=lambda x: x["minimum"])
            )
            + (" · source " + ", ".join(source_warnings) if source_warnings else ""),
            "≥5 pt and no source font warnings",
        )


def findings(result, paper):
    """Collect hard defects and localized messages before merging by check."""
    ts = result["text_stats"]
    fig = result["figlint"]
    for x in result["zlab"]["findings"] + ts["evidence"].get("degenerate_prose_flags", []):
        if x["rule"] == "FG.4" and any(
            x.get("zone") == t.get("zone") and x["search"] == f"Table {t['number']}" for t in result["raw_metrics"].get("table_layout", [])
        ):
            continue
        if x["rule"] == "FG.4" and any(
            x.get("zone") == "main_core" and y["rule"] == "LY.float_rhythm"
            and y["tier"] == "WARN"
            and any(f["id"] == x["search"] and (f["distance"] or 0) >= 2 for f in y["floats"])
            for y in result["layout_findings"]
        ):
            continue
        if x["rule"] == "FG.2" and any(
            f["status"] == "RASTER_ONLY" and f["rel_path"] in x["message"] for f in fig["figures"]
        ):
            continue
        if x["severity"] != "INFO" or x["rule"] in {"F.4", "C.6", "SUB.1"}:
            yield x
    for x in result["layout_findings"]:
        if x["rule"] == "FG.raster_wrapped" and fig["status"] != "PDF_ONLY_PARTIAL":
            continue
        if x["tier"] in ("WARN", "FAIL") or x["rule"] in {
            "FG.shadow_gradient", "FG.text_overload", "LY.float_rhythm", "LY.page_widow", "LY.dangling_cite",
        }:
            yield dict(x, category="Figure/Table" if x["rule"].startswith("FG.") else x["category"])
    for f in fig["figures"]:
        loc = " ".join(filter(None, [f.get("label"), f["rel_path"], f.get("source_loc")]))
        main = f["zone"] == "main"
        if not main:
            loc = "Appendix · " + loc
        if f.get("n_measurable_labels") and not f["n_low_contrast_labels"]:
            yield dict(rule="FG.contrast", severity="INFO", location=loc, category="Figure/Table",
                       message=f"0 of {f['n_measurable_labels']} measured labels below 4.5:1")
        for x in f.get("zlab_fig_flags", []):
            if x["severity"] == "INFO" or (
                x["rule"] == "FG.font_size" and "figure_fonts" in result["raw_metrics"]
            ):
                continue
            yield dict(
                x,
                location=loc,
                severity=x["severity"],
                raw_severity=x["severity"],
                zone=f["zone"],
                blocks_gate=False,
                category="Figure/Table",
            )
        if f.get("error"):
            yield {
                "rule": "FG.file",
                "location": loc,
                "message": f["error"],
                "severity": "FAIL",
            }
    for x in fig["consistency_flags"]:
        if x["severity"] != "INFO":
            yield dict(x, location=x["message"], category="Figure/Table")
    for x in (result["llm"] or {}).get("findings", []):
        yield dict(x, message=x["issue"], rule="review." + x["rule"], severity="WARN", category="Language")


def fixed_checks(result, paper):
    groups = {}
    rows = list(findings(result, paper))
    result["raw_findings"] = rows
    for x in rows:
        key = x["rule"]
        x["blocks_gate"] = x.get("confirmed", False) and x["severity"] == "FAIL"
        groups.setdefault(key, []).append(x)
    for key, items in groups.items():
        x = min(items, key=lambda x: ("FAIL", "WARN", "INFO").index(x["severity"]))
        hard = any(item["blocks_gate"] for item in items)
        # Layout can warrant revision without being a confirmed submission error.
        urgent = key in {"LA.1a", "LA.1b", "SUB.1"} and x["severity"] == "FAIL"
        status = REVISION if hard or urgent else GOOD if x["severity"] == "INFO" else IMPROVE
        category = x.get("category", "Integrity")
        why = x.get("why") or REASONS.get(category, REASONS["Integrity"])
        seen = {}
        for item in sorted(items, key=lambda r: (not r["blocks_gate"], ("FAIL", "WARN", "INFO").index(r["severity"]))):
            if item["severity"] == "INFO" and status != GOOD and key != "C.6":
                continue
            loc = item.get("location") or ""
            if key.startswith("FG."):
                loc = re.sub(r", crop \([^)]*\)", "", loc)
            if not loc and item.get("search"):
                p = next((p for p in paper.paragraphs if item["search"] in p.text), None)
                if p:
                    loc = f"p.{p.page_start} {p.section}"
            quote = item.get("match") or item.get("search") or ""
            if key == "LY.float_rhythm":
                floats = sorted(item["floats"], key=lambda f: -(f["distance"] or 0))
                loc = ", ".join(f"**{f['id']} p.{f['page']}** first p.{f['first'] or '?'}" for f in floats)
            if quote and quote not in loc:
                loc = (loc + " **" + quote + "**").strip()
            loc = loc or f"pp.1–{paper.main_core_end_page}"
            msg = item["message"]
            if key == "C.6" and item["severity"] == "INFO":
                msg = "For reference only. " + msg
            if item.get("value") and item.get("percentile"):
                msg = ", ".join(
                    f"{k.replace('_', ' ')} {v:g} (P{item['percentile'][k]:.1f})"
                    for k, v in item["value"].items()
                )
            seen.setdefault(msg, []).append(loc)
        first = next(iter(seen))
        locations = [
            ("" if msg == first or key.startswith(("LA.", "L.", "S.2", "FG.5")) else msg + " ") + loc
            for msg, locs in seen.items() for loc in locs
        ]
        where = " · ".join(locations)
        title = (
            category
            if key.startswith("review.") or key[-1].isdigit()
            else key.split(".")[-1].replace("_", " ").capitalize()
        )
        title = {
            "S.2": "Paragraph length", "L.1": "Wordy expressions", "L.2": "Promotional wording",
            "L.9": "Acronyms at first use", "L.10": "Abbreviation punctuation",
            "LA.1a": "Short final lines", "LA.1b": "Hyphenated endings",
            "LA.1c": "Single-line spillover", "FG.5": "Text-only pages", "C.3": "Reference count",
            "AP.4": "Cross-references", "C.7": "Bibliography keys", "SUB.1": "Final page usage",
        }.get(key, title)
        criterion = {
            "S.2": f"Review paragraphs outside 3–{24 if paper.is_two_col else 12} lines",
            "L.1": "Review phrases with a shorter equivalent",
            "L.2": "Review unsupported claims of novelty or importance",
            "L.9": "Look for a definition next to the first use",
            "L.10": "Check punctuation after abbreviated examples",
            "LA.1a": "Review final lines of 1–2 words or 3 words below 30% of the local width",
            "LA.1b": "Review split words on short final lines",
            "LA.1c": "Review an isolated final line on the next page",
            "FG.5": "Review two or more successive text-only pages",
            "FG.contrast": "Rendered contrast ≥4.5:1",
            "LY.page_widow": "Review a single continuation line at the top of a page",
            "LY.dangling_cite": "Review isolated citations or parentheses",
            "FG.shadow_gradient": "Check shading or offset translucent shapes",
            "FG.raster_wrapped": "Inspect image-only artwork at print size",
            "C.3": "Review bibliographies with fewer than 35 entries",
        }.get(key, "0 confirmed errors" if hard else x.get("criterion", "Review each occurrence"))
        if key.startswith(("LA.", "L.", "S.2", "FG.5")) and len(locations) > 1:
            first = f"{len(locations)} locations"
        row = check(key, title, status, first, why, where, criterion, hard=hard)
        if urgent:
            row["priority"] = "High"
        yield row


def semantic_checks(sem, refs):
    hits = sem["caption_hits"]
    main_count = sem["main_caption_stack_count"]
    status, criterion = band(main_count, refs["caption_stacks"], upper=True, tight=True)
    yield check(
        "semantic_caption_noun_stack",
        "Compound nouns in captions",
        STATUS[status],
        f"Stacks of ≥4 components · main {main_count} · appendix {len(hits) - main_count}",
        "Readers may need to unpack several modifiers to identify the subject.",
        " · ".join(hits) or "Figure and table captions",
        "Main captions only · " + criterion,
    )
    titles = {
        "spacy_passive_pct": "Passive verbs",
        "spacy_verb_mattr50": "Verb variety",
        "spacy_inanim_trans_pct": "Transitive verbs with non-person subjects",
    }
    for x in sem["comparisons"]:
        ref = x["reference"]
        yield check(
            x["key"],
            titles[x["key"]],
            STATUS[x["status"]],
            f"{x['value']:.3g}{'%' if x['key'].endswith('_pct') else ''} (P{x['percentile']:.1f}, n={ref['n']})",
            x["why"],
            x["localization"],
            x["criterion"],
        )


def collect(result, paper, refs, venue, tex=None):
    from .extensions import checks as extra_checks

    ts = result["text_stats"]
    checks = []
    if ts["status"] == "OK":
        checks.extend(writing_checks(paper, ts, tex))
        if paper.parse_integrity_ok:
            from .reading import reading_checks
            from .referents import referent_checks

            checks.extend(reading_checks(paper, ts["slice"], result["paper"]["sha256"]))
            checks.extend(referent_checks(paper))
            checks.extend(extra_checks(paper, result, "density"))
        values, evidence = measure_sections(paper, tex)
        result["raw_metrics"]["sections"] = values
        if "Conclusion" in values:
            counts = refs["nlp"]["conclusion_paragraphs"]["sorted_values"]
            one = counts.count(1)
            evidence["Conclusion"] += f" · One paragraph in {one}/{len(counts)} NLP conclusions ({one/len(counts):.0%})"
        checks.extend(section_checks(values, evidence, refs[ts["slice"]]))
        checks.extend(framing_checks(paper, refs["local"]["table_performance"]))
    if paper.parse_integrity_ok and "figure" in result["pillars_enabled"]:
        from .craft import craft_checks
        from .table_layout import measure_tables

        checks.extend(craft_checks(paper))
        checks.extend(visual_checks(paper))
        from .visual_checks import checks as printed_checks

        checks.extend(printed_checks(paper, result))
        checks.extend(extra_checks(paper, result, "printed"))
        tables = measure_tables(paper)
        if tables:
            checks.append(table_layout_check(tables, refs["table_layout"], result["paper"]["sha256"]))
            result["raw_metrics"]["table_layout"] = tables
    if refs and paper.parse_integrity_ok and {"figure", "writing"}.intersection(result["pillars_enabled"]):
        checks.extend(local_checks(paper, result, refs, venue))
    checks.extend(fixed_checks(result, paper))
    sem = result["semantic"]
    if sem and sem["status"] == "OK":
        checks.extend(semantic_checks(sem, refs[ts["slice"]]))
        checks.extend(pattern_checks(result, paper))
    return sorted(
        checks, key=lambda x: (x["status"] == GOOD, x["priority"] == "Mid", ORDER.index(x["status"]))
    )


def section_checks(values, evidence, refs):
    deviation = imbalance(values, refs)
    if deviation is not None:
        ranks = {k: distribution(values[k], refs[k]["sorted_values"])["percentile"]
                 for k in BALANCE_ROLES if k in values and k in refs}
        ref = refs["section_imbalance"]
        status, rule = band(deviation, ref, upper=True, tight=True)
        yield check(
            "SEC.balance",
            "Major section shares",
            STATUS[status],
            f"Maximum deviation from the median: {deviation:g}×",
            "Section length affects how quickly readers reach the evidence.",
            " · ".join(f"{k} {values[k]:.2f}% (P{rank:.1f}, n={refs[k]['n']})" for k, rank in ranks.items()),
            f"{rule} for the largest distance from P50 divided by the distance to P15 below or P85 above (leave-one-out, n={ref['n']})",
        )
    if "Conclusion" in values and "Conclusion" in refs:
        ref = refs["Conclusion"]
        status, rule = band(values["Conclusion"], ref, tight=True)
        yield check(
            "SEC.conclusion",
            "Conclusion length and pacing",
            STATUS[status],
            evidence["Conclusion"],
            "A concise conclusion helps readers identify the main takeaway.",
            "Main conclusion",
            f"Body share only (%, n={ref['n']}) · {rule}",
        )

    def evaluate(keys, *, tight=True):
        results = []
        for key in keys:
            if key in values and key in refs:
                ref = refs[key]
                status, rule = band(values[key], ref, upper=True, tight=tight)
                label = key.replace("_", " ")
                results.append((STATUS[status], f"{label} (n={ref['n']}) {rule}"))
        return results

    def worst(rows):
        return min((row[0] for row in rows), key=ORDER.index)

    def criteria(rows):
        return " · ".join(row[1] for row in rows)

    rw = evaluate(["rw_distinct"])
    if rw:
        yield check(
            "SEC.rw_distinct_cites",
            "Distinct works in Related Work",
            worst(rw),
            f"{values['rw_distinct']} distinct works ({evidence['rw']})",
            "A long list can obscure the closest comparison.",
            evidence["Related Work"],
            criteria(rw),
        )
    notes = evaluate(["footnote_count", "footnote_share"], tight=False)
    if notes:
        yield check(
            "SEC.footnotes",
            "Footnote footprint",
            worst(notes),
            f"{values['footnote_count']} marked notes, {values['footnote_share']:.2f}% of body words",
            "Frequent notes can interrupt the argument.",
            ", ".join(evidence["notes"].split(", ")),
            criteria(notes),
        )


def framing_checks(paper, table_ref):
    from .framing import framing, spelled_folds
    from .discourse import results_placement

    folds = list(spelled_folds(paper))
    if folds:
        yield check(
            "LEX.spelled_fold",
            "Spelled-out multipliers",
            IMPROVE,
            counted(folds, "multiplier"),
            "Digits make ratios easier to compare.",
            " · ".join(folds),
            "Review fivefold through tenfold, including hyphenated forms, outside cross-validation.",
        )

    missing, table_gap, rare, quotes, combined = framing(paper)
    flag = len(missing) >= 4 or any(x.startswith("result(s)") for x in missing)
    details = ", ".join(missing) or "All six present"
    if table_gap:
        n = table_ref["n"]
        details += (f" · No performance in table captions "
                    f"({n - table_ref['present']}/{n} early papers with table captions also omit it)")
    yield check(
        "LEX.pre2023_missing",
        "Common framing words",
        IMPROVE if flag else GOOD,
        f"{len(missing)}/6 missing in body prose · {details}",
        "Literal word choices vary by era and topic. Use these frequencies as context.",
        "2020–2022 document frequencies · " + results_placement(paper),
        "Review missing result(s) or ≥4 absent body terms. Captions are descriptive.",
    )
    yield check(
        "LEX.modern_overused",
        "Rare framing words",
        IMPROVE if rare else GOOD,
        counted(rare, "matching sentence"),
        "The adverb can leave the intended distinction implicit.",
        " · ".join(rare) or "Body prose",
        "Review any use of cleanly (0/102 in 2020–2022 prose)",
    )
    if paper.abstract_text.strip():
        yield check(
            "LEX.abstract_framing",
            "Abstract evaluation language",
            IMPROVE if quotes else GOOD,
            counted(quotes, "matching sentence"),
            "A string of results can obscure the main contribution.",
            " · ".join(quotes) or "Abstract",
            "Review percentages (18/149) or “We evaluate” (6/149), both 1/149",
        )
    if paper.sections:
        yield check(
            "SEC.heading_style",
            "Combined closing heading",
            IMPROVE if combined else GOOD,
            counted(combined, "combined heading"),
            "Readers often look for a short conclusion.",
            " · ".join(combined) or "Main headings",
            "Review Conclusion and Discussion in either order (6/149 overall, 1/34 NLP)",
        )


def table_layout_check(tables, reference, digest):
    from .table_layout import compare_tables, describe_table

    compare_tables(tables, reference, digest)
    count = sum(bool(t["reasons"]) for t in tables)
    n = tables[0]["reference"]["ink_pct"]["n"]
    return check(
        "TB.layout_density",
        "Table placement and density",
        IMPROVE if count else GOOD,
        f"{count}/{len(tables)} to inspect · {n} reference tables",
        "Page turns can separate a claim from its evidence. A large, dark table can be hard to scan.",
        "\n".join(map(describe_table, sorted(tables, key=lambda t: not t["reasons"]))),
        "Review |Δ| ≥2 pages (table − first mention within the same zone), height and area both >P95, "
        "or ink >P95 with area >P75. Sizes relative to the text block.",
    )


def visual_checks(paper):
    from .visuals import visuals

    widths, focus, differences = visuals(paper)
    if widths:
        full = sum(x == "full" for x, _ in widths)
        single = sum(x == "single" for x, _ in widths)
        yield check(
            "FG.full_width_only",
            "Full-width figures",
            IMPROVE if full == len(widths) else GOOD,
            f"{single} single, {full}/{len(widths)} full ({full / len(widths):.1%})",
            "All-wide figures can limit placement options. The reference median is 25%. Only 2/28 NLP papers with ≥3 figures use all-wide figures.",
            " · ".join(x for _, x in widths),
            "Review 100% full with ≥2 figures in two columns (7/60). Ink span ≤55% single, >60% full.",
        )
    if any(t.zone in ("main_core", "appendix") for t in paper.tables):
        yield check(
            "TB.multi_theme",
            "Table focus",
            IMPROVE if focus else GOOD,
            f"{counted(focus, 'table')} to inspect",
            "Different units and header bands can divide the reader’s attention.",
            " · ".join(focus) or "Tables",
            "Review ≥4 metric families, repeated or switched headers or stacked (a)/(b) panels",
        )
    if differences:
        yield check(
            "TERM.label_consistency",
            "Metric labels",
            IMPROVE,
            counted(differences, "label difference"),
            "Readers may interpret changed labels as different measures.",
            " · ".join(differences),
            "Review changed outcome nouns for the same header prefix or variant labels for the same budget",
        )


def pattern_checks(result, paper):
    from .patterns import DESCRIPTIONS, NEW, evaluate, reference, structure, visuals
    from .proofreading import proofread, vectors
    from .discourse import ARC, arc_comparison

    coverage = result["coverage"]
    refs = reference(coverage["slice"], coverage["slice_n"])
    measurements = result["semantic"]["patterns"] | structure(paper) | proofread(paper)
    if "figure" in result["pillars_enabled"]:
        measurements.update(visuals(paper) | vectors(paper.tables))
    arcs = result["semantic"].pop("arc_profile")
    digest = result["paper"]["sha256"]
    early_rows = [r for r in refs if r["year"] < 2023] if coverage["slice"] == "all" else refs
    peers = [r["arcs"] for r in early_rows if r["sha256"] != digest and r["arcs"]]
    if arcs and len(peers) >= 2:
        measurements[ARC], arc_sample = arc_comparison(arcs, peers)
    for key, (value, detail) in measurements.items():
        result["raw_metrics"][key] = value
        # New features and the caption comparison use the historical pool. In the
        # pooled 2020-23 sample P10 is zero, so no lower tail is observable.
        early = coverage["slice"] == "all" and (key in NEW or key == "capvoice.both_reference_rate")
        sample = [r["values"][key] for r in refs if key in r["values"]
                  and (not early or r["year"] < 2023)
                  and r["sha256"] != result["paper"]["sha256"]]
        if key == ARC:
            sample = arc_sample
        if not sample:
            continue
        status, criterion = evaluate(key, value, sample)
        if early:
            criterion += " (2020–22)" if key in NEW else " (2020–22 captions)"
        title, why, advice = DESCRIPTIONS[key]
        row = check(key, title, STATUS[status], f"{value:.6g}", why, detail, criterion)
        row["suggestion"] = advice
        yield row
