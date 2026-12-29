"""Bounded locations for individual matches and descriptive breakdowns for rates."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace
from statistics import mean
from itertools import islice

from .writing_lint import stats

POINT = {
    "sent_num_burst_rate", "sent_num_max", "para_num_max", "para_num_burst_rate",
    "para_open_2num_pct", "sent_concept_overload_pct", "abs_concl_num_overlap",
    "contrastive_frame_per_1000w", "triadic_list_per_1000w", "modifier_stack_per_1000w",
    "stat_clutter_per_1000w", "scoreboard_per_1000w", "prose_table_echo_per_1000w",
    "table_num_echo_pct",
}
CONNECTIONS = {"para_local_coherence", "para_jumpy_pct", "echo_delta_pct"}
ATTRIBUTED = CONNECTIONS | {
    "cover.eval_absent", "capref.figure_all_initial",
    "explicit_example_share",
    "unseen_bigram_per_1000w", "unseen_rep_bigram_per_1000w", "func_word_alpha_pct",
    "of_prep_share_pct", "fw_bigram_sim_pct", "infinitive_to_per_1000w",
    "first_person_we_per_1000w", "copula_sent_pct", "aux_modal_alpha_pct",
    "sec_func_word_min", "sec_num_density_max", "para_func_word_p10", "para_func_word_iqr",
    "passive_be_per_1000w", "LEX.pre2023_missing",
}
GLOBAL = {
    "body_nn100", "fit.f_scatter", "seq.wide", "place.mix_run",
    "LY.zero_footnotes", "LY.para_height_uniform", "sw.drift",
    "port.cli_syn_hv", "arc.cli_1000_pre_peer_missing", "compare.recovered_notheory_any",
    "choice.Body.literal.mw", "mark.body_possible",
    "reader_cue_sent_pct", "clause_openers", "common_word_gap", "type.italic_peak60",
    "capvoice.both_reference_rate", "rh.spread_fig", "tbl.multiple_markbold",
    "SEC.balance", "SEC.conclusion", "SEC.footnotes", "SEC.rw_distinct_cites",
    "IN.boilerplate_padding", "W.low_complexity_prose", "C.3",
}


def scope(key, writing=False):
    if key in ATTRIBUTED or key.startswith("spacy_"):
        return "section_attribution"
    if key in GLOBAL or (writing and key not in POINT):
        return "document"
    return "point"


def section(title, top=False):
    match = re.match(r"\d+" if top else r"\d+(?:\.\d+)*", title or "")
    return "§" + match[0] if match else title or "Unnumbered"


def frequencies(counter, limit=5):
    return ", ".join(f"{label} ({n})" for label, n in counter.most_common(limit))


def verb_summary(verbs):
    """Use the same denominators as semantic_lint.model.measure."""
    groups = defaultdict(list)
    for v in verbs:
        groups[section(v["sec"], top=True)].append(v)
    summaries = {}
    for key, field in (("spacy_passive_pct", "passive"), ("spacy_inanim_trans_pct", "trans")):
        rates, labels = [], Counter()
        for name, items in groups.items():
            population = [v for v in items if field == "passive" or v["inanim"]]
            if not population:
                continue
            hits = [v for v in population if v[field]]
            n, total = len(hits), len(population)
            rates.append((n / total, f"{name} {n / total:.1%} ({n}/{total})"))
            for v in hits:
                label = v["verb"].lower() if field == "passive" else f"{v['subject'].lower()} → {v['lemma']}"
                labels[label] += 1
        what = "Passive forms" if field == "passive" else "Subject → verb lemma"
        summaries[key] = ("Highest shares " + ", ".join(s for _, s in sorted(rates, reverse=True)[:3])
                          + f" · {what} " + (frequencies(labels) or "none"))

    lemmas = Counter(v["lemma"] for v in verbs)
    repeated = Counter({w: n for w, n in lemmas.items() if n > 1})
    windows = []
    for name, items in groups.items():
        words = [v["lemma"] for v in items]
        if len(words) >= 50:
            windows.append((mean(len(set(words[i:i+50])) / 50 for i in range(len(words)-49)), name))
    peak = "No section with 50 verbs"
    if windows:
        value, name = max(windows)
        peak = f"Highest MATTR-50 {name} {value:.3f}"
    summaries["spacy_verb_mattr50"] = (
        f"{peak} · {len(lemmas)-len(repeated)}/{len(lemmas)} lemmas used once · "
        f"Repeated {frequencies(repeated) or 'none'}"
    )
    return summaries


def section_metrics(paper, evidence, tex):
    """Reuse the existing rate definitions. Keep whole-paper IDF and LM exclusion."""
    groups = defaultdict(list)
    for p in paper.paragraphs:
        if p.zone == "main_core":
            groups[section(p.section, top=True)].append(p)
    result = defaultdict(dict)
    scores = defaultdict(list)
    for r in evidence.get("paragraph_scores", []):
        scores[section(r["section"], top=True)].append(r["score"])
    for name, paragraphs in groups.items():
        part = replace(paper, paragraphs=paragraphs, tables=[], captions=[], figure_regions=[])
        values = stats.extract_text_metrics(part, tex)["metrics"]
        if len(paragraphs) < 2:
            values.pop("para_words_std")
        if sum(len(stats.split_sentences(p.text)) for p in paragraphs) < 2:
            values.pop("sent_len_std")
            values.pop("sent_len_cv")
        if scores[name]:
            values["para_local_coherence"] = mean(scores[name])
            values["para_jumpy_pct"] = 100 * mean(x < .05 for x in scores[name])
        lm = [pair for title, pair in evidence.get("section_lm", {}).items() if section(title, top=True) == name]
        if lm:
            values["word_lm_h2"] = sum(s for s, _ in lm) / sum(n for _, n in lm)
        for key, value in values.items():
            if key == "mattr_100" and values["main_words"] < 100:
                continue
            if math.isfinite(value):
                result[key][name] = value
    return result


def point_matches(key, value, paper, evidence):
    if key == "abs_concl_num_overlap":
        shared = evidence.get("abs_concl_shared_numbers", [])
        if shared:
            yield "Shared numbers **" + ", ".join(shared) + "**"
            for lines in evidence["abs_concl_lines"].values():
                yield from lines[:2]
        return
    style = paper.citation_style
    opts = dict(max_ref_num=paper.n_references if paper.n_references >= 5 else 120,
                ref_numbers=paper.ref_numbers, natbib_num_style=evidence.get("natbib_num_style", ""))
    pattern = {
        "triadic_list_per_1000w": stats.TRIADIC_LIST_RE,
        "contrastive_frame_per_1000w": stats.CONTRASTIVE_FRAME_RE,
        "stat_clutter_per_1000w": stats.STAT_CLUTTER_RE,
        "scoreboard_per_1000w": stats.SCOREBOARD_RE,
    }.get(key)
    positions = Counter()
    for p in paper.paragraphs:
        if p.zone != "main_core":
            continue
        positions[p.section, p.page_start] += 1
        loc = f"{section(p.section)} p.{p.page_start} ¶{positions[p.section, p.page_start]}"
        if pattern or key == "modifier_stack_per_1000w":
            clean = stats.strip_citations_for_num_count(p.text, style, **opts)[0]
            matches = (m[0].strip() for m in pattern.finditer(clean)) if pattern else stats.find_modifier_stacks(clean)
            for phrase in matches:
                yield f"{loc} **{phrase}**"
            continue
        sentences = stats.split_sentences(p.text)
        if key.startswith("para_num"):
            sentences = [p.text]
        elif key == "para_open_2num_pct":
            sentences = sentences[:1]
        for i, sent in enumerate(sentences, 1):
            here = loc if key.startswith("para_num") else f"{loc} s.{i}"
            if key == "sent_concept_overload_pct":
                terms = stats.count_sentence_concepts(sent, style, set(p.mono_tokens))
                if len(terms) >= 4:
                    spans = []
                    for term in terms[:6]:
                        text = term.split(":", 1)[1]
                        match = re.search(r"(?<!\w)" + re.escape(text), sent, re.I)
                        spans.append(match[0] if match else text)
                    yield here + " **" + ", ".join(spans) + "**"
                continue
            nums = (stats.count_data_numbers(sent, style, max_ref_num=paper.n_references)
                    if key == "para_open_2num_pct" else stats.count_data_numbers(sent, style, **opts))
            if "echo" in key:
                for table in paper.tables:
                    if table.zone == "main_core" and table.n_cells >= 4:
                        hits = [x for x in nums if set(stats._normalize_nontrivial_nums([x])) & set(table.numeric_values)]
                        if hits:
                            yield f"{here} **{', '.join(hits[:6])}** ↔ Table {table.caption_num} p.{table.page}"
            else:
                threshold = {"para_num_burst_rate": 10, "para_open_2num_pct": 2,
                             "sent_num_burst_rate": 4}.get(key, value)
                if nums and len(nums) >= threshold:
                    yield f"{here} {len(nums)} numbers **{', '.join(nums[:6])}**"


def locate(row, paper, evidence, sections):
    key, value = row["key"], row["value"]
    if key in POINT:
        if not value:
            return "No matches"
        matches = point_matches(key, value, paper, evidence)
        return " · ".join(islice(matches, 5 if key == "abs_concl_num_overlap" else 4)) or "No exact location recovered"
    if key.startswith("unseen_"):
        pairs = [f"{x['phrase']} ({x['count']})" for x in evidence.get("top_unseen_bigrams", [])
                 if key == "unseen_bigram_per_1000w" or x["count"] >= 2]
        return "Top unseen pairs " + (", ".join(pairs[:8]) or "none")
    if key in evidence.get("section_extrema", {}):
        return "Top-level " + section(evidence["section_extrema"][key], top=True)
    parts = []
    if key in ATTRIBUTED or key in {
        "word_lm_h2", "mattr_100", "sent_len_mean", "sent_len_std", "sent_len_cv",
        "para_words_mean", "para_words_std", "short_sent_frac", "long_sent_frac", "short_para_frac",
    }:
        rates = sections.get(key, {})
        if rates:
            order = sorted(rates, key=lambda k: -abs(rates[k] - value))
            label = "Section values farthest from overall"
            if key in CONNECTIONS:
                order = sorted(rates, key=rates.get, reverse=key == "para_jumpy_pct")
                label = "Highest jump rates" if key == "para_jumpy_pct" else "Lowest section values"
            unit = "%" if key.endswith(("_pct", "_frac", "_alpha_pct")) else ""
            if key == "echo_delta_pct":
                unit = " pp"
            parts.append(label + " " + ", ".join(f"{k} {rates[k]:.4g}{unit}" for k in order[:2]))
        elif key in ATTRIBUTED:
            parts.append("Insufficient section data")
    if key in CONNECTIONS:
        low = sorted(evidence.get("paragraph_scores", []), key=lambda r: r["score"])[:2]
        if low:
            parts.append("Lowest TF-IDF cohesion " + ", ".join(
                f"{section(r['section'])} p.{r['page']} ¶{r['paragraph']} ({r['score']:.3f})" for r in low))
    return " · ".join(parts)
