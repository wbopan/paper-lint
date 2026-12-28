"""Reader-facing explanations and evidence. Fixed rules have no invented ranks."""

import re

import numpy as np


def distribution(value, sample):
    arr = np.asarray(sample, dtype=float)
    result = {f"p{n}": float(v) for n, v in zip((5, 50, 75, 90, 95), np.percentile(arr, [5, 50, 75, 90, 95]))}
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
    if "paren" in key or "tail" in key:
        return "Qualifiers can interrupt a claim or change its meaning after readers have already interpreted it."
    if group == "terms_code":
        return (
            "Readers may lose track of which names refer to the same object."
            if not low
            else "Readers need stable, recognizable terms for recurring technical objects."
        )
    if "caption" in key:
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
    if "coherence" in key or "jumpy" in key or "echo" in key:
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
    if "word" in key or "article" in key or "det_" in key or "aux_" in key:
        return "Readers rely on grammatical cues to distinguish established objects from new ones and see how they relate."
    if "sent" in key or "para" in key:
        return "Sentence and paragraph boundaries signal where readers can pause and integrate a claim."
    return "Repeated clause patterns can flatten the distinction between a claim, its reason and its qualification."


def locate(row, paper, evidence, body):
    k = row["key"]
    if k.startswith("abstract"):
        return "p.1 Abstract · " + paper.abstract_text[:150]
    if k.startswith("intro_") and body:
        return f"p.{body[0].page_start} Introduction"
    if k.startswith("table_num_echo") and evidence.get("table_echo_sentences"):
        x = evidence["table_echo_sentences"][0]
        return f"p.{x['page']} {x['quote']}"
    if k.startswith("ref_") or k == "total_references":
        return f"References, p.{paper.ref_start_page or paper.n_pages}"
    if k.startswith(("fig_", "caption", "table", "tab_", "main_fig", "main_tab")):
        kind = "table" if "tab" in k else "figure"
        caps = [c for c in paper.captions if c.zone == "main_core" and (c.kind == kind or "caption" in k)]
        if caps:
            return ", ".join(f"{c.kind} {c.num} p.{c.page}" for c in caps)
    for pattern, field in [
        ("word_lm", "top_surprising_sents"),
        ("comma_pivot", "comma_pivot_samples"),
        ("without", "without_samples"),
        ("because", "because_open_samples"),
        ("tail", "tail_tackon_samples"),
        ("concept", "top_concept_overload_sentences"),
        ("num|scoreboard", "top_number_burst_sentences"),
        ("coherence|jumpy", "jumpy_paragraphs"),
        ("hotspot", "sentence_hotspots"),
    ]:
        if re.search(pattern, k) and evidence.get(field):
            x = evidence[field][0]
            return f"p.{x.get('page', '?')} {x.get('source_loc', '')} {x.get('quote', '')}"
    if not body:
        return "Main body"
    if k.startswith(("intro", "method", "eval", "rw_")):
        section = "related" if k.startswith("rw_") else k.split("_")[0]
        matches = [p for p in body if section in p.section.lower()]
        if matches:
            return f"p.{matches[0].page_start} {matches[0].section}"
    if "cite" in k:
        hits = [p for p in body if re.search(r"\[\d|\b(?:19|20)\d\d\b|\(\d+\)", p.text)]
        if hits:
            return f"p.{hits[0].page_start} {hits[0].section} {hits[0].text[:150]}"
    for pattern, field in [
        ("acronym", "unexplained_acronyms"),
        ("hyphen", "top_hyphen_compounds"),
        ("bold", "inline_bold_sample"),
        ("mono", "mono_tokens_sample"),
        ("code", "code_idents_sample"),
        ("tfidf", "core_term_variants"),
        ("bigram", "top_unseen_bigrams"),
        ("triadic", "triadic_list_sample"),
        ("modifier", "modifier_stack_samples"),
        ("spelled_frac", "spelled_frac_sample"),
        ("stat_clutter", "stat_clutter_sample"),
    ]:
        if re.search(pattern, k) and evidence.get(field):
            x = evidence[field][0]
            if isinstance(x, dict):
                x = x.get("acronym") or x.get("head") or x.get("phrase")
            elif isinstance(x, (tuple, list)):
                x = x[0]
            if isinstance(x, str) and x:
                for p in body:
                    if x.lower() in p.text.lower():
                        return f"p.{p.page_start} {p.section} · {x}"
    return f"Main prose pp.{body[0].page_start}–{body[-1].page_end} (aggregate)"


def annotate(result, paper):
    ts = result["text_stats"]
    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    scope = ts["slice"]
    checks = []
    compared = {x["key"]: x for x in ts["comparisons"]}
    links = {
        "S.3": "abstract_words",
        "C.3": "total_references",
        "IN.uncited_body": "cites_per_1000w",
        "IN.boilerplate_padding": "prose_zlib_2k",
        "W.low_complexity_prose": "prose_zlib_2k",
    }

    def attach(item, metric):
        if metric in compared:
            x = compared[metric]
            item.update(value=x["value"], reference=x["reference"], percentile=x["percentile"], metric=metric)

    def add(item, rule, category, location, criterion, level="INFO"):
        item.update(
            tier=item.get("severity", level),
            slice=scope,
            criterion=criterion,
            why=REASONS.get(
                category, "Readers need a complete and consistently formatted paper to evaluate the evidence."
            ),
            localization=location or f"pp.1–{paper.n_pages}",
            value=item.get("value", item.get("message", item.get("quote", rule))),
            reference=item.get("reference"),
            percentile=item.get("percentile"),
        )
        checks.append(dict(item, rule=rule))

    for x in result["zlab"]["findings"]:
        attach(x, links.get(x["rule"]))
        add(
            x,
            x["rule"],
            x["category"],
            " ".join(filter(None, [x.get("location"), x.get("search")])),
            x["rule"] + " · " + (x["message"] if x.get("metric") else x["category"]),
        )
    fl = result["figlint"]
    for f in fl["figures"]:
        loc = " ".join(filter(None, [f.get("label"), f.get("rel_path"), f.get("source_loc")]))
        for x in f.get("zlab_fig_flags", []):
            add(x, x["rule"], "Figure/Table", loc, x["rule"])
        for x in f.get("outside_metrics", []):
            x.update(percentile=x["pct"], reference={k: x[k] for k in ("p5", "p10", "p50", "p90", "p95")})
            add(
                x,
                x["col"],
                x["dim"],
                loc,
                x["side"] + " tail of P10–P90",
                "INFO" if f["zone"] == "appendix" else "WARN",
            )
            x["slice"] = checks[-1]["slice"] = f["ftype"]
    for x in fl.get("consistency_flags", []):
        add(x, x["rule"], "Figure/Table", "Main figures", x["rule"])
    ev = ts["evidence"]
    for name, items in ev.items():
        if not isinstance(items, list):
            continue
        for x in items:
            if not isinstance(x, dict):
                continue
            loc = " ".join(
                str(v)
                for v in [
                    x.get("source_loc"),
                    f"p.{x['page']}" if x.get("page") else "",
                    x.get("section"),
                    x.get("quote") or x.get("context") or x.get("head") or x.get("phrase"),
                ]
                if v
            )
            rule = x.get("rule", name)
            if x.get("target"):
                loc = x["target"] + " " + loc
            if name == "sentence_hotspots":
                x["value"] = x["score"]
                criterion = "Combined score ≥3 · " + ", ".join(x["tags"])
            else:
                criterion = x.get("message", name.replace("_", " "))
                x["value"] = (
                    x.get("message")
                    or {
                        k: v
                        for k, v in x.items()
                        if k not in ("source_loc", "source_conf", "quote", "section", "page")
                    }
                    or x.get("quote")
                )
            attach(x, links.get(rule))
            cat = (
                "Figure/Table"
                if "table" in name or "cap" in name
                else ("Integrity" if rule.startswith("IN.") else "Language")
            )
            add(x, rule, cat, loc, criterion)
            if cat == "Language":
                x["why"] = checks[-1]["why"] = writing_reason(
                    name, "numbers" if "num" in name else "prose_ai", "HIGH"
                )
    locations = {x["key"]: locate(x, paper, ev, body) for x in ts["comparisons"]}
    for rows in [ts["comparisons"], *ts["slice_comparisons"].values()]:
        for x in rows:
            x["localization"] = locations.get(x["key"], x["localization"])
    result["diagnostics"] = (
        checks + result["layout_findings"] + [x for x in ts["comparisons"] if x["status"] != "PASS"]
    )
