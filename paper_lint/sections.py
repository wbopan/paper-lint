"""Main-text section measurements and PDF footnote estimates."""

import itertools
import re
from collections import defaultdict

import numpy as np
import pymupdf

from .layout import prose_end_page

RELATED = re.compile(
    r"\b(?:related works?|prior works?|background and related|literature review)\b", re.IGNORECASE
)
BALANCE_ROLES = ("Introduction", "Related Work", "Method", "Experiments")


def imbalance(values, refs):
    """Maximum share deviation in units of the corresponding side of P15–P85."""
    distances = []
    for key in BALANCE_ROLES:
        if key in values and key in refs:
            ref = refs[key]
            delta = values[key] - ref["p50"]
            edge = ref["p85"] if delta >= 0 else ref["p15"]
            distances.append(abs(delta / (edge - ref["p50"])))
    return round(max(distances), 4) if distances else None


def balance_sample(papers):
    """Score each paper against the other papers with the same section."""
    samples = {key: [p[key] for p in papers if key in p] for key in BALANCE_ROLES}
    scores = []
    for paper in papers:
        refs = {}
        for key, sample in samples.items():
            if key in paper:
                others = sample.copy()
                others.remove(paper[key])
                lo, mid, hi = np.percentile(others, [15, 50, 85])
                refs[key] = {"p15": lo, "p50": mid, "p85": hi}
        scores.append(imbalance(paper, refs))
    return scores


def role(title):
    if RELATED.search(title):
        return "Related Work"
    if re.search(r"\b(conclu\w*|summary and future)\b", title, re.IGNORECASE):
        return "Conclusion"
    if re.search(r"\bintroduction\b", title, re.IGNORECASE):
        return "Introduction"
    if re.search(
        r"\b(evaluation protocol|benchmarks?|framework|architecture|harness)\b", title, re.IGNORECASE
    ):
        return "Method"
    if re.search(
        r"experiment|evaluation|empirical|ablation|case stud|finding|(?<!main )results|downstream",
        title,
        re.IGNORECASE,
    ):
        return "Experiments"
    if re.search(
        r"\b(methods?|methodology|approach|algorithms?|models?|proposed|design)\b", title, re.IGNORECASE
    ):
        return "Method"


def citation_keys(paper, text):
    labels = re.findall(r"\b[A-Z][A-Za-z+]{1,18}\d\d[a-z]?\b", " ".join(re.findall(r"\[[^\]]+\]", text)))
    if len(labels) > 2:
        return set(labels)
    if paper.citation_style == "author_year":
        keys = set()
        for m in re.finditer(r"(?<!\d)(?:19|20)\d\d[a-z]?(?!\d)", text):
            author = re.search(
                r"([A-ZÀ-Þ][\w’'\-]+)(?: et al\.| (?:and|&) [A-ZÀ-Þ][\w’'\-]+)?[, ]*\(?\s*$",
                text[max(0, m.start() - 90) : m.start()],
            )
            keys.add((author[1] if author else "?") + m[0])
        return keys
    keys = set()
    for group in re.findall(r"\[([\d,; –\-]+)\]", text):
        for part in re.split("[,;]", group):
            ids = list(map(int, re.findall(r"\d+", part)))
            if ids and 0 < ids[0] <= ids[-1] <= 350 and ids[-1] - ids[0] <= 20:
                keys.update(range(ids[0], ids[-1] + 1))
    return keys


def continuation(a, b):
    if a.section != b.section:
        return False
    if a.text.rstrip().endswith("et al.") and re.match(r"^\(\d{4}", b.text):
        return True
    return (
        not b.is_list_item
        and not b.has_leadin_bold
        and (re.match(r"^(?:[a-z]|\(\d{4})", b.text.strip()) or a.text.endswith((",", ":")))
        and not re.search(r'[.!?][)”"]?$', a.text.strip())
    )


def footnotes(paper):
    """Count marked notes below short separator rules, excluding author blocks."""
    with pymupdf.open(paper.path) as doc:
        for i in range(prose_end_page(paper)):
            page = doc[i]
            h = page.rect.height
            rules = {
                (r.x0, r.y0, r.width)
                for d in page.get_cdrawings()
                if (r := pymupdf.Rect(d["rect"])).height < 1.3
                and 0.43 * h < r.y0 < 0.92 * h
                and (57 < r.width < 61 or 142 < r.width < 145 or 183 < r.width < 185)
            }
            if not rules:
                continue
            lines = [
                l["spans"]
                for block in page.get_text("dict", flags=0)["blocks"]
                for l in block["lines"]
                if l["spans"]
            ]
            for x, y, width in sorted(rules):
                edge = x + (242 if width < 59 else 223 if width < 100 else 465)
                col = sorted(
                    (
                        s
                        for s in lines
                        if x - 5 < s[0]["origin"][0] < edge and y + 1 < s[0]["origin"][1] < h * 0.926
                    ),
                    key=lambda s: s[0]["origin"][1],
                )
                marks = [
                    s[0]
                    for s in col
                    if -1 < s[0]["origin"][0] - x < 23
                    and 5.4 < s[0]["size"] < 7.6
                    and re.fullmatch(r"\d{1,2}|[∗†‡]" if i else r"\d{1,2}", s[0]["text"].strip())
                ]
                for j, mark in enumerate(marks):
                    end = marks[j + 1]["origin"][1] if j + 1 < len(marks) else h * 0.926
                    text = " ".join(
                        "".join(s["text"] for s in line if s != mark)
                        for line in col
                        if mark["origin"][1] - 0.5 <= line[0]["origin"][1] < end - 0.5
                    ).strip()
                    if not i and re.search(
                        r"University|Institute|Correspondence to|Equal contribution", text, re.IGNORECASE
                    ):
                        continue
                    text = re.sub(r"(https?://[^\s)]*[./_%-])\s+([\w/-])", r"\1\2", text)
                    if text:
                        yield i + 1, sum(bool(re.search(r"\w", w)) for w in text.split())


def measure_sections(paper, tex=None):
    def words(p):
        return len(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", p.text))

    body = [p for p in paper.paragraphs if p.zone == "main_core"]
    total = sum(map(words, body))
    if not total:
        return {}, {}
    heads = {}
    for h in paper.sections:
        if h["zone"] == "main_core" and (m := re.match(r"(\d+(?:\.\d+)*)\.?\s+", h["title"])):
            heads[m[1]] = h["title"]
    groups = defaultdict(list)
    titles = defaultdict(dict)
    for p in body:
        m = re.match(r"(\d+(?:\.\d+)*)", p.section)
        title = p.section
        if m:
            parts = m[1].split(".")
            ancestors = [heads.get(".".join(parts[:j]), "") for j in range(1, len(parts) + 1)]
            title = next((h for h in ancestors if RELATED.search(h)), ancestors[0])
        key = role(title)
        if key:
            groups[key].append(p)
            titles[key][title] = True
    values, evidence = {}, {}
    for key, paras in groups.items():
        n = sum(map(words, paras))
        if not n:
            continue
        count = len(paras) - sum(bool(continuation(a, b)) for a, b in itertools.pairwise(paras))
        values[key] = round(100 * n / total, 4)
        evidence[key] = (
            f"{', '.join(titles[key])} · {n} words, {values[key]:.2f}%, {count} para., {n / count:.1f} words/para."
        )
        if key == "Conclusion":
            values.update(conclusion_words=n, conclusion_paragraphs=count)
        if key == "Related Work":
            keys = {k for k, sec in tex.tex_main_cite_events if RELATED.search(sec)} if tex else set()
            evidence["rw"] = "TeX keys" if keys else "PDF labels or author/year estimate"
            values["rw_distinct"] = len(keys or citation_keys(paper, " ".join(p.text for p in paras)))
    notes = list(footnotes(paper))
    values.update(footnote_count=len(notes), footnote_share=round(100 * sum(n for _, n in notes) / total, 4))
    evidence["notes"] = ", ".join(f"p.{i} ({n} words)" for i, n in notes) or "Main pages"
    return values, evidence
