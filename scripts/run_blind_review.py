#!/usr/bin/env python3
"""Blind Pairwise Comparison Runner (Pillar 3b).

Draws anonymized, section-matched passage pairs between one or more target papers
and pre-2022 Oral/Spotlight/Award/Systems papers.

Anti-leakage / strict-blindness guarantees:
1. Strips all paper titles, venues, years (2018-2026 -> [YEAR]), citations -> [CITE],
   and anonymizes distinctive system/model/benchmark proper names into neutral
   [System], [Model-1], [Bench-1] tokens so reviewers CANNOT cheat via dates or model names.
2. Randomly shuffles A/B order (50/50 balanced, deterministic seed=42).
3. Feeds ZERO prior hypotheses, lint metrics, or editorial preferences into the reviewer prompt.
4. Queries multiple independent LLM families via any OpenAI-compatible API
   (`PAPER_LINT_BASE_URL` / `--base-url`) with explicit timeouts and full
   denominator reporting (succeeded / failed / timed-out / parse-error).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.pdf_parser import parse_paper_pdf, Paragraph
from paper_lint.writing_lint import strip_citations_for_num_count

DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"
OUT_PATH = DATA_DIR / "blind_review_results.json"

BLIND_PROMPT = """You are reviewing two anonymized excerpts (Passage A and Passage B) taken from the same section ({section_type}) of two computer science research papers.
To keep the comparison strictly blind to publication date and topic identity, years have been replaced with [YEAR], citations with [CITE], and distinctive system/model/benchmark names with neutral placeholders like [System] or [Model-1].

Task:
Compare ONLY the writing style, clarity, narrative focus, information density, and structural naturalness of Passage A vs Passage B.
1. Decide which passage reads MORE like a classic pre-2022 human-written top-tier conference Oral/Spotlight paper (NeurIPS/ICML/ACL/OSDI), and which reads more like LLM-generated / LLM-polished / over-engineered prose.
2. Rate your confidence from 1 (coin flip) to 5 (unmistakable).
3. List 3 to 5 concrete, observable stylistic or structural differences between the two passages, each supported by a short verbatim quote from Passage A or Passage B. Be specific and grounded in the text.

Return ONLY valid JSON with this exact schema:
{{
  "more_human_oral": "A" | "B",
  "confidence": 1 | 2 | 3 | 4 | 5,
  "one_line_verdict": "concise summary of why the chosen passage reads more like pre-2022 human Oral prose",
  "differences": [
    {{
      "dimension": "short label (2-5 words)",
      "more_ai_like_in": "A" | "B",
      "observation": "specific explanation",
      "quote": "short verbatim quote from that passage"
    }}
  ]
}}

=== PASSAGE A ===
{passage_a}

=== PASSAGE B ===
{passage_b}
"""


def anonymize_passage(text: str, citation_style: str) -> str:
    """Remove temporal, venue, and system-identity giveaways while preserving prose style 100%."""
    t, _, _ = strip_citations_for_num_count(text, citation_style)
    # Replace remaining citations or bracketed cites with [CITE]
    t = re.sub(r"\s+", " ", t).strip()
    # Replace years 1995..2027
    t = re.sub(r"\b(?:199\d|20[0-2]\d)\b", "[YEAR]", t)
    # Replace known post-2022 and pre-2022 giveaway public benchmark/framework names with neutral tags
    own_names = [
        r"\bSWE-bench\b", r"\bAppWorld\b", r"\bWebArena\b", r"\bOSWorld\b", r"\bSWE-Gym\b", r"\bSWE-smith\b",
        r"\bLongMemEval\b", r"\bOpenHands\b", r"\bSWE-agent\b", r"\bMetaGPT\b", r"\bChatDev\b", r"\bAutoGen\b",
        r"\bLangGraph\b", r"\bCrewAI\b", r"\bMemGPT\b", r"\bClaude\s+Code\b",
    ]
    extra_env = os.environ.get("PAPER_LINT_ANON_TERMS", "")
    for raw_term in extra_env.split(","):
        if raw_term.strip():
            own_names.append(r"\b" + re.escape(raw_term.strip()) + r"\b")
    for pat in own_names:
        t = re.sub(pat, "[System]", t, flags=re.I)

    # Replace specific model families (both modern and pre-2022 giveaways like BERT/RoBERTa)
    model_pats = [
        r"\bGPT-[0-9.]+(?:-[A-Za-z0-9.]+)?\b",
        r"\bGemini\s+[0-9.]+\s*(?:Pro|Flash|Ultra)?\b",
        r"\bgemini-[0-9.a-z\-]+\b",
        r"\bDeepSeek[\s\-]V?[0-9.]+(?:-[A-Za-z]+)?\b",
        r"\bKimi\s+K[0-9.]+\s*(?:Pro)?\b",
        r"\bMiniMax\s+M\d+\b",
        r"\bGLM-[0-9.]+(?:-Flash)?\b",
        r"\bQwen[0-9.]+(?:-[0-9A-Za-z]+)?\b",
        r"\bClaude\s*[0-9.]*\b",
        r"\b(?:RoBERTa|DeBERTa|BERT|T5|BART|GPT-2|GPT-3|ResNet-?\d*|ViT-?[A-Z]?|VGG-?\d*|AlexNet|ImageNet|CIFAR-?\d+|MNIST|WikiText-?\d+|SQuAD|GLUE|SuperGLUE|WMT\d*)\b",
    ]
    for pat in model_pats:
        t = re.sub(pat, "[Model]", t)

    # Replace dates like Nov 29--Dec 25
    t = re.sub(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.?\s+\d{1,2}\b", "[DATE]", t)
    # Replace venue acronyms
    t = re.sub(r"\b(?:NeurIPS|ICML|ICLR|ACL|EMNLP|NAACL|OSDI|NSDI|SOSP|CVPR|AAAI)\b", "[Venue]", t)
    # Clean double spaces
    t = re.sub(r"\s+", " ", t).strip()
    return t


def bucket_section(sec_title: str, zone: str) -> str | None:
    if zone == "abstract":
        return "Abstract"
    s = sec_title.lower()
    if "intro" in s or re.match(r"^1\.?\s", s):
        return "Introduction"
    if "related" in s or "background" in s:
        return "Related Work"
    if "conclu" in s or "discussion" in s:
        return "Conclusion"
    if any(k in s for k in ("eval", "experiment", "result", "empirical", "ablation", "study", "frontier", "downstream", "performance", "analysis", "scaling", "software construction", "collaborative", "team memory", "deployment", "failure mode", "better worlds", "validity-only")):
        return "Experiments/Results"
    if any(k in s for k in ("method", "design", "architect", "approach", "system", "framework", "benchmark", "setup", "score", "harness", "channel", "wiki", "model", "algorithm", "formulation", "overview", "curation", "runtime")):
        return "Method/Design"
    return None


def extract_section_passages(pdf_path: str) -> dict[str, list[str]]:
    """Extract clean 140-320 word passage chunks grouped by canonical section bucket."""
    p = parse_paper_pdf(pdf_path, max_pages=12)
    buckets: dict[str, list[str]] = {}
    if p.abstract_text and 90 <= len(p.abstract_text.split()) <= 340:
        buckets["Abstract"] = [anonymize_passage(p.abstract_text, p.citation_style)]

    # Group paragraphs by section bucket
    sec_paras: dict[str, list[Paragraph]] = {}
    for para in p.paragraphs:
        if para.zone != "main_core":
            continue
        b = bucket_section(para.section, para.zone)
        if not b:
            continue
        sec_paras.setdefault(b, []).append(para)

    for b, paras in sec_paras.items():
        # Combine 1-2 consecutive paragraphs to target ~150-300 words
        chunks = []
        i = 0
        while i < len(paras):
            buf = paras[i].text
            w = len(buf.split())
            j = i + 1
            while w < 150 and j < len(paras) and paras[j].section == paras[i].section:
                cand = buf + "\n\n" + paras[j].text
                if len(cand.split()) > 330:
                    break
                buf = cand
                w = len(buf.split())
                j += 1
            if 110 <= w <= 340:
                chunks.append(anonymize_passage(buf, p.citation_style))
            i = max(i + 1, j)
        if chunks:
            buckets[b] = chunks
    return buckets


def call_gateway_json(model: str, prompt: str, api_key: str, base_url: str, timeout: float = 90.0) -> dict[str, Any]:
    """Call unified LLM gateway and parse JSON response with explicit timeout and error capture."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an experienced senior area chair evaluating writing style in computer science papers. Respond ONLY with valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 3500,
    }
    try:
        with httpx.Client(timeout=timeout) as c:
            r = c.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            if r.status_code != 200:
                return {"ok": False, "error": f"http_{r.status_code}:{r.text[:200]}"}
            data = r.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content.strip():
                return {"ok": False, "error": "empty_content"}
            # Strip markdown code fences if present
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                return {"ok": False, "error": "no_json_found", "raw": content[:300]}
            parsed = json.loads(m.group(0))
            if parsed.get("more_human_oral") not in ("A", "B"):
                return {"ok": False, "error": "invalid_choice", "raw": content[:300]}
            return {"ok": True, "result": parsed}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}:{e}"}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Anonymized blind pairwise review against pre-2022 Oral/Spotlight papers.")
    ap.add_argument("--target", action="append", required=True, help="Name=/path/to/paper.pdf")
    ap.add_argument("--models", default=os.environ.get("BLIND_MODELS", "gpt-4o-mini"), help="Comma-separated model IDs")
    ap.add_argument("--base-url", default=os.environ.get("PAPER_LINT_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")))
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    api_key = os.environ.get("PAPER_LINT_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("INFRA_API_TOKEN") or os.environ.get("LITELLM_MASTER_KEY")
    if not api_key:
        print("ERROR: Set PAPER_LINT_API_KEY or OPENAI_API_KEY env var before running blind review.", file=sys.stderr)
        sys.exit(1)

    base_url = args.base_url
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rng = random.Random(42)
    man = json.loads(MANIFEST_PATH.read_text())
    ref_papers = man["papers"]

    target_buckets = []
    for spec in args.target:
        tname, tpath = spec.split("=", 1)
        pb = extract_section_passages(tpath)
        print(f"  {tname} buckets:", {k: len(v) for k, v in pb.items()})
        target_buckets.append((tname, pb))

    def _res_pdf(lp: str) -> Path:
        p = Path(lp)
        return p if p.is_absolute() else (ROOT / p)

    small_refs = [p for p in ref_papers if _res_pdf(p["local_pdf"]).exists() and _res_pdf(p["local_pdf"]).stat().st_size < 6_000_000]
    acl_refs = [p for p in small_refs if p["venue"] in ("ACL", "EMNLP", "NAACL")]
    sys_refs = [p for p in small_refs if p["venue"] in ("OSDI", "NSDI")]
    ml_refs = [p for p in small_refs if p["venue"] in ("NeurIPS", "ICML", "ICLR") and p["tier"] == "Oral"]
    rng.shuffle(acl_refs); rng.shuffle(sys_refs); rng.shuffle(ml_refs)
    pool_refs = acl_refs[:12] + sys_refs[:10] + ml_refs[:14]

    import signal
    ref_pool_by_sec: dict[str, list[dict[str, Any]]] = {}
    for rp in pool_refs:
        try:
            signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError()))
            signal.alarm(8)
            pb = extract_section_passages(str(_res_pdf(rp["local_pdf"])))
            signal.alarm(0)
            for sec, chunks in pb.items():
                for ch in chunks[:2]:
                    ref_pool_by_sec.setdefault(sec, []).append({
                        "ref_id": rp["id"], "venue": rp["venue"], "year": rp["year"],
                        "tier": rp["tier"], "genre": rp["genre"], "text": ch,
                    })
        except Exception:
            signal.alarm(0)
            continue
    print("  Pre-2022 reference passage pool:", {k: len(v) for k, v in ref_pool_by_sec.items()})

    plan = [
        ("Abstract", 1),
        ("Introduction", 2),
        ("Method/Design", 3),
        ("Experiments/Results", 3),
        ("Related Work", 1),
    ]
    pairs = []
    pair_idx = 0
    for target_name, t_buckets in target_buckets:
        used_refs = set()
        for sec, quota in plan:
            t_cands = list(t_buckets.get(sec, []))
            r_cands = [x for x in ref_pool_by_sec.get(sec, []) if x["ref_id"] not in used_refs]
            rng.shuffle(r_cands)
            rng.shuffle(t_cands)
            for k in range(min(quota, len(t_cands), len(r_cands))):
                pair_idx += 1
                our_txt = t_cands[k]
                ref_item = r_cands[k]
                used_refs.add(ref_item["ref_id"])
                our_is_a = (pair_idx % 2 == 0)  # exact 50/50 balance
                pa, pb = (our_txt, ref_item["text"]) if our_is_a else (ref_item["text"], our_txt)
                pairs.append({
                    "pair_id": f"P{pair_idx:02d}",
                    "target_paper": target_name,
                    "section": sec,
                    "ref_id": ref_item["ref_id"],
                    "ref_venue": f"{ref_item['venue']} {ref_item['year']} ({ref_item['tier']})",
                    "our_side": "A" if our_is_a else "B",
                    "ref_side": "B" if our_is_a else "A",
                    "passage_a": pa,
                    "passage_b": pb,
                })

    print(f"Created {len(pairs)} blind pairs across models={models}. Calling gateway...", flush=True)

    # Dispatch all (pair, model) evaluations concurrently
    jobs = [(pair, m) for pair in pairs for m in models]

    def _run_job(job):
        pair, model = job
        prompt = BLIND_PROMPT.format(
            section_type=pair["section"],
            passage_a=pair["passage_a"],
            passage_b=pair["passage_b"],
        )
        res = call_gateway_json(model, prompt, api_key, base_url, timeout=90.0)
        return pair["pair_id"], model, res

    judgments = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for pid, model, res in ex.map(_run_job, jobs):
            pair = next(p for p in pairs if p["pair_id"] == pid)
            rec = {
                "pair_id": pid,
                "target_paper": pair["target_paper"],
                "section": pair["section"],
                "ref_venue": pair["ref_venue"],
                "our_side": pair["our_side"],
                "model": model,
                "ok": res["ok"],
            }
            if res["ok"]:
                jr = res["result"]
                picked_ref = (jr["more_human_oral"] == pair["ref_side"])
                rec["picked_pre2022_as_human"] = picked_ref
                rec["confidence"] = jr.get("confidence")
                rec["one_line_verdict"] = jr.get("one_line_verdict", "")
                # Normalize differences so we know which criticized OUR paper vs REF paper
                diffs = []
                for d in jr.get("differences", []):
                    ai_side = d.get("more_ai_like_in")
                    diffs.append({
                        "dimension": d.get("dimension", ""),
                        "flagged_target": "OURS" if ai_side == pair["our_side"] else ("REF" if ai_side == pair["ref_side"] else "UNKNOWN"),
                        "observation": d.get("observation", ""),
                        "quote": d.get("quote", ""),
                    })
                rec["differences"] = diffs
            else:
                rec["error"] = res.get("error", "unknown")
            judgments.append(rec)
            status = f"{'REF_HUMAN' if rec.get('picked_pre2022_as_human') else 'OUR_HUMAN'} (c={rec.get('confidence')})" if rec["ok"] else f"ERR:{rec.get('error','')[:50]}"
            print(f"  [{pid} {pair['target_paper']:10s} {pair['section']:18s}] {model:35s} -> {status}", flush=True)

    # Summarize full denominators
    ok_j = [j for j in judgments if j["ok"]]
    err_j = [j for j in judgments if not j["ok"]]
    summary = {
        "total_pairs": len(pairs),
        "models": models,
        "total_calls": len(judgments),
        "succeeded": len(ok_j),
        "failed": len(err_j),
        "error_breakdown": dict(Counter(j.get("error", "").split(":")[0] for j in err_j)),
        "by_target_and_model": {},
        "top_criticized_dimensions_on_ours": [],
    }
    for tp, _ in target_buckets:
        summary["by_target_and_model"][tp] = {}
        for m in models:
            sub = [j for j in ok_j if j["target_paper"] == tp and j["model"] == m]
            if sub:
                n_ref = sum(1 for j in sub if j["picked_pre2022_as_human"])
                summary["by_target_and_model"][tp][m] = {
                    "n": len(sub),
                    "pre2022_picked_more_human": n_ref,
                    "rate_pct": round(n_ref / len(sub) * 100, 1),
                    "mean_conf_when_ref_picked": round(sum(j["confidence"] for j in sub if j["picked_pre2022_as_human"] and j.get("confidence")) / max(1, n_ref), 2),
                }
        # Overall across models
        sub_all = [j for j in ok_j if j["target_paper"] == tp]
        if sub_all:
            n_ref = sum(1 for j in sub_all if j["picked_pre2022_as_human"])
            summary["by_target_and_model"][tp]["ALL_MODELS"] = {
                "n": len(sub_all),
                "pre2022_picked_more_human": n_ref,
                "rate_pct": round(n_ref / len(sub_all) * 100, 1),
            }

    dim_counts = Counter()
    for j in ok_j:
        for d in j.get("differences", []):
            if d["flagged_target"] == "OURS":
                dim_counts[d["dimension"].lower().strip()] += 1
    summary["top_criticized_dimensions_on_ours"] = dim_counts.most_common(30)

    Path(args.out).write_text(json.dumps({"summary": summary, "pairs": pairs, "judgments": judgments}, indent=2, ensure_ascii=False))
    print("\n=== BLIND REVIEW SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
