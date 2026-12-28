#!/usr/bin/env python3
"""Rebuild bundled pre-2022 baselines (ref_stats.json, ref_vocab.json, ref_bigrams.json.gz)
and data/ref_papers_metrics.csv from pre-2022 Oral/Spotlight/Award/Systems PDFs.

Prints full LOO 9-family orthogonal pass-gate calibration across all valid pre-2022 papers.

Usage:
  python scripts/build_ref_stats.py
  python scripts/build_ref_stats.py --compare DraftA=/path/a.pdf --compare DraftB=/path/b.pdf
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.writing_lint import (
    METRIC_SPECS,
    build_word_lm_data,
    compare_against_reference,
    compute_bigram_novelty,
    compute_core_term_variants,
    compute_corpus_lexical_rarity,
    evaluate_orthogonal_families,
    extract_text_metrics,
    save_word_lm,
    score_word_lm,
)

REPO_DATA_DIR = ROOT / "data"
PKG_DATA_DIR = ROOT / "paper_lint" / "data"
MANIFEST_PATH = REPO_DATA_DIR / "corpus_manifest.json"
REF_STATS_PATH = PKG_DATA_DIR / "ref_stats.json"
REF_VOCAB_PATH = PKG_DATA_DIR / "ref_vocab.json"
REF_BIGRAMS_PATH = PKG_DATA_DIR / "ref_bigrams.json.gz"
REF_WORD_LM_PATH = PKG_DATA_DIR / "ref_word_lm.txt.gz"
REF_CSV_PATH = REPO_DATA_DIR / "ref_papers_metrics.csv"


def _resolve_pdf(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (ROOT / p)


def _parse_one(item: dict[str, Any]) -> dict[str, Any]:
    pdf_path = _resolve_pdf(item["local_pdf"])

    def _alarm_handler(signum, frame):
        raise TimeoutError("parse_timeout_25s")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(25)
    try:
        parsed = parse_paper_pdf(pdf_path, max_pages=20)
        res = extract_text_metrics(parsed)
        signal.alarm(0)
        m = res["metrics"]
        ev = res["evidence"]
        reason = None
        if not parsed.parse_integrity_ok:
            reason = f"integrity:{parsed.parse_integrity_errors[0][:50]}"
        elif m["main_words"] < 1400:
            reason = f"low_main_words({m['main_words']})"
        elif m["total_references"] < 10:
            reason = f"low_refs({m['total_references']})"
        return {
            "id": item["id"],
            "venue": item["venue"],
            "year": item["year"],
            "tier": item["tier"],
            "genre": item["genre"],
            "title": item["title"],
            "local_pdf": str(item["local_pdf"]),
            "ok": reason is None,
            "drop_reason": reason,
            "warnings": parsed.parse_warnings,
            "metrics": m,
            "lower_word_counts": ev["lower_word_counts"],
            "content_bigram_counts": ev["content_bigram_counts"],
            "core_noun_mod_counts": ev.get("core_noun_mod_counts", {}),
            "core_noun_tf": ev.get("core_noun_tf", {}),
            "lm_sent_records": ev.get("lm_sent_records", []),
            "citation_style": parsed.citation_style,
        }
    except Exception as e:
        signal.alarm(0)
        return {
            "id": item["id"],
            "venue": item["venue"],
            "year": item["year"],
            "tier": item["tier"],
            "genre": item["genre"],
            "title": item["title"],
            "local_pdf": str(item["local_pdf"]),
            "ok": False,
            "drop_reason": f"exception:{type(e).__name__}:{e}",
            "warnings": [],
            "metrics": {},
            "lower_word_counts": {},
            "content_bigram_counts": {},
        }


def compute_group_quantiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for key, _, _, _ in METRIC_SPECS:
        vals = []
        for r in rows:
            v = r["metrics"].get(key)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(float(v))
        if len(vals) < 5:
            continue
        arr = np.sort(np.array(vals, dtype=float))
        p5, p10, p25, p50, p75, p90, p95 = [round(float(np.percentile(arr, q)), 4) for q in (5, 10, 25, 50, 75, 90, 95)]
        out[key] = {
            "n": len(vals),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr[0]), 4),
            "p5": p5,
            "p10": p10,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p90": p90,
            "p95": p95,
            "max": round(float(arr[-1]), 4),
            "iqr": round(p75 - p25, 4),
            "sorted_values": [round(float(x), 4) for x in arr.tolist()],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="append", default=[], help="Optional Name=/path/to/paper.pdf to print side-by-side comparison")
    args = ap.parse_args()

    PKG_DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    papers = man["papers"]
    print(f"Parsing {len(papers)} pre-2022 reference PDFs...", flush=True)

    parsed_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_parse_one, papers):
            parsed_rows.append(r)

    valid = [r for r in parsed_rows if r["ok"]]
    dropped = [r for r in parsed_rows if not r["ok"]]
    print(f"Parsed OK: {len(valid)}/{len(papers)}, dropped: {len(dropped)} ({collections.Counter(d['drop_reason'] for d in dropped)})", flush=True)

    # 1. Build LOO unigram DF table (ref_vocab.json)
    df_counter = collections.Counter()
    for r in valid:
        for w in r["lower_word_counts"].keys():
            df_counter[w] += 1
    ref_vocab = {
        "n_docs": len(valid),
        "n_unique_words": len(df_counter),
        "df": dict(df_counter),
    }
    REF_VOCAB_PATH.write_text(json.dumps(ref_vocab, ensure_ascii=False))

    # 2. Build LOO content-word bigram DF table (ref_bigrams.json.gz)
    bg_df = collections.Counter()
    for r in valid:
        for bg in r["content_bigram_counts"].keys():
            bg_df[bg] += 1
    ref_bigrams = {
        "n_docs": len(valid),
        "n_unique_bigrams": len(bg_df),
        "df": dict(bg_df),
    }
    with gzip.open(REF_BIGRAMS_PATH, "wt", encoding="utf-8") as gz:
        json.dump(ref_bigrams, gz, ensure_ascii=False)

    # 2b. Build exact pre-2022 word-bigram LM (ref_word_lm.txt.gz) & doc-DF table for strict LOO
    lm_doc_sents = [[s["tokens"] for s in r.get("lm_sent_records", []) if s.get("tokens")] for r in valid]
    word_lm_data = build_word_lm_data(lm_doc_sents)
    save_word_lm(word_lm_data, REF_WORD_LM_PATH)
    lm_tok_df = collections.Counter()
    for sents in lm_doc_sents:
        for w in {tok for s in sents for tok in s}:
            lm_tok_df[w] += 1

    # 3. Compute unbiased LOO vocabulary, bigram novelty, core-term, and word-bigram LM metrics per reference paper
    for r in valid:
        lr = compute_corpus_lexical_rarity(
            r["lower_word_counts"], r["metrics"]["main_words"], ref_vocab, is_in_ref_corpus=True
        )
        r["metrics"]["corpus_rare_word_pct"] = lr["corpus_rare_word_pct"]
        r["metrics"]["corpus_unseen_types_per_1000w"] = lr["corpus_unseen_types_per_1000w"]
        r["metrics"]["vocab_surprisal_loo"] = lr["vocab_surprisal_loo"]

        bn = compute_bigram_novelty(
            r["content_bigram_counts"], r["metrics"]["main_words"], ref_bigrams, is_in_ref_corpus=True
        )
        r["metrics"]["unseen_bigram_per_1000w"] = bn["unseen_bigram_per_1000w"]
        r["metrics"]["unseen_rep_bigram_per_1000w"] = bn["unseen_rep_bigram_per_1000w"]

        ctv = compute_core_term_variants(
            r.get("core_noun_mod_counts", {}), r.get("core_noun_tf", {}), ref_vocab, is_in_ref_corpus=True
        )
        r["metrics"]["tfidf_core_hapax_pct"] = ctv["tfidf_core_hapax_pct"]

        wlm = score_word_lm(
            r.get("lm_sent_records", []), word_lm_data, doc_df_ref=lm_tok_df, is_in_ref_corpus=True
        )
        r["metrics"]["word_lm_h2"] = wlm["word_lm_h2"]
        r["metrics"]["word_lm_sent_sd"] = wlm["word_lm_sent_sd"]

    slices = {
        "all": valid,
        "ml_nlp": [r for r in valid if r["genre"] == "ml_nlp"],
        "systems_bench": [r for r in valid if r["genre"] == "systems_bench"],
        "acl_award": [r for r in valid if r["venue"] in ("ACL", "EMNLP", "NAACL")],
        "ml_oral_spotlight": [r for r in valid if r["venue"] in ("NeurIPS", "ICML", "ICLR")],
        "usenix_systems": [r for r in valid if r["venue"] in ("OSDI", "NSDI")],
    }
    ref_stats: dict[str, Any] = {
        "meta": {
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "cutoff": "Strictly pre-ChatGPT conference proceedings (2020-2022, submitted <= June 2022)",
            "total_corpus_pdfs": len(papers),
            "parsed_valid": len(valid),
            "dropped_parse": len(dropped),
            "drop_reasons": dict(collections.Counter(d["drop_reason"] for d in dropped)),
            "slice_counts": {k: len(v) for k, v in slices.items()},
            "by_venue": dict(collections.Counter(r["venue"] for r in valid)),
            "by_year": dict(collections.Counter(str(r["year"]) for r in valid)),
            "by_genre": dict(collections.Counter(r["genre"] for r in valid)),
            "elapsed_sec": round(time.time() - t0, 1),
        }
    }
    for sname, srows in slices.items():
        ref_stats[sname] = compute_group_quantiles(srows)

    # 4. Strict Leave-One-Out calibration of the 9-Family Orthogonal Pass Gate (excludes paper i from quantiles!)
    loo_fam_fails = []
    per_fam_fail_counts: collections.Counter[str] = collections.Counter()
    for i, r in enumerate(valid):
        others = [x for j, x in enumerate(valid) if j != i]
        loo_ref = {"all": compute_group_quantiles(others)}
        cmps = compare_against_reference(r["metrics"], loo_ref, "all")
        fam = evaluate_orthogonal_families(cmps)
        loo_fam_fails.append(fam["n_families_fail"])
        for fm in fam["families"]:
            if fm["status"] == "FAIL":
                per_fam_fail_counts[fm["id"]] += 1
    arr_ff = np.array(loo_fam_fails)
    gate_calib = {
        "n_papers": len(valid),
        "p50_families_fail": round(float(np.percentile(arr_ff, 50)), 2),
        "p75_families_fail": round(float(np.percentile(arr_ff, 75)), 2),
        "p90_families_fail": round(float(np.percentile(arr_ff, 90)), 2),
        "p95_families_fail": round(float(np.percentile(arr_ff, 95)), 2),
        "max_families_fail": int(arr_ff.max()),
        "pass_rate_le2_families_fail_pct": round(float((arr_ff <= 2).mean() * 100.0), 1),
        "pass_rate_le3_families_fail_pct": round(float((arr_ff <= 3).mean() * 100.0), 1),
        "hist": dict(sorted(collections.Counter(loo_fam_fails).items())),
        "per_family_fail_rate_pct": {k: round(v / len(valid) * 100.0, 1) for k, v in sorted(per_fam_fail_counts.items())},
    }
    ref_stats["meta"]["orthogonal_gate_calibration"] = gate_calib
    payload_str = json.dumps(ref_stats, indent=2, ensure_ascii=False)
    ref_stats["meta"]["sha256_prefix"] = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()[:12]
    REF_STATS_PATH.write_text(json.dumps(ref_stats, indent=2, ensure_ascii=False))

    flat_rows = []
    for r in valid:
        row = {
            "id": r["id"], "venue": r["venue"], "year": r["year"],
            "tier": r["tier"], "genre": r["genre"], "citation_style": r.get("citation_style", ""),
            "title": r["title"],
        }
        row.update(r["metrics"])
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(REF_CSV_PATH, index=False)

    print(f"Saved {REF_STATS_PATH}, {REF_VOCAB_PATH}, {REF_BIGRAMS_PATH} ({REF_BIGRAMS_PATH.stat().st_size//1024}KB), {REF_WORD_LM_PATH} ({REF_WORD_LM_PATH.stat().st_size//1024}KB), {REF_CSV_PATH} in {time.time()-t0:.1f}s")
    print("Slice counts:", ref_stats["meta"]["slice_counts"])
    print("8-Family Two-Sided [P5,P95] Gate Calibration (pre-2022):", gate_calib)

    if args.compare:
        valid_ids = {r["id"] for r in valid}
        for spec in args.compare:
            name, path = spec.split("=", 1)
            in_ref = Path(path).stem in valid_ids
            pp = parse_paper_pdf(path)
            em = extract_text_metrics(pp)
            lr = compute_corpus_lexical_rarity(em["evidence"]["lower_word_counts"], em["metrics"]["main_words"], ref_vocab, is_in_ref_corpus=in_ref)
            bn = compute_bigram_novelty(em["evidence"]["content_bigram_counts"], em["metrics"]["main_words"], ref_bigrams, is_in_ref_corpus=in_ref)
            ctv = compute_core_term_variants(em["evidence"].get("core_noun_mod_counts", {}), em["evidence"].get("core_noun_tf", {}), ref_vocab, is_in_ref_corpus=in_ref)
            wlm = score_word_lm(em["evidence"].get("lm_sent_records", []), word_lm_data, doc_df_ref=lm_tok_df if in_ref else None, is_in_ref_corpus=in_ref)
            em["metrics"].update({
                "corpus_rare_word_pct": lr["corpus_rare_word_pct"],
                "corpus_unseen_types_per_1000w": lr["corpus_unseen_types_per_1000w"],
                "vocab_surprisal_loo": lr["vocab_surprisal_loo"],
                "unseen_bigram_per_1000w": bn["unseen_bigram_per_1000w"],
                "unseen_rep_bigram_per_1000w": bn["unseen_rep_bigram_per_1000w"],
                "tfidf_core_hapax_pct": ctv["tfidf_core_hapax_pct"],
                "word_lm_h2": wlm["word_lm_h2"],
                "word_lm_sent_sd": wlm["word_lm_sent_sd"],
            })
            cmps = compare_against_reference(em["metrics"], ref_stats, "all")
            fam = evaluate_orthogonal_families(cmps)
            n_f = sum(1 for c in cmps if c["status"] == "FAIL")
            n_w = sum(1 for c in cmps if c["status"] == "WARN")
            print(f"  [{name}] raw={n_f}F/{n_w}W extreme={fam['n_extreme_total']} | orthogonal_families={fam['n_families_fail']}/{fam['n_families_total']} FAIL, {fam['n_families_warn']} WARN | failing={[f['id'] for f in fam['families'] if f['status']=='FAIL']}")


if __name__ == "__main__":
    main()
