#!/usr/bin/env python3
"""Rebuild bundled 2020-2023 baselines (ref_stats.json, ref_vocab.json, ref_bigrams.json.gz)
and data/ref_papers_metrics.csv from 2020-2023 Oral/Spotlight/Award PDFs.

Includes per-phrase document counts for page-local repetitions.

Usage:
  python scripts/build_ref_stats.py --rebuild
  python scripts/build_ref_stats.py --compare DraftA=/path/a.pdf --compare DraftB=/path/b.pdf
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import gzip
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.writing_lint.reference import (
    BASELINE_FILES, MIN_REFERENCE_PAPERS, add_corpus_metrics, load_baseline, pdf_digest,
)
from paper_lint.corpus import slices as venue_slices
from paper_lint.sections import balance_sample, measure_sections
from paper_lint.framing import table_performance
from paper_lint.local import measure_labels, phrase_bursts
from paper_lint.layout import measure_layout
from paper_lint.table_layout import measure_tables
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.writing_lint import (
    METRIC_SPECS,
    build_word_lm_data,
    compare_against_reference,
    extract_text_metrics,
    save_word_lm,
)

REPO_DATA_DIR = ROOT / "data"
PKG_DATA_DIR = ROOT / "paper_lint" / "data"
MANIFEST_PATH = REPO_DATA_DIR / "corpus_manifest.json"
REF_CSV_PATH = REPO_DATA_DIR / "ref_papers_metrics.csv"


def _resolve_pdf(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (ROOT / p)


def _parse_one(item: dict[str, Any]) -> dict[str, Any]:
    pdf_path = _resolve_pdf(item["local_pdf"])

    def _alarm_handler(signum, frame):
        raise TimeoutError("parse_timeout_90s")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(90)
    try:
        parsed = parse_paper_pdf(pdf_path, max_pages=20)
        res = extract_text_metrics(parsed)
        from paper_lint.semantic_lint.model import nlp
        from paper_lint.semantic_lint.captions import caption_hits

        sections, _ = measure_sections(parsed)
        # Local reports include appendix evidence. Calibrate only on the
        # original main-body populations, even when using shared extractors.
        sections["caption_stacks"] = len(caption_hits(parsed, nlp, zones=("main_core",)))
        main = replace(parsed,
                       paragraphs=[p for p in parsed.paragraphs if p.zone == "main_core"],
                       tables=[t for t in parsed.tables if t.zone == "main_core"],
                       figure_regions=[f for f in parsed.figure_regions if f.zone == "main_core"])
        labels, fonts = measure_labels(main)
        layout = measure_layout(parsed, res["metrics"]["main_words"])
        tables = [{k: t[k] for k in ("height_pct", "area_pct", "ink_pct") if k in t}
                  for t in measure_tables(main)]
        phrases = sorted({hit[1] for hit in phrase_bursts(main)})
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
            "digest": pdf_digest(pdf_path),
            "ok": reason is None,
            "drop_reason": reason,
            "warnings": parsed.parse_warnings,
            "phrases": phrases,
            "tables": tables,
            "table_performance": table_performance(parsed),
            "sections": sections, "metrics": m, "layout": layout, "labels": labels, "fonts": fonts,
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
    scores = balance_sample([r["sections"] for r in rows])
    rows = [dict(r, sections=dict(r["sections"], section_imbalance=score)) for r, score in zip(rows, scores)]
    for key in sorted({k for r in rows for k in r["sections"]}) + [spec[0] for spec in METRIC_SPECS]:
        vals = []
        for r in rows:
            v = r["metrics"].get(key, r["sections"].get(key))
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(float(v))
        if len(vals) < 5:
            continue
        arr = np.sort(np.array(vals, dtype=float))
        p2, p5, p10, p15, p25, p50, p75, p85, p90, p95, p98 = [round(float(v), 4) for v in np.percentile(arr, [2, 5, 10, 15, 25, 50, 75, 85, 90, 95, 98])]
        out[key] = {
            "n": len(vals),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr[0]), 4),
            "p2": p2, "p98": p98,
            "p5": p5,
            "p10": p10, "p15": p15,
            "p25": p25,
            "p50": p50,
            "p75": p75,
            "p85": p85, "p90": p90,
            "p95": p95,
            "max": round(float(arr[-1]), 4),
            "iqr": round(p75 - p25, 4),
            "sorted_values": [round(float(x), 4) for x in arr.tolist()],
        }
    return out


def rebuild(stage: Path) -> None:
    t0 = time.time()
    man = json.loads(MANIFEST_PATH.read_text())
    papers = man["papers"]
    print(f"Parsing {len(papers)} 2020-2023 reference PDFs...", flush=True)

    parsed_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_parse_one, papers):
            parsed_rows.append(r)

    valid = [r for r in parsed_rows if r["ok"]]
    dropped = [r for r in parsed_rows if not r["ok"]]
    for row in dropped:
        print(f"Dropped {row['id']}: {row['drop_reason']}", flush=True)
    print(f"Parsed OK: {len(valid)}/{len(papers)}, dropped: {len(dropped)} ({collections.Counter(d['drop_reason'] for d in dropped)})", flush=True)

    if dropped or len(valid) < MIN_REFERENCE_PAPERS:
        raise ValueError(f"Only {len(valid)} valid papers, need all {len(papers)} and at least {MIN_REFERENCE_PAPERS}. Baseline unchanged.")

    slices = venue_slices(valid)
    # Keep the optional systems contrast set out of every fitted model.
    valid = slices["all"]
    if len(valid) < MIN_REFERENCE_PAPERS:
        raise ValueError("Not enough AI reference papers")
    print(f"Default: {len(valid)}. Optional systems: {len(slices['systems'])}.", flush=True)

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
    (stage / "ref_bigrams.json.gz").write_bytes(gzip.compress(json.dumps(ref_bigrams, ensure_ascii=False).encode(), mtime=0))

    # 2b. Build exact 2020-2023 word-bigram LM (ref_word_lm.txt.gz) & doc-DF table for strict LOO
    lm_doc_sents = [[s["tokens"] for s in r.get("lm_sent_records", []) if s.get("tokens")] for r in valid]
    word_lm_data = build_word_lm_data(lm_doc_sents)
    save_word_lm(word_lm_data, stage / "ref_word_lm.txt.gz")
    lm_tok_df = collections.Counter()
    for sents in lm_doc_sents:
        for w in {tok for s in sents for tok in s}:
            lm_tok_df[w] += 1

    ref_vocab["pdf_sha256"] = sorted(r["digest"] for r in valid)
    ref_vocab["lm_token_df"] = {w: lm_tok_df[w] for w in word_lm_data["vocab"]}
    (stage / "ref_vocab.json").write_text(json.dumps(ref_vocab, ensure_ascii=False))

    # 3. Score each reference with its own counts removed.
    for r in slices["all_venues"]:
        add_corpus_metrics(r["metrics"], r, ref_vocab, ref_bigrams, word_lm_data, r["digest"])

    naming = collections.Counter(w for r in valid for key in r["labels"] for w in key.split())
    if any(not r["labels"] for r in valid):
        raise ValueError("Missing naming slots")
    early_tables = [r["table_performance"] for r in valid
                    if int(r["year"]) <= 2022 and r["table_performance"] is not None]
    local = {
        "table_performance": {"present": sum(early_tables), "n": len(early_tables)},
        "name_counts": dict(naming),
        "phrase_papers": dict(collections.Counter(p for r in valid for p in r["phrases"])),
        "two_word_share": sorted(100 * sum(len(k.split()) == 2 for k in r["labels"]) / len(r["labels"]) for r in valid),
        "venues": {r["digest"]: r["venue"] for r in valid},
        "font_ratios": {
            name: sorted(f["ratio"] for r in group for f in r["fonts"])
            for name, group in {**slices, **{v: [r for r in valid if r["venue"] == v]
                                for v in sorted({r["venue"] for r in valid})}}.items()
        }
    }
    ref_stats: dict[str, Any] = {
        "local": local,
        "table_layout": {r["digest"]: r["tables"] for r in valid if r["tables"]},
        "meta": {
            "schema": "1.4.0",
            "files": {name: pdf_digest(stage / name) for name in BASELINE_FILES if name != "ref_stats.json"},
            "lm_counts": [len(word_lm_data["bi"]), word_lm_data["total_tokens"]],
            "cutoff": "Selected 2020-2023 papers including 10 ICLR preprints",
            "total_corpus_pdfs": len(valid),
            "parsed_valid": len(valid),
            "dropped_parse": len(dropped),
            "drop_reasons": dict(collections.Counter(d["drop_reason"] for d in dropped)),
            "slice_counts": {k: len(v) for k, v in slices.items()},
            "by_venue": dict(collections.Counter(r["venue"] for r in valid)),
            "by_year": dict(collections.Counter(str(r["year"]) for r in valid)),
            "by_genre": dict(collections.Counter(r["genre"] for r in valid)),
        }
    }
    for sname, srows in slices.items():
        ref_stats[sname] = compute_group_quantiles(srows)

    pools = collections.defaultdict(list)
    for r in valid:
        values, figures, floats, _ = r["layout"]
        for item in [values, *figures]:
            for key, value in item.items():
                pools[key].append(value)
        pools["distance"].extend(f["distance"] for f in floats if f["distance"] is not None)
    ref_stats["layout"] = {k: sorted(v) for k, v in pools.items()}

    payload_str = json.dumps(ref_stats, indent=2, ensure_ascii=False)
    ref_stats["meta"]["sha256_prefix"] = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()[:12]
    (stage / "ref_stats.json").write_text(json.dumps(ref_stats, indent=2, ensure_ascii=False))

    flat_rows = []
    for r in valid:
        row = {
            "id": r["id"], "venue": r["venue"], "year": r["year"],
            "tier": r["tier"], "genre": r["genre"], "citation_style": r.get("citation_style", ""),
            "title": r["title"],
        }
        row.update(r["metrics"])
        row.update({k: r["sections"].get(k) for k in sorted(ref_stats["all"].keys() - r["metrics"].keys() - {"section_imbalance"})})
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(stage / REF_CSV_PATH.name, index=False)

    print("Slice counts:", ref_stats["meta"]["slice_counts"])

    stats, *_ = load_baseline(stage)
    csv_rows = pd.read_csv(stage / REF_CSV_PATH.name)
    if len(csv_rows) != stats["meta"]["parsed_valid"] or csv_rows["id"].duplicated().any():
        raise ValueError("Invalid per-paper CSV. Baseline unchanged.")
    publish(stage)
    print(f"Saved verified baseline for {len(valid)} papers in {time.time() - t0:.1f}s")


def exchange_directories(a: Path, b: Path) -> None:
    """Swap two populated directories in one operation or leave both intact."""
    # os.replace cannot replace a nonempty directory. Both OSes use flag 2
    # for an atomic exchange (RENAME_EXCHANGE on Linux, RENAME_SWAP on macOS).
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rc = libc.renameat2(-100, os.fsencode(a), -100, os.fsencode(b), 2)  # AT_FDCWD
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rc = libc.renamex_np(os.fsencode(a), os.fsencode(b), 2)
    else:
        raise OSError("Atomic directory exchange unavailable. Baseline unchanged.")
    if rc:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def publish(stage: Path) -> None:
    """Publish the package as one generation. Keep the corpus outside it."""
    figure = "figlint_features.csv"
    extras = [figure, "ref_visual.json", "ref_semantic_stats.json", "ref_style.json", "ref_patterns.json", "expressions.json"]
    allowed = {*BASELINE_FILES, *extras}
    if PKG_DATA_DIR.is_symlink() or any(
        p.name not in allowed or p.is_symlink() or not p.is_file() for p in PKG_DATA_DIR.iterdir()
    ):
        raise ValueError("Unexpected package data entries. Baseline unchanged.")
    bundle = stage / "bundle"
    bundle.mkdir()
    for name in extras:
        if (PKG_DATA_DIR / name).exists():
            shutil.copy2(PKG_DATA_DIR / name, bundle / name)
    for name in BASELINE_FILES:
        (stage / name).replace(bundle / name)

    # The per-paper CSV lives separately and is never loaded by the CLI.
    old_csv = stage / "previous.csv"
    if REF_CSV_PATH.exists():
        shutil.copy2(REF_CSV_PATH, old_csv)
    new_csv = stage / REF_CSV_PATH.name
    new_csv.replace(REF_CSV_PATH)
    try:
        exchange_directories(bundle, PKG_DATA_DIR)
    except BaseException:
        if old_csv.exists():
            old_csv.replace(REF_CSV_PATH)
        else:
            REF_CSV_PATH.replace(new_csv)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="Rebuild from local corpus PDFs")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME=PDF",
                    help="Score against the bundled baseline without rebuilding it")
    args = ap.parse_args()
    if not args.rebuild and not args.compare:
        ap.error("Specify --compare NAME=PDF or --rebuild")
    if args.rebuild:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            rebuild(Path(tmp))
    if args.compare:
        ref_stats, ref_vocab, ref_bigrams, word_lm_data = load_baseline(PKG_DATA_DIR)
        for spec in args.compare:
            name, path = spec.split("=", 1)
            pp = parse_paper_pdf(path)
            if not pp.parse_integrity_ok or not any(p.text.strip() for p in pp.paragraphs if p.zone == "main_core"):
                raise ValueError(f"{name}: incomplete body parse")
            em = extract_text_metrics(pp)
            add_corpus_metrics(em["metrics"], em["evidence"], ref_vocab, ref_bigrams, word_lm_data, pdf_digest(Path(path)))
            cmps = compare_against_reference(em["metrics"], ref_stats, "all")
            if not cmps:
                raise ValueError("No comparable writing metrics")
            for row in cmps:
                print(f"  [{name}] {row['key']} {row['value']:g} (P{row['percentile']:.1f})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        sys.exit(2)
