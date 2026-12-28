#!/usr/bin/env python3
"""Rebuild bundled 2020-2023 baselines (ref_stats.json, ref_vocab.json, ref_bigrams.json.gz)
and data/ref_papers_metrics.csv from 2020-2023 Oral/Spotlight/Award PDFs.

Prints full LOO 8-family orthogonal pass-gate calibration across all valid 2020-2023 papers.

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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.writing_lint.reference import (
    BASELINE_FILES, MIN_REFERENCE_PAPERS, add_corpus_metrics, joint_gate, load_baseline, pdf_digest,
)
from paper_lint.corpus import slices as venue_slices
from paper_lint.local import measure_labels
from paper_lint.layout import measure_layout
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.writing_lint import (
    METRIC_SPECS,
    build_word_lm_data,
    compare_against_reference,
    evaluate_orthogonal_families,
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
        labels, fonts = measure_labels(parsed)
        layout = measure_layout(parsed, res["metrics"]["main_words"])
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
            "metrics": m, "layout": layout, "labels": labels, "fonts": fonts,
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
        p2, p5, p10, p25, p50, p75, p90, p95, p98 = [round(float(v), 4) for v in np.percentile(arr, [2, 5, 10, 25, 50, 75, 90, 95, 98])]
        out[key] = {
            "n": len(vals),
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr[0]), 4),
            "p2": p2, "p98": p98,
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
    local = {
        "name_counts": dict(naming),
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
        "meta": {
            "schema": "1.3.0",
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

    # 4. Strict Leave-One-Out calibration of the 8-Family Orthogonal Pass Gate (excludes paper i from quantiles!)
    loo_fam_fails = []
    loo_extremes = []
    per_fam_fail_counts: collections.Counter[str] = collections.Counter()
    for i, r in enumerate(valid):
        others = [x for j, x in enumerate(valid) if j != i]
        loo_ref = {"all": compute_group_quantiles(others)}
        cmps = compare_against_reference(r["metrics"], loo_ref, "all")
        fam = evaluate_orthogonal_families(cmps)
        loo_fam_fails.append(fam["n_families_fail"])
        loo_extremes.append(fam["n_extreme_total"])
        for fm in fam["families"]:
            if fm["status"] == "FAIL":
                per_fam_fail_counts[fm["id"]] += 1
    arr_ff = np.array(loo_fam_fails)
    arr_ext = np.array(loo_extremes)
    # Use the empirical P90 subject to the editorial requirement to reject
    # ten or more extreme metrics. Report the loss in coverage explicitly.
    cap = min(9, math.floor(np.percentile(arr_ext, 90)))
    joint = (arr_ff <= 2) & (arr_ext <= cap)
    gate_calib = {
        "max_extreme_outliers": cap,
        "extreme_quantiles": {f"p{q}": float(np.percentile(arr_ext, q)) for q in (50, 75, 90, 95, 100)},
        "extreme_hist": dict(sorted(collections.Counter(loo_extremes).items())),
        "joint_pass_by_cap": {str(k): int(((arr_ff <= 2) & (arr_ext <= k)).sum())
                              for k in range(max(loo_extremes) + 1)},
        "joint_pass_count": int(joint.sum()),
        "joint_pass_rate_pct": round(100 * float(joint.mean()), 2),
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
    (stage / "ref_stats.json").write_text(json.dumps(ref_stats, indent=2, ensure_ascii=False))

    flat_rows = []
    for r in valid:
        row = {
            "id": r["id"], "venue": r["venue"], "year": r["year"],
            "tier": r["tier"], "genre": r["genre"], "citation_style": r.get("citation_style", ""),
            "title": r["title"],
        }
        row.update(r["metrics"])
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(stage / REF_CSV_PATH.name, index=False)

    print("Slice counts:", ref_stats["meta"]["slice_counts"])
    print("8-Family Gate Calibration (2020-2023):", gate_calib)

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
    extras = [figure, "ref_semantic_stats.json", "ref_style.json"]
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
            fam = evaluate_orthogonal_families(cmps)
            gate = joint_gate(fam, ref_stats)
            cap, passed = gate["max_extreme_outliers"], gate["joint_pass"]
            n_f = sum(1 for c in cmps if c["status"] == "FAIL")
            n_w = sum(1 for c in cmps if c["status"] == "WARN")
            print(f"  [{name}] raw={n_f}F/{n_w}W extreme={fam['n_extreme_total']}/{cap} joint_pass={passed} | orthogonal_families={fam['n_families_fail']}/{fam['n_families_total']} FAIL, {fam['n_families_warn']} WARN | failing={[f['id'] for f in fam['families'] if f['status']=='FAIL']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"INCOMPLETE: {exc}", file=sys.stderr)
        sys.exit(2)
