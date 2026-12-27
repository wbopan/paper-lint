#!/usr/bin/env python3
"""Compare one or more papers across ALL pre-2022 venue/genre slices
(all, acl_award, ml_oral_spotlight, usenix_systems).

Usage:
  python scripts/analyze_subgroups.py --target PaperA=/path/to/paper_a_dir --target PaperB=/path/to/paper_b_dir
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_lint.cli import lint_paper
from paper_lint.writing_lint import METRIC_SPECS

DATA_DIR = ROOT / "paper_lint" / "data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", action="append", required=True, help="Name=/path/to/paper_dir_or_pdf")
    args = ap.parse_args()

    ref_stats = json.loads((DATA_DIR / "ref_stats.json").read_text())
    meta = ref_stats["meta"]
    results = []
    for spec in args.target:
        name, path = spec.split("=", 1)
        results.append((name, lint_paper(path, name_override=name, pillars={"writing"})))

    label_map = {k: lbl for k, _, lbl, _ in METRIC_SPECS}
    hdr = f"{'Metric':40s} | {'All P50(P90)':>13s} | {'ACL P50(P90)':>13s} | {'ML  P50(P90)':>13s} | {'Sys P50(P90)':>13s}"
    for name, _ in results:
        hdr += f" | {name[:7]:>7s}"
    print(f"=== SUBGROUP P50(P90) CHECK (n_valid={meta['parsed_valid']}/{meta['total_corpus_pdfs']}, venues={meta['by_venue']}) ===")
    print(hdr)
    print("-" * len(hdr))
    for k, _, _, _ in METRIC_SPECS:
        def fmt(sl: str) -> str:
            d = ref_stats.get(sl, {}).get(k)
            return f"{d['p50']:.2f}({d['p90']:.2f})" if d else "n/a"
        row = f"{label_map.get(k, k)[:40]:40s} | {fmt('all'):>13s} | {fmt('acl_award'):>13s} | {fmt('ml_oral_spotlight'):>13s} | {fmt('usenix_systems'):>13s}"
        for _, res in results:
            v = res["text_stats"]["metrics"].get(k)
            vs = f"{v:.2f}" if isinstance(v, (int, float)) else "-"
            row += f" | {vs:>7s}"
        print(row)


if __name__ == "__main__":
    main()
