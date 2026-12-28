"""Recompute the local language distributions from PDF files or a frozen CSV."""

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_lint.corpus import slices
from paper_lint.semantic_lint import WHY

FILES = {"all": ROOT / "data/ref_semantic_metrics.csv", "systems": ROOT / "data/ref_semantic_systems.csv"}


def measure_paper(paper):
    from paper_lint.pdf_parser import parse_paper_pdf
    from paper_lint.semantic_lint.model import measure, paragraphs

    parsed = parse_paper_pdf(ROOT / paper["local_pdf"], max_pages=20)
    if not parsed.parse_integrity_ok:
        raise ValueError(paper["id"])
    row, _ = measure(paragraphs(parsed))
    if row.keys() != WHY.keys() or any(v is None or not math.isfinite(v) for v in row.values()):
        raise ValueError(f"Missing measurements for {paper['id']}")
    return dict(id=paper["id"], **row)


def score(papers, path, pool):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", *WHY], lineterminator="\n")
        writer.writeheader()
        for i, row in enumerate(pool.map(measure_paper, papers), 1):
            writer.writerow(row)
            stream.flush()
            print(i, row, flush=True)


def build(rebuild=False):
    groups = slices(json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"])
    if rebuild:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for group, csv_file in FILES.items():
                score(groups[group], csv_file.with_suffix(".tmp"), pool)
    metrics = {}
    for group, csv_file in FILES.items():
        path = csv_file.with_suffix(".tmp") if rebuild else csv_file
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        if [r["id"] for r in rows] != [p["id"] for p in groups[group]]:
            raise ValueError(f"Unexpected semantic papers for {group}")
        for row in rows:
            key = row.pop("id")
            metrics[key] = {k: float(v) for k, v in row.items()}
    if not all(row.keys() == WHY.keys() and all(map(math.isfinite, row.values())) for row in metrics.values()):
        raise ValueError("Incomplete semantic data")
    distributions = {
        s: {k: sorted(metrics[p["id"]][k] for p in group) for k in next(iter(metrics.values()))}
        for s, group in groups.items()
    }
    if rebuild:
        for csv_file in FILES.values():
            csv_file.with_suffix(".tmp").replace(csv_file)
    (ROOT / "paper_lint/data/ref_semantic_stats.json").write_text(json.dumps(distributions, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    build(parser.parse_args().rebuild)
