"""Regenerate the paired reference measurements used for directional checks."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_lint.patterns import Prose, structure, visuals
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.semantic_lint.model import measure, paragraphs
from paper_lint.writing_lint.reference import pdf_digest


def extract(item):
    path = ROOT / item["local_pdf"]
    paper = parse_paper_pdf(path, max_pages=20)
    if not paper.parse_integrity_ok:
        raise ValueError(item["id"])
    paras = paragraphs(paper)
    prose = Prose(paras)
    measure(paras, prose.observe)
    raw = prose.results() | structure(paper) | visuals(paper)
    values = {key: pair[0] for key, pair in raw.items()}
    if not prose.n or not values or not all(map(math.isfinite, values.values())):
        raise ValueError(item["id"])
    return dict(id=item["id"], venue=item["venue"], year=item["year"], sha256=pdf_digest(path), values=values)


if __name__ == "__main__":
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(extract, papers):
            rows.append(row)
            print(len(rows), row["id"], flush=True)
    if len({r["sha256"] for r in rows}) != len(papers):
        raise ValueError("Duplicate reference PDF")
    output = ROOT / "paper_lint/data/ref_patterns.json"
    stage = output.with_suffix(".tmp")
    with stage.open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
        stream.write("\n")
    stage.replace(output)
