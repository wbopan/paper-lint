"""Recompute printed visual measurements offline. Publish only a complete generation."""

import hashlib
import json
import signal
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_lint.corpus import SYSTEMS
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.visual_checks.measure import measure


def timeout(*_):
    raise TimeoutError("visual extraction exceeded 180 seconds")


def extract(item):
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    try:
        pdf = ROOT / item["local_pdf"]
        paper = parse_paper_pdf(pdf, max_pages=20)
        if not paper.parse_integrity_ok:
            raise ValueError("incomplete parse")
        values, _, details = measure(paper)
        if not values:
            return "empty", item["id"], None
        return (
            "ok",
            item["id"],
            dict(
                digest=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                year=int(item["year"]),
                columns=1 + int(paper.is_two_col),
                systems=item["venue"] in SYSTEMS,
                values=values,
                notes=details.get("footnotes"),
            ),
        )
    except Exception as exc:
        return "timeout" if isinstance(exc, TimeoutError) else "failed", item["id"], repr(exc)
    finally:
        signal.alarm(0)


def main():
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    rows = []
    counts = Counter(ok=0, failed=0, timeout=0, empty=0)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for status, name, data in pool.map(extract, papers):
            counts[status] += 1
            if status == "ok":
                rows.append(data)
            else:
                print(status, name, data, flush=True)
            if sum(counts.values()) % 20 == 0:
                print(counts, flush=True)
    print(len(papers), counts)
    if len(rows) != 171 or len(set(r["digest"] for r in rows)) != 171:
        raise ValueError("Incomplete visual corpus")
    default = [r for r in rows if not r["systems"]]
    if len(default) != 149 or Counter(r["columns"] for r in default if r["year"] < 2023) != {1: 54, 2: 48}:
        raise ValueError("Unexpected visual slices")
    # The original visual reference excludes Systems. Store the aspect observations
    # separately so both domains can use the same extraction pass.
    aspects = []
    for row in rows:
        value = row["values"].pop("FG.tall_subplot", None)
        if value is not None:
            metadata = {k: row[k] for k in ("digest", "columns", "year", "systems")}
            aspects.append(dict(metadata, values={"FG.tall_subplot": value}))
    publish("ref_visual.json", default)
    publish("ref_aspect.json", aspects)


def publish(name, rows):
    path = ROOT / "paper_lint/data" / name
    payload = json.dumps(rows, allow_nan=False, sort_keys=True, indent=1) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)


if __name__ == "__main__":
    main()
