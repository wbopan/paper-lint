"""Rebuild the reading reference from the manifest and a directory of local PDFs."""

import hashlib
import json
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_lint.corpus import slices
from paper_lint.pdf_parser import parse_paper_pdf
from paper_lint.reading import REFERENCE, measure


def timeout(*_):
    raise TimeoutError("Extraction exceeded 180 seconds")


def extract(job):
    paper, pdf = job
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    try:
        parsed = parse_paper_pdf(pdf, max_pages=20)
        if not parsed.parse_integrity_ok:
            raise ValueError("Incomplete parse")
        values, _ = measure(parsed)
        if not values:
            return "empty", None
        return "ok", dict(digest=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                          venue=paper["venue"], values=values)
    except Exception as exc:
        print(paper["id"], repr(exc), flush=True)
        return "timeout" if isinstance(exc, TimeoutError) else "failed", None
    finally:
        signal.alarm(0)


def main(directory):
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    rows, counts = [], Counter(ok=0, timeout=0, failed=0, empty=0)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for status, row in pool.map(extract, [(p, directory / Path(p["local_pdf"]).name) for p in papers]):
            counts[status] += 1
            if row:
                rows.append(row)
            if sum(counts.values()) % 20 == 0:
                print(counts, flush=True)
    print(len(papers), counts)
    groups = slices(rows)
    if (len(rows) != len(papers) or len({r["digest"] for r in rows}) != 171
            or len(groups["all"]) != 149 or len(groups["systems"]) != 22):
        raise ValueError("Incomplete corpus")
    REFERENCE.write_text(json.dumps(rows, allow_nan=False, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/corpus_pdfs")
