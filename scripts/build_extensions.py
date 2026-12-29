"""Recompute printed or density measurements offline. Publish only a complete generation."""

import gzip
import hashlib
import json
import signal
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_lint import density
from paper_lint.corpus import SYSTEMS
from paper_lint.pdf_parser import parse_paper_pdf

MODE = sys.argv[1] if len(sys.argv) > 1 else None


def timeout(*_):
    raise TimeoutError("extraction exceeded 180 seconds")


def extract(item):
    start = time.monotonic()
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    try:
        pdf = ROOT / item["local_pdf"]
        paper = parse_paper_pdf(pdf, max_pages=20)
        if not paper.parse_integrity_ok:
            raise ValueError("incomplete parse")
        if MODE == "density":
            values, _, terms = density.measure(paper)
        else:
            from paper_lint.visual_checks.printed import measure

            values, locations, terms = measure(paper)
            print("sites", item["id"], json.dumps(locations), flush=True)
        print("seconds", item["id"], time.monotonic() - start, flush=True)
        if not values:
            return "empty", item["id"], None
        return (
            "ok",
            item["id"],
            {
                "digest": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "year": int(item["year"]),
                "columns": 1 + int(paper.is_two_col),
                "systems": item["venue"] in SYSTEMS,
                "values": values,
                "terms": terms
                if MODE == "density" and int(item["year"]) < 2023 and item["venue"] not in SYSTEMS
                else [],
            },
        )
    except (TimeoutError, ValueError, RuntimeError, OSError, TypeError, ArithmeticError, LookupError) as exc:
        return "timeout" if isinstance(exc, TimeoutError) else "failed", item["id"], repr(exc)
    finally:
        signal.alarm(0)


def main():
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    rows = []
    counts = Counter(ok=0, failed=0, timeout=0, empty=0)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for status, name, data in pool.map(extract, papers):
            counts[status] += 1
            if status == "ok":
                rows.append(data)
            else:
                print(status, name, data, flush=True)
            if sum(counts.values()) % 20 == 0:
                print(counts, flush=True)
    print(len(papers), counts)
    if len(rows) != 171 or len({r["digest"] for r in rows}) != 171:
        raise ValueError("Incomplete corpus")
    default = [r for r in rows if not r["systems"]]
    if len(default) != 149 or Counter(r["columns"] for r in default if r["year"] < 2023) != {1: 54, 2: 48}:
        raise ValueError("Unexpected slices")
    path = ROOT / f"paper_lint/data/ref_{MODE}.json.gz"
    payload = json.dumps(rows, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        f.write(gzip.compress(payload.encode(), mtime=0))
    Path(f.name).replace(path)


if __name__ == "__main__":
    if MODE not in ("density", "printed"):
        raise SystemExit("Choose density or printed")
    main()
