"""Bundle the five local language distributions from the frozen per-paper CSV."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    papers = json.loads((ROOT / "data/corpus_manifest.json").read_text())["papers"]
    with (ROOT / "data/ref_semantic_metrics.csv").open() as stream:
        reader = csv.DictReader(stream)
        metrics = {r.pop("id"): {k: float(v) for k, v in r.items()} for r in reader}
    if set(metrics) != {p["id"] for p in papers} or not all(
        len(row) == 5 and all(map(math.isfinite, row.values())) for row in metrics.values()
    ):
        raise ValueError("Incomplete semantic data")
    groups = {"all": papers}
    for name in ("ml_nlp", "systems_bench"):
        groups[name] = [p for p in papers if p["genre"] == name]
    for name, venues in [
        ("acl_award", ("ACL", "EMNLP", "NAACL")),
        ("ml_oral_spotlight", ("NeurIPS", "ICML", "ICLR")),
        ("usenix_systems", ("OSDI", "NSDI")),
    ]:
        groups[name] = [p for p in papers if p["venue"] in venues]
    distributions = {
        s: {k: sorted(metrics[p["id"]][k] for p in group) for k in next(iter(metrics.values()))}
        for s, group in groups.items()
    }
    (ROOT / "paper_lint/data/ref_semantic_stats.json").write_text(json.dumps(distributions, indent=2) + "\n")


if __name__ == "__main__":
    build()
