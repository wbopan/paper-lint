#!/usr/bin/env python3
"""Fetch pre-2022 ACL/EMNLP/NAACL Award (Best/Outstanding) long papers from
official acl-org/acl-anthology XML on GitHub and download PDFs from aclanthology.org.
Appends verified papers into data/corpus_manifest.json without overwriting existing venues.
"""
import concurrent.futures
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import httpx
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "corpus_pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = DATA_DIR / "corpus_manifest.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; academic-research-paper-lint/1.0)"}
RNG = random.Random(42)

XML_SOURCES = [
    ("ACL", 2020, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2020.acl.xml", "main"),
    ("ACL", 2021, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2021.acl.xml", "long"),
    ("ACL", 2022, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2022.acl.xml", "long"),
    ("EMNLP", 2020, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2020.emnlp.xml", "main"),
    ("EMNLP", 2021, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2021.emnlp.xml", "main"),
    ("EMNLP", 2022, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2022.emnlp.xml", "main"),
    ("NAACL", 2021, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2021.naacl.xml", "main"),
    ("NAACL", 2022, "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/2022.naacl.xml", "main"),
]


def classify_genre(title: str) -> str:
    tl = title.lower()
    if any(k in tl for k in ("benchmark", "dataset", "corpus", "evaluation", "suite", "system", "efficient", "framework", "scaling")):
        return "systems_bench"
    return "ml_nlp"


def fetch_award_candidates() -> list[dict]:
    cands = []
    for venue, year, url, vol_id in XML_SOURCES:
        print(f"[{venue} {year}] fetching XML {url}...", flush=True)
        try:
            with httpx.Client(timeout=30, follow_redirects=True, headers=HEADERS) as c:
                r = c.get(url)
                r.raise_for_status()
            root = ET.fromstring(r.text)
            found = 0
            for vol in root.findall("volume"):
                if vol.attrib.get("id") != vol_id:
                    continue
                col_id = root.attrib.get("id", f"{year}.{venue.lower()}")
                for paper in vol.findall("paper"):
                    awards = [a.attrib.get("type") or (a.text or "").strip() or "Award" for a in paper.findall("award")]
                    if not awards:
                        continue
                    pid_num = paper.attrib.get("id")
                    full_id = f"{col_id}-{vol_id}.{pid_num}"
                    title_el = paper.find("title")
                    title = "".join(title_el.itertext()).strip() if title_el is not None else full_id
                    # Skip frontmatter / short (<6 pages if pages attr present)
                    pages_el = paper.find("pages")
                    if pages_el is not None and pages_el.text:
                        pm = re.match(r"(\d+)\s*[-–]+\s*(\d+)", pages_el.text.strip())
                        if pm and (int(pm.group(2)) - int(pm.group(1))) < 5:
                            continue
                    cands.append({
                        "id": f"acl_{full_id.replace('.', '_').replace('-', '_')}",
                        "venue": venue,
                        "year": year,
                        "tier": f"Award ({awards[0]})",
                        "title": title,
                        "abstract": "",
                        "pdf_url": f"https://aclanthology.org/{full_id}.pdf",
                        "genre": classify_genre(title),
                    })
                    found += 1
            print(f"  {venue} {year}: found {found} award long papers", flush=True)
        except Exception as e:
            print(f"  WARN {venue} {year}: {e}", flush=True)
    return cands


def download_pdf(item: dict) -> dict:
    out_path = PDF_DIR / f"{item['id']}.pdf"
    rec = dict(item)
    rec["local_pdf"] = str(out_path)
    if out_path.exists() and out_path.stat().st_size > 30_000:
        try:
            doc = pymupdf.open(out_path)
            n_pages = len(doc)
            doc.close()
            if n_pages >= 6:
                rec["status"] = "ok"; rec["pages"] = n_pages; rec["bytes"] = out_path.stat().st_size
                return rec
        except Exception:
            pass
    for attempt in range(3):
        try:
            with httpx.Client(timeout=35, follow_redirects=True, headers=HEADERS, http2=False) as c:
                r = c.get(item["pdf_url"])
                if r.status_code != 200 or not r.content[:5].startswith(b"%PDF-"):
                    rec["status"] = f"http_{r.status_code}"
                    time.sleep(0.5)
                    continue
                out_path.write_bytes(r.content)
                doc = pymupdf.open(out_path)
                n_pages = len(doc)
                txt_len = sum(len(doc[i].get_text()) for i in range(min(4, n_pages)))
                doc.close()
                if n_pages < 6 or txt_len < 2000:
                    out_path.unlink(missing_ok=True)
                    rec["status"] = f"filtered_short({n_pages})"
                    return rec
                rec["status"] = "ok"; rec["pages"] = n_pages; rec["bytes"] = len(r.content)
                return rec
        except Exception as e:
            rec["status"] = f"error:{type(e).__name__}"
            time.sleep(0.8)
    out_path.unlink(missing_ok=True)
    return rec


def main():
    cands = fetch_award_candidates()
    print(f"Total ACL/EMNLP/NAACL award candidates: {len(cands)}", flush=True)
    RNG.shuffle(cands)
    target_cands = cands[:30]  # keep up to 24 verified
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(download_pdf, target_cands):
            results.append(res)
    ok = [r for r in results if r["status"] == "ok"]
    fail = [r for r in results if r["status"] != "ok"]
    kept = ok[:24]
    for ex_r in ok[24:]:
        Path(ex_r["local_pdf"]).unlink(missing_ok=True)
    print(f"ACL/EMNLP/NAACL downloaded OK: {len(ok)}, kept: {len(kept)}, failed: {len(fail)}", flush=True)

    # Merge directly into corpus_manifest.json if present
    acl_out = DATA_DIR / "acl_awards_batch.json"
    acl_out.write_text(json.dumps({"queued": len(target_cands), "kept": kept, "failed": fail}, indent=2, ensure_ascii=False))
    if MANIFEST_PATH.exists():
        man = json.loads(MANIFEST_PATH.read_text())
        existing_ids = {p["id"] for p in man["papers"]}
        added = [p for p in kept if p["id"] not in existing_ids]
        man["papers"].extend(added)
        man["failed"].extend(fail)
        s = man["summary"]
        s["final_corpus_size"] = len(man["papers"])
        s["total_queued"] = s.get("total_queued", 0) + len(target_cands)
        s["downloaded_ok"] = s.get("downloaded_ok", 0) + len(ok)
        s["failed_or_filtered"] = len(man["failed"])
        s["by_venue"] = dict(Counter(r["venue"] for r in man["papers"]))
        s["by_year"] = dict(Counter(str(r["year"]) for r in man["papers"]))
        s["by_genre"] = dict(Counter(r["genre"] for r in man["papers"]))
        s["by_tier"] = dict(Counter(r["tier"] for r in man["papers"]))
        MANIFEST_PATH.write_text(json.dumps(man, indent=2, ensure_ascii=False))
        print(f"Merged +{len(added)} ACL/EMNLP/NAACL papers -> total corpus = {len(man['papers'])}", flush=True)
        print("By venue:", s["by_venue"], "By genre:", s["by_genre"], flush=True)


if __name__ == "__main__":
    main()
