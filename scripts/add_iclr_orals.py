#!/usr/bin/env python3
"""Fetch ICLR 2021 & 2022 Oral papers from official iclr.cc virtual JSONs,
resolve exact-title-matched pre-2022 arXiv PDFs via export.arxiv.org API (zero anti-bot walls),
verify published/updated date <= 2022-11-15 (strictly pre-ChatGPT!), and merge into corpus_manifest.json.
"""
import concurrent.futures
import hashlib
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


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def classify_genre(title: str, abstract: str = "") -> str:
    text = f"{title} {abstract}".lower()
    if any(k in title.lower() for k in ("benchmark", "dataset", "system", "runtime", "compiler", "distributed", "serving", "suite")):
        return "systems_bench"
    if sum(1 for k in ("benchmark", "dataset", "system", "distributed", "compiler", "runtime", "evaluation suite") if k in text) >= 2:
        return "systems_bench"
    return "ml_nlp"


def resolve_arxiv(item: dict) -> dict | None:
    title = item["title"]
    nt = norm_title(title)
    # Query arXiv API by clean title tokens
    words = [w for w in nt.split() if len(w) >= 3][:8]
    q = " AND ".join(f"ti:{w}" for w in words)
    url = f"https://export.arxiv.org/api/query?search_query={httpx.QueryParams({'q': q})['q']}&max_results=5"
    try:
        with httpx.Client(timeout=20, follow_redirects=True, headers=HEADERS) as c:
            r = c.get(url)
            if r.status_code != 200:
                return None
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            et = norm_title("".join(entry.find("a:title", ns).itertext()))
            # Require near-exact title match
            if et != nt and not (len(nt) > 25 and (nt in et or et in nt)):
                continue
            updated = (entry.findtext("a:updated", default="", namespaces=ns) or "")[:10]
            published = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
            # Strict pre-ChatGPT check on latest version (or pick v1/pre-2022 version!)
            aid_url = entry.findtext("a:id", default="", namespaces=ns)
            m = re.search(r"/abs/([0-9]{4}\.[0-9]{4,5})(v\d+)?", aid_url)
            if not m:
                continue
            base_id = m.group(1)
            # If published <= 2022-06-30, we can pick v1 if updated > 2022-11-15 so text is strictly pre-ChatGPT!
            if published > "2022-06-30":
                continue
            if updated <= "2022-11-15":
                pdf_url = f"https://arxiv.org/pdf/{base_id}.pdf"
                ver_note = f"latest({updated})"
            else:
                pdf_url = f"https://arxiv.org/pdf/{base_id}v1.pdf"
                ver_note = f"v1(pub={published},latest={updated})"
            rec = dict(item)
            rec["arxiv_id"] = base_id
            rec["arxiv_version_note"] = ver_note
            rec["pdf_url"] = pdf_url
            return rec
    except Exception:
        return None
    return None


def download_pdf(item: dict) -> dict:
    out_path = PDF_DIR / f"{item['id']}.pdf"
    rec = dict(item)
    rec["local_pdf"] = str(out_path)
    if out_path.exists() and out_path.stat().st_size > 30_000:
        try:
            doc = pymupdf.open(out_path)
            n_pages = len(doc)
            doc.close()
            if n_pages >= 8:
                rec["status"] = "ok"; rec["pages"] = n_pages; rec["bytes"] = out_path.stat().st_size
                return rec
        except Exception:
            pass
    for attempt in range(2):
        try:
            with httpx.Client(timeout=35, follow_redirects=True, headers=HEADERS) as c:
                r = c.get(item["pdf_url"])
                if r.status_code != 200 or not r.content[:5].startswith(b"%PDF-"):
                    rec["status"] = f"http_{r.status_code}"
                    time.sleep(1.0)
                    continue
                out_path.write_bytes(r.content)
                doc = pymupdf.open(out_path)
                n_pages = len(doc)
                txt_len = sum(len(doc[i].get_text()) for i in range(min(4, n_pages)))
                doc.close()
                if n_pages < 8 or txt_len < 2000:
                    out_path.unlink(missing_ok=True)
                    rec["status"] = f"filtered_short({n_pages})"
                    return rec
                rec["status"] = "ok"; rec["pages"] = n_pages; rec["bytes"] = len(r.content)
                return rec
        except Exception as e:
            rec["status"] = f"error:{type(e).__name__}"
            time.sleep(1.0)
    out_path.unlink(missing_ok=True)
    return rec


def main():
    candidates = []
    for year, url in [
        (2021, "https://iclr.cc/static/virtual/data/iclr-2021-orals-posters.json"),
        (2022, "https://iclr.cc/static/virtual/data/iclr-2022-orals-posters.json"),
    ]:
        r = httpx.get(url, timeout=30, follow_redirects=True, headers=HEADERS)
        r.raise_for_status()
        items = r.json().get("results", [])
        orals = [x for x in items if str(x.get("eventtype") or "").strip().lower() == "oral"]
        RNG.shuffle(orals)
        print(f"ICLR {year}: {len(orals)} Orals in official JSON", flush=True)
        for x in orals[:24]:
            title = str(x.get("name") or "").strip()
            nt = norm_title(title)
            candidates.append({
                "id": f"iclr{year}_oral_{hashlib.md5(nt.encode()).hexdigest()[:8]}",
                "venue": "ICLR",
                "year": year,
                "tier": "Oral",
                "title": title,
                "abstract": str(x.get("abstract") or "")[:1000],
                "genre": classify_genre(title, str(x.get("abstract") or "")),
            })

    resolved = []
    for c in candidates:
        res = resolve_arxiv(c)
        if res:
            resolved.append(res)
            print(f"  matched ICLR {res['year']}: {res['arxiv_id']} ({res['arxiv_version_note']}) - {res['title'][:60]}", flush=True)
        time.sleep(0.35)  # polite arXiv rate limit
        if len([x for x in resolved if x["year"] == 2021]) >= 12 and len([x for x in resolved if x["year"] == 2022]) >= 12:
            break

    print(f"Resolved {len(resolved)}/{len(candidates)} ICLR Orals on arXiv. Downloading...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(download_pdf, resolved):
            results.append(r)

    ok = [r for r in results if r["status"] == "ok"]
    fail = [r for r in results if r["status"] != "ok"]
    kept_21 = [r for r in ok if r["year"] == 2021][:10]
    kept_22 = [r for r in ok if r["year"] == 2022][:10]
    kept = kept_21 + kept_22
    kept_ids = {r["id"] for r in kept}
    for r in ok:
        if r["id"] not in kept_ids:
            Path(r["local_pdf"]).unlink(missing_ok=True)

    print(f"ICLR Orals downloaded OK: {len(ok)}, kept: {len(kept)} (2021={len(kept_21)}, 2022={len(kept_22)}), failed: {len(fail)}", flush=True)

    if MANIFEST_PATH.exists():
        man = json.loads(MANIFEST_PATH.read_text())
        existing_ids = {p["id"] for p in man["papers"]}
        added = [p for p in kept if p["id"] not in existing_ids]
        man["papers"].extend(added)
        man["failed"].extend(fail)
        s = man["summary"]
        s["final_corpus_size"] = len(man["papers"])
        s["total_queued"] = s.get("total_queued", 0) + len(resolved)
        s["downloaded_ok"] = s.get("downloaded_ok", 0) + len(ok)
        s["failed_or_filtered"] = len(man["failed"])
        s["by_venue"] = dict(Counter(r["venue"] for r in man["papers"]))
        s["by_year"] = dict(Counter(str(r["year"]) for r in man["papers"]))
        s["by_genre"] = dict(Counter(r["genre"] for r in man["papers"]))
        s["by_tier"] = dict(Counter(r["tier"] for r in man["papers"]))
        MANIFEST_PATH.write_text(json.dumps(man, indent=2, ensure_ascii=False))
        print(f"Merged +{len(added)} ICLR Orals -> total corpus = {len(man['papers'])}", flush=True)
        print("By venue:", s["by_venue"], "By genre:", s["by_genre"], flush=True)


if __name__ == "__main__":
    main()
