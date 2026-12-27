#!/usr/bin/env python3
"""Collect a stratified pre-2022 (strictly pre-ChatGPT, submitted <= mid-2022)
Oral / Spotlight / Award / Top-Systems paper PDF corpus for paper-lint reference statistics.

Sources (all public, open proceedings without anti-bot walls):
- NeurIPS 2020 Oral, NeurIPS 2021 Oral & Spotlight, NeurIPS 2022 Spotlight
  (metadata from neurips.cc/static/virtual/data/, PDFs from proceedings.neurips.cc)
- ICML 2021 Oral, ICML 2022 Oral & Spotlight
  (metadata from icml.cc/static/virtual/data/, PDFs from proceedings.mlr.press)
- ACL/EMNLP/NAACL 2020-2022 Best & Outstanding Award Long Papers
  (metadata & PDFs from aclanthology.org)
- USENIX OSDI 2021, OSDI 2022, NSDI 2022 Systems Papers
  (metadata & PDFs from usenix.org)

Records full denominators (candidates, selected, downloaded, verified, failed) in
data/corpus_manifest.json.
"""
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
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
    t = re.sub(r"<[^>]+>", "", t or "")
    t = re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
    return t


def classify_genre(venue: str, title: str, abstract: str = "") -> str:
    if venue in ("OSDI", "NSDI"):
        return "systems_bench"
    text = f"{title} {abstract}".lower()
    bench_sys_kw = [
        "benchmark", "dataset", "corpus", "evaluation suite", "testbed",
        "system", "runtime", "compiler", "distributed", "serving", "scheduler",
        "accelerator", "hardware", "kernel", "memory management", "parallelism",
        "framework", "library", "pipeline", "infrastructure", "scalable training",
    ]
    hits = sum(1 for kw in bench_sys_kw if kw in text)
    if any(k in title.lower() for k in ("benchmark", "dataset", "system", "runtime", "serving", "distributed", "compiler", "suite")):
        return "systems_bench"
    if hits >= 2:
        return "systems_bench"
    return "ml_nlp"


def fetch_neurips(client: httpx.Client) -> tuple[list[dict], dict]:
    """Fetch NeurIPS 2020 Oral, 2021 Oral/Spotlight, 2022 Spotlight with official proceedings PDFs."""
    selected = []
    stats = {}
    configs = [
        (2020, "https://neurips.cc/static/virtual/data/neurips-2020-orals-posters.json",
         "https://proceedings.neurips.cc/paper/2020", {"Oral": 12}),
        (2021, "https://neurips.cc/static/virtual/data/neurips-2021-orals-posters.json",
         "https://proceedings.neurips.cc/paper/2021", {"Oral": 8, "Spotlight": 6}),
        (2022, "https://neurips.cc/static/virtual/data/neurips-2022-orals-posters.json",
         "https://proceedings.neurips.cc/paper/2022", {"Spotlight": 10}),
    ]
    for year, json_url, proc_url, quotas in configs:
        print(f"[NeurIPS {year}] fetching metadata & proceedings index...", flush=True)
        jr = client.get(json_url, timeout=30)
        jr.raise_for_status()
        items = jr.json().get("results", [])

        pr = client.get(proc_url, timeout=30)
        pr.raise_for_status()
        # Extract hash -> title mapping from proceedings.neurips.cc
        # Links look like: /paper_files/paper/2021/hash/XXXX-Abstract.html or /paper/2021/hash/XXXX-Abstract.html
        proc_map = {}
        for m in re.finditer(
            r'href="(/paper(?:_files/paper)?/' + str(year) + r'/hash/([a-f0-9]+)-Abstract(?:-[^"]+)?\.html)"[^>]*>([^<]+)</a>',
            pr.text
        ):
            href, hsh, title = m.group(1), m.group(2), m.group(3)
            # Determine suffix (Conference vs Datasets_and_Benchmarks)
            suffix = ""
            sm = re.search(r'-Abstract(-[^.]+)?\.html$', href)
            if sm and sm.group(1):
                suffix = sm.group(1)
            pdf_url = f"https://proceedings.neurips.cc/paper_files/paper/{year}/file/{hsh}-Paper{suffix}.pdf"
            proc_map[norm_title(title)] = (title.strip(), pdf_url)

        stats[f"NeurIPS_{year}"] = {"total_json": len(items), "proc_indexed": len(proc_map), "quotas": quotas, "matched_pool": {}}

        for tier, quota in quotas.items():
            pool = []
            for x in items:
                et = str(x.get("eventtype") or "").strip()
                if et.lower() != tier.lower():
                    continue
                name = str(x.get("name") or "").strip()
                if not name or name.lower().startswith("lightning talk") or name.lower().startswith("session"):
                    continue
                nt = norm_title(name)
                pdf_url = None
                if nt in proc_map:
                    pdf_url = proc_map[nt][1]
                else:
                    # Also check direct paper_pdf_url if proceedings.neurips.cc
                    raw_pdf = str(x.get("paper_pdf_url") or "")
                    hm = re.search(r'/hash/([a-f0-9]+)-Abstract', raw_pdf)
                    if hm:
                        pdf_url = f"https://proceedings.neurips.cc/paper_files/paper/{year}/file/{hm.group(1)}-Paper.pdf"
                if pdf_url:
                    pool.append({
                        "id": f"neurips{year}_{tier.lower()}_{hashlib.md5(nt.encode()).hexdigest()[:8]}",
                        "venue": "NeurIPS",
                        "year": year,
                        "tier": tier,
                        "title": name,
                        "abstract": str(x.get("abstract") or "")[:1000],
                        "pdf_url": pdf_url,
                        "genre": classify_genre("NeurIPS", name, str(x.get("abstract") or "")),
                    })
            stats[f"NeurIPS_{year}"]["matched_pool"][tier] = len(pool)
            # Deduplicate by normalized title, sort deterministically then shuffle
            seen = set()
            uniq = []
            for p in sorted(pool, key=lambda d: d["id"]):
                nt = norm_title(p["title"])
                if nt not in seen:
                    seen.add(nt)
                    uniq.append(p)
            RNG.shuffle(uniq)
            # Take extra buffer (quota + 4) in case any PDF fails download/parse, cap later
            selected.extend(uniq[:quota + 4])
            print(f"  NeurIPS {year} {tier}: matched {len(uniq)}, queued {min(len(uniq), quota+4)} (target {quota})", flush=True)
    return selected, stats


def fetch_icml(client: httpx.Client) -> tuple[list[dict], dict]:
    """Fetch ICML 2021 Oral & ICML 2022 Oral/Spotlight with official PMLR PDFs."""
    selected = []
    stats = {}
    configs = [
        (2021, "https://icml.cc/static/virtual/data/icml-2021-orals-posters.json", {"Oral": 12}),
        (2022, "https://icml.cc/static/virtual/data/icml-2022-orals-posters.json", {"Oral": 8, "Spotlight": 4}),
    ]
    for year, json_url, quotas in configs:
        print(f"[ICML {year}] fetching metadata...", flush=True)
        jr = client.get(json_url, timeout=30)
        jr.raise_for_status()
        items = jr.json().get("results", [])
        stats[f"ICML_{year}"] = {"total_json": len(items), "quotas": quotas, "matched_pool": {}}
        for tier, quota in quotas.items():
            pool = []
            for x in items:
                et = str(x.get("eventtype") or "").strip()
                if et.lower() != tier.lower():
                    continue
                name = str(x.get("name") or "").strip()
                if not name:
                    continue
                # Find proceedings.mlr.press link in paper_url or paper_pdf_url
                raw = str(x.get("paper_url") or "") + " " + str(x.get("paper_pdf_url") or "")
                pm = re.search(r'https?://proceedings\.mlr\.press/(v\d+)/([a-z0-9]+)\.html', raw, re.I)
                if not pm:
                    continue
                vol, slug = pm.group(1), pm.group(2)
                pdf_url = f"https://proceedings.mlr.press/{vol}/{slug}/{slug}.pdf"
                nt = norm_title(name)
                pool.append({
                    "id": f"icml{year}_{tier.lower()}_{slug}",
                    "venue": "ICML",
                    "year": year,
                    "tier": tier,
                    "title": name,
                    "abstract": str(x.get("abstract") or "")[:1000],
                    "pdf_url": pdf_url,
                    "genre": classify_genre("ICML", name, str(x.get("abstract") or "")),
                })
            stats[f"ICML_{year}"]["matched_pool"][tier] = len(pool)
            uniq = list({p["id"]: p for p in sorted(pool, key=lambda d: d["id"])}.values())
            RNG.shuffle(uniq)
            selected.extend(uniq[:quota + 4])
            print(f"  ICML {year} {tier}: matched {len(uniq)}, queued {min(len(uniq), quota+4)} (target {quota})", flush=True)
    return selected, stats


def fetch_acl_awards(client: httpx.Client) -> tuple[list[dict], dict]:
    """Fetch ACL / EMNLP / NAACL 2020-2022 Award (Best/Outstanding) long papers from ACL Anthology."""
    selected = []
    stats = {}
    events = [
        ("ACL", 2020, "https://aclanthology.org/events/acl-2020/", "2020.acl-main"),
        ("ACL", 2021, "https://aclanthology.org/events/acl-2021/", "2021.acl-long"),
        ("ACL", 2022, "https://aclanthology.org/events/acl-2022/", "2022.acl-long"),
        ("EMNLP", 2020, "https://aclanthology.org/events/emnlp-2020/", "2020.emnlp-main"),
        ("EMNLP", 2021, "https://aclanthology.org/events/emnlp-2021/", "2021.emnlp-main"),
        ("EMNLP", 2022, "https://aclanthology.org/events/emnlp-2022/", "2022.emnlp-main"),
        ("NAACL", 2021, "https://aclanthology.org/events/naacl-2021/", "2021.naacl-main"),
        ("NAACL", 2022, "https://aclanthology.org/events/naacl-2022/", "2022.naacl-main"),
    ]
    for venue, year, url, vol_prefix in events:
        print(f"[{venue} {year}] scanning ACL Anthology awards...", flush=True)
        try:
            r = client.get(url, timeout=30)
            r.raise_for_status()
            html = r.text
        except Exception as e:
            print(f"  WARN {venue} {year}: {e}", flush=True)
            stats[f"{venue}_{year}"] = {"error": str(e)}
            continue
        # Parse each paper paragraph <p class="d-sm-flex align-items-stretch">
        award_papers = []
        for m in re.finditer(r'<p class="d-sm-flex align-items-stretch">(.*?)</p>', html, re.S):
            blk = m.group(1)
            if "fa-award" not in blk:
                continue
            # Match main/long paper ID only
            idm = re.search(r'href="/?(' + re.escape(vol_prefix) + r'\.\d+)/?"', blk)
            if not idm:
                continue
            pid = idm.group(1)
            # Extract award title
            awm = re.search(r'title="([^"]*(?:Paper|Award|Honour|Honor|Mention)[^"]*)"', blk, re.I)
            award = awm.group(1) if awm else "Award Paper"
            # Extract paper title
            tm = re.search(r'<a class=align-middle href=/' + re.escape(pid) + r'/>(.*?)</a>', blk, re.S)
            if not tm:
                tm = re.search(r'href="/?' + re.escape(pid) + r'/?"[^>]*>(.*?)</a>', blk, re.S)
            title = re.sub(r"<[^>]+>", "", tm.group(1)).strip() if tm else pid
            if title.lower() in ("pdf", "bib", "abs", "video"):
                # Find the real title link
                all_links = re.findall(r'href="/?' + re.escape(pid) + r'/?"[^>]*>(.*?)</a>', blk, re.S)
                for cand in all_links:
                    ct = re.sub(r"<[^>]+>", "", cand).strip()
                    if len(ct) > 15:
                        title = ct
                        break
            award_papers.append({
                "id": f"acl_{pid.replace('.', '_')}",
                "venue": venue,
                "year": year,
                "tier": f"Award ({award})",
                "title": title,
                "abstract": "",
                "pdf_url": f"https://aclanthology.org/{pid}.pdf",
                "genre": classify_genre(venue, title),
            })
        stats[f"{venue}_{year}"] = {"award_long_papers": len(award_papers)}
        print(f"  {venue} {year}: found {len(award_papers)} award long papers", flush=True)
        selected.extend(award_papers)
    # Deduplicate and sample up to 28 candidates (target 24)
    uniq = list({p["id"]: p for p in sorted(selected, key=lambda d: d["id"])}.values())
    RNG.shuffle(uniq)
    return uniq[:28], stats


def fetch_usenix(client: httpx.Client) -> tuple[list[dict], dict]:
    """Fetch USENIX OSDI 2021, OSDI 2022, NSDI 2022 systems papers."""
    selected = []
    stats = {}
    confs = [
        ("OSDI", 2021, "https://www.usenix.org/conference/osdi21/technical-sessions", 7),
        ("OSDI", 2022, "https://www.usenix.org/conference/osdi22/technical-sessions", 7),
        ("NSDI", 2022, "https://www.usenix.org/conference/nsdi22/technical-sessions", 7),
    ]
    for venue, year, url, quota in confs:
        print(f"[USENIX {venue} {year}] scanning technical sessions...", flush=True)
        try:
            r = client.get(url, timeout=30)
            r.raise_for_status()
            slug = f"{venue.lower()}{str(year)[2:]}"
            pres = list(dict.fromkeys(re.findall(r'href="(/conference/' + slug + r'/presentation/[^"]+)"', r.text)))
            # Filter out keynotes/awards/panels
            pres = [p for p in pres if not any(k in p.lower() for k in ("keynote", "opening", "award", "panel", "plenary"))]
            RNG.shuffle(pres)
            found = []
            for p_path in pres:
                if len(found) >= quota + 2:
                    break
                try:
                    pr = client.get("https://www.usenix.org" + p_path, timeout=15)
                    if pr.status_code != 200:
                        continue
                    # Extract paper PDF (not slides)
                    pdfs = re.findall(r'href="(https://www\.usenix\.org/system/files/[^"]+\.pdf)"', pr.text)
                    paper_pdfs = [u for u in pdfs if "slide" not in u.lower() and "poster" not in u.lower()]
                    if not paper_pdfs:
                        continue
                    tm = re.search(r'<h1[^>]*id="page-title"[^>]*>(.*?)</h1>', pr.text, re.S)
                    if not tm:
                        tm = re.search(r'<title>([^|]+)\|', pr.text)
                    title = re.sub(r"<[^>]+>", "", tm.group(1)).strip() if tm else p_path.split("/")[-1]
                    is_best = "best paper" in pr.text.lower()
                    found.append({
                        "id": f"{slug}_{p_path.split('/')[-1]}",
                        "venue": venue,
                        "year": year,
                        "tier": "Best Paper" if is_best else "Top-Systems",
                        "title": title,
                        "abstract": "",
                        "pdf_url": paper_pdfs[0],
                        "genre": "systems_bench",
                    })
                except Exception:
                    continue
            stats[f"{venue}_{year}"] = {"total_presentations": len(pres), "resolved_pdfs": len(found), "quota": quota}
            print(f"  USENIX {venue} {year}: resolved {len(found)} PDFs (target {quota})", flush=True)
            selected.extend(found)
        except Exception as e:
            print(f"  WARN USENIX {venue} {year}: {e}", flush=True)
            stats[f"{venue}_{year}"] = {"error": str(e)}
    return selected, stats


def download_and_verify(item: dict) -> dict:
    """Download one PDF (cached if exists) and verify it opens cleanly with PyMuPDF and has >=6 pages of text."""
    out_path = PDF_DIR / f"{item['id']}.pdf"
    rec = dict(item)
    rec["local_pdf"] = str(out_path)
    if out_path.exists() and out_path.stat().st_size > 30_000:
        try:
            doc = pymupdf.open(out_path)
            n_pages = len(doc)
            txt0 = doc[0].get_text() if n_pages else ""
            doc.close()
            if n_pages >= 5 and len(txt0) > 200:
                rec["status"] = "ok"
                rec["pages"] = n_pages
                rec["bytes"] = out_path.stat().st_size
                return rec
        except Exception:
            pass

    for attempt in range(2):
        try:
            with httpx.Client(timeout=30, follow_redirects=True, headers=HEADERS) as c:
                r = c.get(item["pdf_url"])
                if r.status_code != 200:
                    rec["status"] = f"http_{r.status_code}"
                    continue
                if not r.content[:5].startswith(b"%PDF-"):
                    rec["status"] = "not_pdf"
                    continue
                out_path.write_bytes(r.content)
                doc = pymupdf.open(out_path)
                n_pages = len(doc)
                txt_len = sum(len(doc[i].get_text()) for i in range(min(4, n_pages)))
                doc.close()
                if n_pages < 5 or txt_len < 1500:
                    out_path.unlink(missing_ok=True)
                    rec["status"] = f"filtered_short(pages={n_pages},chars={txt_len})"
                    return rec
                rec["status"] = "ok"
                rec["pages"] = n_pages
                rec["bytes"] = len(r.content)
                return rec
        except Exception as e:
            rec["status"] = f"error:{type(e).__name__}"
            time.sleep(0.5)
    out_path.unlink(missing_ok=True)
    return rec


def main():
    t0 = time.time()
    client = httpx.Client(timeout=30, follow_redirects=True, headers=HEADERS)
    all_candidates = []
    source_stats = {}

    n_items, n_st = fetch_neurips(client)
    all_candidates.extend(n_items); source_stats.update(n_st)

    i_items, i_st = fetch_icml(client)
    all_candidates.extend(i_items); source_stats.update(i_st)

    a_items, a_st = fetch_acl_awards(client)
    all_candidates.extend(a_items); source_stats.update(a_st)

    u_items, u_st = fetch_usenix(client)
    all_candidates.extend(u_items); source_stats.update(u_st)
    client.close()

    print(f"\nTotal candidates queued: {len(all_candidates)}. Downloading & verifying PDFs...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(download_and_verify, all_candidates):
            results.append(res)

    ok_all = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] != "ok"]

    # Trim each bucket to exact target quotas for clean stratification
    quotas = {
        ("NeurIPS", 2020, "Oral"): 12,
        ("NeurIPS", 2021, "Oral"): 8,
        ("NeurIPS", 2021, "Spotlight"): 6,
        ("NeurIPS", 2022, "Spotlight"): 10,
        ("ICML", 2021, "Oral"): 12,
        ("ICML", 2022, "Oral"): 8,
        ("ICML", 2022, "Spotlight"): 4,
        ("OSDI", 2021): 6,
        ("OSDI", 2022): 6,
        ("NSDI", 2022): 6,
    }
    bucket_counts = {}
    kept = []
    excess = []
    acl_kept = 0
    for r in ok_all:
        if r["venue"] in ("ACL", "EMNLP", "NAACL"):
            if acl_kept < 22:
                kept.append(r); acl_kept += 1
            else:
                excess.append(r)
        elif r["venue"] in ("OSDI", "NSDI"):
            key = (r["venue"], r["year"])
            q = quotas.get(key, 6)
            if bucket_counts.get(key, 0) < q:
                kept.append(r); bucket_counts[key] = bucket_counts.get(key, 0) + 1
            else:
                excess.append(r)
        else:
            key = (r["venue"], r["year"], r["tier"])
            q = quotas.get(key, 10)
            if bucket_counts.get(key, 0) < q:
                kept.append(r); bucket_counts[key] = bucket_counts.get(key, 0) + 1
            else:
                excess.append(r)

    # Remove excess PDF files not in kept so corpus_pdfs matches manifest exactly
    for r in excess:
        Path(r["local_pdf"]).unlink(missing_ok=True)

    from collections import Counter
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "cutoff_note": "Strictly pre-ChatGPT conference proceedings (2020-2022; all submissions <= June 2022).",
        "total_queued": len(all_candidates),
        "downloaded_ok": len(ok_all),
        "failed_or_filtered": len(failed),
        "excess_trimmed": len(excess),
        "final_corpus_size": len(kept),
        "by_venue": dict(Counter(r["venue"] for r in kept)),
        "by_year": dict(Counter(str(r["year"]) for r in kept)),
        "by_genre": dict(Counter(r["genre"] for r in kept)),
        "by_tier": dict(Counter(r["tier"] for r in kept)),
        "failure_reasons": dict(Counter(r["status"] for r in failed)),
        "elapsed_sec": round(time.time() - t0, 1),
        "source_stats": source_stats,
    }
    manifest = {"summary": summary, "papers": kept, "failed": failed}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\n=== CORPUS SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
