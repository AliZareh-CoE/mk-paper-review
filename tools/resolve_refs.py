"""Resolve reference-list entries to OpenAlex works (title, DOI, type, abstract) — S1 building block.

Title = text inside “…” (IEEE style) or "…"; else the reference string. Match accepted only if the
normalised title similarity ≥ 0.9 (K-06/K-07 spirit: never guess an identity). Results cached per reference.
usage: python -m tools.resolve_refs <citations.json> <cache_dir> <out.json>
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx

UA = {"User-Agent": "MK_paper_review-research/0.1"}


QUOTES = "“”\"„‟"        # IEEE strings from some tools use ” (U+201D) for BOTH the opening and the closing quote (TAP1 refs 5, 9, 10, 11)


def title_of(ref: str) -> str:
    """The quoted title of a reference string. Any of the quote characters may open or close it; with no quoted span of at least
    8 characters the whole string is returned (the caller then searches on the raw string and the match threshold decides)."""
    m = re.search(rf"[{QUOTES}]([^{QUOTES}]{{8,}})[{QUOTES}]", ref)
    return (m.group(1) if m else ref).strip().rstrip(",.")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def resolve(ref: str, cache: Path, client: httpx.Client) -> dict:
    key = hashlib.sha256(ref.encode()).hexdigest()[:16]
    f = cache / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    t = title_of(ref)
    r = client.get("https://api.openalex.org/works", params={"search": t, "per-page": 5})
    time.sleep(1.0)
    best, score = None, 0.0
    for w in r.json().get("results", []):
        s = difflib.SequenceMatcher(None, norm(t), norm(w.get("title") or "")).ratio()
        if s > score:
            best, score = w, s
    rec = {"reference": ref, "query_title": t, "match_score": round(score, 3), "resolved": score >= 0.9}
    if best is not None and score >= 0.9:
        rec.update({"openalex": best["id"], "doi": best.get("doi"), "title": best.get("title"), "type": best.get("type"),
                    "year": best.get("publication_year"),
                    "venue": ((best.get("primary_location") or {}).get("source") or {}).get("display_name"),
                    "abstract": abstract(best.get("abstract_inverted_index"))})
    f.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def main(cit: Path, cache: Path, out: Path):
    cache.mkdir(parents=True, exist_ok=True)
    refs = json.loads(cit.read_text())["references"]
    with httpx.Client(timeout=60, headers=UA) as c:
        res = {k: resolve(v, cache, c) for k, v in refs.items()}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    ok = sum(r["resolved"] for r in res.values()); ab = sum(bool(r.get("abstract")) for r in res.values())
    print(f"{len(res)} references: {ok} resolved (title sim ≥ 0.9), {ab} with abstract")
    for k, r in res.items():
        if not r["resolved"]:
            print(f"  [{k}] unresolved ({r['match_score']}): {r['query_title'][:90]}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
