"""Bibliographic API clients with quota handling and fallbacks (OpenAlex's free daily credits ran out
mid-run and the resolver cached the 429s as "no match").

Order: OpenAlex (optional OPENALEX_API_KEY from .env) → Crossref (1 req/s polite) for resolution/metadata/retractions →
OpenCitations COCI for forward/backward citations by DOI. Failures are raised, never cached.
"""
from __future__ import annotations

import difflib
import html
import re
import time

import httpx

from tools.resolve_refs import norm

UA = {"User-Agent": "MK_paper_review-research/0.1 (literature pipeline)"}


class QuotaExceeded(RuntimeError):
    pass


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a or ""), norm(b or "")).ratio()


def _get(client: httpx.Client, url: str, params=None, *, tries: int = 4, quota_hosts=("api.openalex.org",)) -> httpx.Response:
    for attempt in range(tries):
        r = client.get(url, params=params)
        if r.status_code == 429:
            wait = int(r.headers.get("retry-after", "0") or 0)
            if any(h in url for h in quota_hosts) and (wait > 120 or r.headers.get("x-ratelimit-remaining") in ("0", "5")):
                raise QuotaExceeded(f"{url.split('/')[2]}: daily quota exhausted (retry-after {wait}s)")
            time.sleep(min(60, max(2 ** attempt, wait)))
            continue
        if r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        return r
    raise RuntimeError(f"{url}: HTTP {r.status_code} after {tries} tries")


# ------------------------------------------------------------------ OpenAlex
class OpenAlex:
    base = "https://api.openalex.org"

    def __init__(self, client: httpx.Client, api_key: str | None = None):
        self.c, self.key, self.dead = client, api_key, False

    def get(self, path: str, params: dict | None = None) -> dict:
        if self.dead:
            raise QuotaExceeded("openalex: quota exhausted earlier in this run")
        p = dict(params or {})
        if self.key:
            p["api_key"] = self.key
        try:
            r = _get(self.c, f"{self.base}{path}", p)
        except QuotaExceeded:
            self.dead = True
            raise
        time.sleep(0.15 if self.key else 1.0)
        r.raise_for_status()
        return r.json()


# ------------------------------------------------------------------ Crossref
def _crossref_record(it: dict) -> dict:
    ab = it.get("abstract")
    if ab:
        ab = html.unescape(re.sub(r"<[^>]+>", " ", ab))
        ab = " ".join(ab.split())
    return {"doi": (it.get("DOI") or "").lower() or None, "title": " ".join((it.get("title") or [""])[0].split()),
            "type": it.get("type"), "venue": (it.get("container-title") or [None])[0],
            "year": ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0], "abstract": ab or None,
            "references": [r.get("DOI", "").lower() for r in it.get("reference") or [] if r.get("DOI")]}


class Crossref:
    base = "https://api.crossref.org"

    def __init__(self, client: httpx.Client):
        self.c = client

    def search_title(self, title: str) -> tuple[dict | None, float]:
        r = _get(self.c, f"{self.base}/works", {"query.bibliographic": title, "rows": 5})
        time.sleep(1.0)
        r.raise_for_status()
        items = r.json()["message"]["items"]
        best = max(items, key=lambda i: sim(title, (i.get("title") or [""])[0]), default=None)
        return (_crossref_record(best), sim(title, (best.get("title") or [""])[0])) if best else (None, 0.0)

    def work(self, doi: str) -> dict | None:
        r = _get(self.c, f"{self.base}/works/{doi}")
        time.sleep(1.0)
        return _crossref_record(r.json()["message"]) if r.status_code == 200 else None

    def retracted(self, doi: str) -> bool | None:
        """True if a retraction notice updates this DOI (Crossref 'updates' filter)."""
        r = _get(self.c, f"{self.base}/works", {"filter": f"updates:{doi}", "rows": 20})
        time.sleep(1.0)
        if r.status_code != 200:
            return None
        for it in r.json()["message"]["items"]:
            for u in it.get("update-to") or []:
                if u.get("DOI", "").lower() == doi.lower() and "retract" in (u.get("type") or "").lower():
                    return True
        return False


# ------------------------------------------------------------------ OpenCitations
class OpenCitations:
    base = "https://api.opencitations.net/index/v2"

    def __init__(self, client: httpx.Client):
        self.c = client

    def _dois(self, kind: str, doi: str, field: str, limit: int) -> list[str]:
        r = _get(self.c, f"{self.base}/{kind}/doi:{doi}")
        time.sleep(0.5)
        if r.status_code != 200:
            return []
        out = []
        for row in r.json():
            m = re.search(r"doi:(\S+)", row.get(field, ""))
            if m:
                out.append(m.group(1).lower())
        return out[:limit]

    def citing(self, doi: str, limit: int = 25) -> list[str]:
        return self._dois("citations", doi, "citing", limit)

    def references(self, doi: str, limit: int = 50) -> list[str]:
        return self._dois("references", doi, "cited", limit)


# ------------------------------------------------------------------ Semantic Scholar (abstract backfill)
def s2_abstracts(dois: list[str], client: httpx.Client, chunk: int = 400) -> dict[str, str]:
    """Abstracts by DOI from the Semantic Scholar batch endpoint (one request per `chunk` DOIs; Crossref has
    no abstracts for most IEEE papers, and screening an empty abstract can only return 'unsure')."""
    out: dict[str, str] = {}
    for i in range(0, len(dois), chunk):
        part = dois[i:i + chunk]
        for attempt in range(5):
            r = client.post("https://api.semanticscholar.org/graph/v1/paper/batch", params={"fields": "abstract,externalIds"},
                            json={"ids": [f"DOI:{d}" for d in part]}, timeout=120)
            if r.status_code != 429:
                break
            time.sleep(5 * 2 ** attempt)
        if r.status_code != 200:
            continue
        for d, rec in zip(part, r.json()):
            if rec and rec.get("abstract"):
                out[d.lower()] = rec["abstract"]
        time.sleep(1.5)
    return out
