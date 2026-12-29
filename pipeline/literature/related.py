"""S1 lane B: missing prior art — what should the manuscript have cited?

1. protocol  — the local model drafts review question, inclusion/exclusion criteria and 3–5 OpenAlex boolean
               queries from the manuscript (local call; manuscript text stays here). Written to
               `search_protocol.json` with `approved: false`; search runs only after approval, because the
               queries are the one thing that leaves the machine (local_only, CLAUDE.md rule 2).
2. search    — JevRev `search_openalex` per query + arXiv API + forward citations of the cited works (OpenAlex
               `cites:` filter); JevRev `deduplicate`; drop records already cited or the manuscript itself.
3. screen    — JevRev `screen_all_async` with the local fast judge; JevRev's decision rule (no validated
               threshold ⇒ nothing is auto-excluded; with hand labels, `validate.choose_threshold`).
"""
from __future__ import annotations

import asyncio
import difflib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
try:
    from jevrev.protocol import _query_problems
    from jevrev.screen import screen_all_async
    from jevrev.search import SearchHit, deduplicate, normalize_doi, search_openalex, _invert_abstract
except ModuleNotFoundError:   # jevrev not installed here: pure helpers (manuscript_head) still import; Jev calls raise below
    def _need_jevrev(*a, **k):
        raise ModuleNotFoundError("jevrev is not installed in this environment")
    _query_problems = screen_all_async = deduplicate = normalize_doi = search_openalex = _invert_abstract = _need_jevrev
    SearchHit = object

from tools.resolve_refs import norm

UA = {"User-Agent": "MK_paper_review-research/0.1 (related-work search)"}
PROTO_PROMPT = """You prepare a literature search for reviewing the manuscript below. Using ONLY its title and
abstract (and the titles of the works it cites, if given), write a JSON object with:
  "review_question": one sentence — what prior work would a reviewer check this manuscript against?
  "inclusion": inclusion criteria for prior work the authors should know: the same problem; a method the
               manuscript builds on, uses, or should compare against; or the same system setting (narrow
               criteria judged most of the manuscript's own references off-topic)
  "exclusion": exclusion criteria (clearly different problem/setting; non-research items)
  "queries": 4 to 6 OpenAlex title/abstract boolean queries; use AND, OR, parentheses and "quoted phrases";
             no wildcards (*), no commas. Each query has AT MOST TWO concept groups joined by AND, and each group
             ORs 2-4 synonyms, e.g. ("joint radar communication" OR "integrated sensing and communication" OR ISAC)
             AND ("unique word" OR "guard interval"). Broad enough to return dozens to hundreds of papers each.
Return the JSON object only.

TITLE: {title}
ABSTRACT: {abstract}
{cited}"""
CITED_BLOCK = """
WORKS THE MANUSCRIPT ALREADY CITES (titles; they show the field as the authors see it — the inclusion criteria must
cover work like these, exp22-A2: criteria drafted from the abstract alone excluded most of them):
{titles}
"""


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def manuscript_head(mdir: Path) -> tuple[str, str]:
    """Title and abstract from the first page of the sanitised reading-order text (heuristic)."""
    if (mdir / "source_title.txt").exists():   # exact title from the LaTeX source (latex_cites)
        src_title = (mdir / "source_title.txt").read_text().strip()
    else:
        src_title = None
    p = mdir / "text_order_sanitized.txt"
    t = (p if p.exists() else mdir / "text_order.txt").read_text(errors="replace").split("\f")[0]
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    # an author line names at least two people: "First Last and First Last" / "First Last, First Last" (a title line
    # like "Integrated Sensing and Communication" has one word after "and")
    author_line = re.compile(r"\b(Member|Fellow|IEEE)\b|^([A-Z][a-z]+\.?\s){1,3}[A-Z][a-z'-]+(\s+and\s+|,\s*)"
                             r"[A-Z][a-z]+\.?\s+[A-Z]")
    tl = []
    for l in lines[:8]:
        if re.fullmatch(r"\d+", l) or re.search(r"arxiv|@|\d{4}\.\d{4,5}|\bVOL\.\s*\d|CLASS FILES", l, re.I):   # running heads
            continue
        if author_line.search(l) or re.search(r"[∗†‡§]", l) or (l.count(",") >= 2 and re.search(r"\band\b", l)):
            break   # author lines: names with affiliation marks (∗ † ‡ §) or "A, B, and C"
        tl.append(l)
    title = src_title or " ".join(tl)[:300]
    m = re.search(r"Abstract\W+(.*?)(?:Index Terms|Keywords|I\.\s+INTRODUCTION|1\s+Introduction)", t, re.S | re.I)
    abstract = " ".join((m.group(1) if m else " ".join(lines[4:40])).split())[:2500]
    return title, abstract


def draft_protocol(mdir: Path, url: str, model: str, out: Path, cited_titles: list[str] | None = None) -> dict:
    title, abstract = manuscript_head(mdir)
    cited = CITED_BLOCK.format(titles="\n".join(f"- {t}" for t in cited_titles[:60])) if cited_titles else ""
    r = httpx.post(f"{url}/chat/completions", timeout=600, json={
        "model": model, "temperature": 0, "max_tokens": 2000, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": PROTO_PROMPT.format(title=title, abstract=abstract, cited=cited)}]})
    text = r.json()["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    proto = json.loads(m.group(0)) if m else {}
    proto["queries"] = [q for q in proto.get("queries", []) if isinstance(q, str)]
    proto["query_problems"] = {q: _query_problems("openalex", q) for q in proto["queries"]}
    proto.update({"manuscript_title": title, "approved": False,
                  "note": "Queries leave the machine. Edit if needed, then set approved: true."})
    out.write_text(json.dumps(proto, indent=1, ensure_ascii=False))
    return proto


class SearchFailed(RuntimeError):
    pass


def _arxiv(query: str, client: httpx.Client, limit: int = 50) -> list[SearchHit]:
    terms = [t for t in re.findall(r'"([^"]+)"|(\w[\w-]+)', query)]
    words = [a or b for a, b in terms if (a or b).upper() not in ("AND", "OR", "NOT")][:6]
    q = " AND ".join(f'abs:"{w}"' if " " in w else f"abs:{w}" for w in words)
    r = None
    for attempt in range(3):   # 2026-10-09: one arXiv read timeout aborted a whole search run
        try:
            r = client.get("https://export.arxiv.org/api/query", params={"search_query": q, "max_results": limit}, timeout=60)
            break
        except httpx.TransportError:
            time.sleep(10 * 2 ** attempt)
    time.sleep(3.1)
    if r is None:
        raise SearchFailed(f"arXiv unreachable for query {q!r}")
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    hits = []
    if r.status_code == 200:
        for e in ET.fromstring(r.text).findall("a:entry", ns):
            aid = (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1]
            hits.append(SearchHit(source_db="arxiv", title=" ".join((e.findtext("a:title", "", ns) or "").split()),
                                  abstract=" ".join((e.findtext("a:summary", "", ns) or "").split()),
                                  doi=normalize_doi(e.findtext("x:doi", None, ns)),
                                  year=int((e.findtext("a:published", "0000", ns) or "0000")[:4]),
                                  venue="arXiv", pdf_url=f"https://arxiv.org/pdf/{aid}", raw_id=f"arxiv:{aid}"))
    return hits


def _ieee(query: str, client: httpx.Client, key: str, limit: int = 100) -> list[SearchHit]:
    """IEEE Xplore metadata search (titles, abstracts, DOIs; the API key covers metadata — no full text needed).
    Most prior art in this field is IEEE, and OpenAlex/arXiv miss
    recent IEEE papers. One request per query; the free key allows ~200 calls/day."""
    r = None
    for attempt in range(3):
        try:
            r = client.get("https://ieeexploreapi.ieee.org/api/v1/search/articles", timeout=60,
                           params={"apikey": key, "format": "json", "querytext": query, "max_records": limit})
            break
        except httpx.TransportError:
            time.sleep(10 * 2 ** attempt)
    if r is None or r.status_code != 200:
        raise SearchFailed(f"IEEE Xplore HTTP {getattr(r, 'status_code', 'unreachable')} for {query!r}")
    hits = []
    for a in r.json().get("articles") or []:
        hits.append(SearchHit(source_db="ieee", title=" ".join((a.get("title") or "").split()),
                              abstract=" ".join((a.get("abstract") or "").split()), doi=normalize_doi(a.get("doi")),
                              year=int(a.get("publication_year") or 0) or None, venue=a.get("publication_title"),
                              pdf_url=None, raw_id=f"ieee:{a.get('article_number')}"))
    time.sleep(0.5)
    return hits


def _citing(openalex_id: str, client: httpx.Client, limit: int = 25) -> list[SearchHit]:
    wid = openalex_id.rsplit("/", 1)[-1]
    r = client.get("https://api.openalex.org/works", params={"filter": f"cites:{wid}", "per-page": limit,
                                                            "sort": "cited_by_count:desc"})
    time.sleep(1.0)
    hits = []
    for w in (r.json().get("results", []) if r.status_code == 200 else []):
        hits.append(SearchHit(source_db="openalex-cites", title=w.get("title") or "",
                              abstract=_invert_abstract(w.get("abstract_inverted_index")), doi=normalize_doi(w.get("doi")),
                              year=w.get("publication_year"),
                              venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                              pdf_url=(w.get("best_oa_location") or {}).get("pdf_url"), citations=w.get("cited_by_count"),
                              raw_id=w.get("id")))
    return hits


def _referenced(openalex_id: str, client: httpx.Client, limit: int = 50) -> list[SearchHit]:
    """Backward snowballing: the works this reference itself cites."""
    wid = openalex_id.rsplit("/", 1)[-1]
    r = client.get(f"https://api.openalex.org/works/{wid}", params={"select": "referenced_works"})
    time.sleep(1.0)
    ids = (r.json().get("referenced_works") or [])[:limit] if r.status_code == 200 else []
    hits = []
    for i in range(0, len(ids), 50):
        chunk = "|".join(x.rsplit("/", 1)[-1] for x in ids[i:i + 50])
        rr = client.get("https://api.openalex.org/works", params={"filter": f"openalex:{chunk}", "per-page": 50})
        time.sleep(1.0)
        for w in (rr.json().get("results", []) if rr.status_code == 200 else []):
            hits.append(SearchHit(source_db="openalex-refs", title=w.get("title") or "",
                                  abstract=_invert_abstract(w.get("abstract_inverted_index")), doi=normalize_doi(w.get("doi")),
                                  year=w.get("publication_year"),
                                  venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                                  pdf_url=(w.get("best_oa_location") or {}).get("pdf_url"), citations=w.get("cited_by_count"),
                                  raw_id=w.get("id")))
    return hits


def _from_crossref(dois: list[str], cr, label: str) -> list[SearchHit]:
    hits = []
    for d in dois:
        rec = cr.work(d)
        if rec:
            hits.append(SearchHit(source_db=label, title=rec["title"], abstract=rec["abstract"] or "", doi=rec["doi"],
                                  year=rec["year"], venue=rec["venue"], raw_id=f"doi:{rec['doi']}"))
    return hits


def search(proto: dict, library: dict, out: Path, *, per_query: int = 100, citing_per_ref: int = 25,
           refs_per_ref: int = 50, year_from: int | None = None) -> list[dict]:
    """Keyword queries (OpenAlex boolean + arXiv) and snowballing (forward + backward citations of every cited work).
    OpenAlex first; when its quota is gone: queries run on arXiv only (logged) and snowballing uses OpenCitations DOIs
    + Crossref metadata."""
    from pipeline.literature.scholarly import Crossref, OpenCitations, QuotaExceeded
    if not proto.get("approved"):
        raise PermissionError("search_protocol.json is not approved (queries leave the machine)")
    log, hits, prov = [], [], []
    from pipeline.literature.library import _env_key
    ieee_key = _env_key("IEEE_XPLORE_API_KEY", Path(__file__).resolve().parents[2])
    from pipeline.literature.library import Retrying
    with httpx.Client(timeout=60, headers=UA) as c0:
        c = Retrying(c0)    # one "connection reset" aborted the search
        cr, oc, oa_ok = Crossref(c), OpenCitations(c), True
        for q in proto["queries"]:
            if oa_ok:
                try:
                    got = search_openalex(q, limit=per_query, year_from=year_from, client=c)
                    log.append({"database": "openalex", "query": q, "matched": got.total, "retrieved": len(got.hits)})
                    hits += got.hits; time.sleep(1.0)
                except httpx.HTTPStatusError as err:
                    if err.response.status_code != 429:
                        raise
                    oa_ok = False
                    log.append({"database": "openalex", "query": q, "matched": None, "retrieved": 0,
                                "note": "quota exhausted — remaining queries on arXiv only"})
            try:
                ax = _arxiv(q, c)
                log.append({"database": "arxiv", "query": q, "matched": None, "retrieved": len(ax)})
            except SearchFailed as err:   # logged in the Search log sheet, never silently dropped
                ax = []
                log.append({"database": "arxiv", "query": q, "matched": None, "retrieved": 0, "note": f"FAILED: {err}"})
            hits += ax
            if ieee_key:
                try:
                    ih = _ieee(q, c, ieee_key)
                    log.append({"database": "ieee", "query": q, "matched": None, "retrieved": len(ih)})
                except SearchFailed as err:
                    ih = []
                    log.append({"database": "ieee", "query": q, "matched": None, "retrieved": 0, "note": f"FAILED: {err}"})
                hits += ih
        (out / "query_hits.jsonl").write_text("".join(json.dumps({"doi": h.doi, "title": h.title, "db": h.source_db}) + "\n" for h in hits))
        for rid, e in library.items():
            got = []
            if oa_ok and e.openalex:
                try:
                    cit, ref = _citing(e.openalex, c, citing_per_ref), _referenced(e.openalex, c, refs_per_ref)
                    log.append({"database": "openalex-cites", "query": f"cites ref [{rid}]", "matched": None, "retrieved": len(cit)})
                    log.append({"database": "openalex-refs", "query": f"cited by ref [{rid}]", "matched": None, "retrieved": len(ref)})
                    got = cit + ref
                except (QuotaExceeded, httpx.HTTPStatusError):
                    oa_ok = False
                except (httpx.TransportError, RuntimeError) as err:
                    log.append({"database": "openalex", "query": f"ref [{rid}]", "matched": None, "retrieved": 0,
                                "note": f"FAILED: {type(err).__name__}"})
            if not got and e.doi:
                try:
                    cit = _from_crossref(oc.citing(e.doi, citing_per_ref), cr, "opencitations-cites")
                    ref = _from_crossref(oc.references(e.doi, refs_per_ref), cr, "opencitations-refs")
                    log.append({"database": "opencitations-cites", "query": f"cites ref [{rid}]", "matched": None, "retrieved": len(cit)})
                    log.append({"database": "opencitations-refs", "query": f"cited by ref [{rid}]", "matched": None, "retrieved": len(ref)})
                    got = cit + ref
                except (httpx.TransportError, httpx.HTTPStatusError, RuntimeError) as err:   # logged, never fatal
                    log.append({"database": "opencitations", "query": f"ref [{rid}]", "matched": None, "retrieved": 0,
                                "note": f"FAILED: {type(err).__name__}"})
            hits += got
            prov += [(f"ref{rid}", h) for h in got]
        (out / "provenance.jsonl").write_text("".join(json.dumps({"origin": o, "doi": h.doi, "title": h.title}) + "\n" for o, h in prov))
    retrieved = len(hits)
    hits = deduplicate(hits)
    from pipeline.literature.scholarly import s2_abstracts
    try:
        with httpx.Client(timeout=120, headers=UA) as c:
            ab = s2_abstracts([h.doi for h in hits if h.doi and not h.abstract], Retrying(c))
    except (httpx.TransportError, httpx.HTTPStatusError, RuntimeError):
        ab = {}
    for h in hits:
        if not h.abstract and h.doi and h.doi.lower() in ab:
            h.abstract = ab[h.doi.lower()]
    log.append({"database": "semanticscholar", "query": "abstract backfill", "matched": None, "retrieved": len(ab)})
    cited_dois = {(e.doi or "").lower() for e in library.values() if e.doi}
    cited_titles = [e.title or "" for e in library.values() if e.title]
    mt = norm(proto.get("manuscript_title", ""))
    rows = []
    for h in hits:
        cited = (h.doi or "").lower() in cited_dois or any(_sim(h.title, t) >= 0.9 for t in cited_titles)
        self_ = _sim(h.title, proto.get("manuscript_title", "")) >= 0.85 or (len(norm(h.title)) > 20 and norm(h.title) in mt)
        rows.append({**h.to_dict(), "already_cited": cited, "is_manuscript": self_})
    (out / "search_log.json").write_text(json.dumps({"queries": log, "retrieved": retrieved, "after_dedup": len(rows)}, indent=1))
    (out / "hits.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def check_screen(res) -> None:
    """A judge outage must not pass as "unsure": fail above 1 % errors. A screen that keeps almost nothing of a large set is broken."""
    failed = [r for r in res if str(r.reason).startswith("screening failed")]
    if len(failed) > 0.01 * len(res):
        raise RuntimeError(f"literature judge failed on {len(failed)} of {len(res)} records: {failed[0].reason[:200]}")
    kept = sum(r.choice != "exclude" for r in res)
    if len(res) >= 200 and kept < 0.005 * len(res):
        raise RuntimeError(f"screening kept {kept} of {len(res)} records: the queries or the threshold are wrong")


async def screen(proto: dict, rows: list[dict], url: str, model: str, threshold: float | None = None) -> list[dict]:
    from localjev import AsyncLocalJev
    todo = [r for r in rows if not r["already_cited"] and not r["is_manuscript"]]
    async with AsyncLocalJev(model, url, max_in_flight=64) as judge:
        res = await screen_all_async(judge, proto["review_question"], todo, inclusion_criteria=proto["inclusion"],
                                     exclusion_criteria=proto["exclusion"], threshold=threshold, concurrency=64)
    check_screen(res)
    by_id = {r.record_id: r for r in res}
    for r in rows:
        s = by_id.get(r["id"])
        if s is None:
            r.update({"screen_choice": "not screened", "p_include": None, "retrieve": False, "needs_human": False,
                      "reason": "already cited" if r["already_cited"] else "the manuscript itself"})
        else:
            r.update({"screen_choice": s.choice, "p_include": round(float(s.probabilities.get("include", 0.0)), 4),
                      "retrieve": s.retrieve, "needs_human": s.needs_human, "reason": s.reason})
    return rows


def run_screen(proto, rows, url, model, threshold=None):
    return asyncio.run(screen(proto, rows, url, model, threshold))
