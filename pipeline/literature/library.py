"""S1 lane A, step 1–2: the closed literature library of a manuscript.

For every reference-list entry: resolve to an OpenAlex work (title similarity ≥ 0.9, else unresolved — never
guessed), record DOI, type, retraction status, then fetch full text in this order:
  1. arXiv version (OpenAlex location on arXiv, else arXiv title search with similarity ≥ 0.9)
  2. OpenAlex open-access PDF (best_oa_location / any location with a pdf_url)
  3. Elsevier TDM full text (DOI prefix 10.1016, ELSEVIER_API_KEY from the project .env)
  4. none → listed as `needs_human`
3GPP specifications (TS/TR xx.yyy) are not in OpenAlex: their ETSI republication (free PDF) is fetched first.
Every stored file gets sha256 + source URL in `library/manifest.jsonl`. Only bibliographic data (titles, DOIs)
leaves the machine; manuscript text never does. With a shared paper store configured (store.py), it is asked before any
full text is downloaded, and what is downloaded is put into it.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import html
import importlib
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from tools.resolve_refs import abstract as _abstract, norm, title_of
from pipeline.literature import store as paperstore
from pipeline.urlsafe import clean_url

UA = {"User-Agent": "MK_paper_review-research/0.1 (literature library)"}
OPENALEX = "https://api.openalex.org/works"
ARXIV_API = "https://export.arxiv.org/api/query"
ELSEVIER = "https://api.elsevier.com/content/article/doi/"
MIN_SIM = 0.9
ETSI = "https://www.etsi.org/deliver/"
ETSI_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) MK_paper_review-research/0.1"}   # ETSI drops unknown agents
SPEC = re.compile(r"\b(TS|TR)\W{0,3}(\d{2})\.(\d{3})\b")
ETSI_DIR = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})\s+\d{1,2}:\d{2}\s+[AP]M\s+&lt;dir&gt;\s+"
                      r'<A HREF="([^"]+/(\d+)\.(\d+)\.(\d+)_(\d+)/)"', re.I)


@dataclass
class LibraryEntry:
    rid: str
    reference: str
    resolved: bool = False
    match_score: float = 0.0
    openalex: str | None = None
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    venue: str | None = None
    type: str | None = None
    is_retracted: bool | None = None
    abstract: str | None = None
    fulltext_source: str | None = None      # arxiv | oa_pdf | elsevier_tdm | None
    fulltext_url: str | None = None
    pdf: str | None = None                  # path relative to library dir
    text: str | None = None                 # extracted text path relative to library dir
    sha256: str | None = None
    needs_human: bool = False
    licence: str | None = None              # as OpenAlex states it for the copy fetched; None = unknown
    notes: list[str] = field(default_factory=list)


IEEE = "https://ieeexploreapi.ieee.org/api/v1/search/"
IEEE_RECORD = "IEEE Xplore API record"      # first line of a stored IEEE text; identity.py reads the lines under it


def ieee_record(a: dict) -> str:
    """What the API states about the article it serves. The full text is body only, so this is stored above it."""
    def line(v) -> str:
        return " ".join(html.unescape(re.sub(r"<[^>]+>", "", str(v or ""))).split())
    authors = "; ".join(line(x.get("full_name")) for x in (a.get("authors") or {}).get("authors") or [])
    return f"{IEEE_RECORD}\ndoi: {line(a.get('doi'))}\ntitle: {line(a.get('title'))}\nauthors: {authors}\n"


def _ieee_str(node) -> str:
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(_ieee_str(n) for n in node)
    if isinstance(node, dict):
        return "".join(_ieee_str(v) for k, v in node.items() if k not in ("attr", "id", "label", "title", "sec"))
    return ""


def ieee_text(body: dict) -> str:
    """IEEE full-text JSON → plain text; every section starts with a "§ <label> <title>" line (evidence.SECTION)."""
    out = []

    def walk(secs):
        for sec in secs or []:
            out.append(f"\n§ {sec.get('label', '')} {_ieee_str(sec.get('title'))}".rstrip())
            for para in sec.get("p") or []:
                out.append(" ".join(_ieee_str(para).split()))
            walk(sec.get("sec"))
    walk(body.get("sec"))
    return "\n\n".join(out)


def spec_of(ref: str) -> tuple[str, str, str] | None:
    """("TS", "38", "213") for a 3GPP specification reference, else None."""
    m = SPEC.search(ref) if re.search(r"\b3GPP\b", ref, re.I) else None
    return (m.group(1).upper(), m.group(2), m.group(3)) if m else None


def pick_version(listing: str, ref: str) -> tuple[str, str] | None:
    """ETSI version directory for a reference: the stated version (V17.2.0), else the newest of the stated release
    (Rel-17), else the newest dated in or before the reference's year, else the newest. Returns (url path, why)."""
    dirs = [(tuple(int(x) for x in d[4:7]), int(d[2]), d[3]) for d in ETSI_DIR.findall(listing)]  # (version, year, path)
    if not dirs:
        return None
    v = re.search(r"\b[Vv](\d+)\.(\d+)\.(\d+)\b", ref)
    if v:
        want = tuple(int(x) for x in v.groups())
        hit = [d for d in dirs if d[0] == want]
        if hit:
            return hit[0][2], f"version V{'.'.join(map(str, want))} as cited"
    r = re.search(r"\bRel(?:ease)?\W{0,2}(\d{1,2})\b", ref, re.I)
    if r:
        hit = [d for d in dirs if d[0][0] == int(r.group(1))]
        if hit:
            return max(hit)[2], f"newest version of Release {r.group(1)} (no version cited)"
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", ref)]
    if years:
        hit = [d for d in dirs if d[1] <= max(years)]
        if hit:
            return max(hit)[2], f"newest version published by {max(years)} (no version or release cited)"
    return max(dirs)[2], "newest version (no version, release or year cited)"


def safe_rid(rid: str) -> str:
    """Reference ids come from S0 (an untrusted PDF) and become file names: allow [A-Za-z0-9._-], no '..'."""
    s = re.sub(r"[^A-Za-z0-9._-]", "_", str(rid)).strip(".")
    if not s or ".." in s:
        raise ValueError(f"unsafe reference id: {rid!r}")
    return s


ARXIV_ID = r"([0-9]{4}\.[0-9]{4,5})"


def arxiv_in_work(work: dict) -> str | None:
    for loc in work.get("locations") or []:
        url = (loc.get("landing_page_url") or "") + " " + (loc.get("pdf_url") or "")
        m = re.search(r"arxiv\.org/(?:abs|pdf)/" + ARXIV_ID, url)
        if m:
            return m.group(1)
    return None


def licence_of(work: dict, source: str, url: str) -> str | None:
    """The licence OpenAlex gives for the copy that was fetched, not for some other copy of the same work."""
    for loc in [work.get("best_oa_location") or {}, *(work.get("locations") or [])]:
        same = (source == "arxiv" and "arxiv.org" in f"{loc.get('landing_page_url')} {loc.get('pdf_url')}") or (
            source == "oa_pdf" and clean_url(loc.get("pdf_url") or "") == url)
        if same and loc.get("license"):
            return loc["license"]
    return None


def _client() -> httpx.Client:
    """MKPR_HTTP=module:callable replaces the downloader (tests use a fake one)."""
    spec = os.environ.get("MKPR_HTTP")
    if spec:
        mod, name = spec.split(":")
        return getattr(importlib.import_module(mod), name)()
    return httpx.Client(timeout=60, headers=UA, follow_redirects=True)


def extract_text(pdf: Path) -> str:
    """Reading-order text (no -layout: layout mode interleaves the two columns of IEEE papers and hyphenates
    across line breaks, so a correctly copied quote cannot be found — exp21)."""
    return subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def _env_key(name: str, root: Path) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = root / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            v = re.split(r"(?:^|\s)#", v, maxsplit=1)[0].strip().strip("'\"")   # drop inline "# comment" (2026-10-09:
            if k.strip() == name and v:                                         # comments were sent as key values)
                return v
    return None


class Retrying:
    """httpx.Client wrapper: network errors are retried (3 tries, backoff) before they reach the caller.
    exp22/a single read timeout from arXiv aborted a whole search / review."""
    def __init__(self, client: httpx.Client, tries: int = 3, root: Path | None = None):
        self.c, self.tries = client, tries
        root = root or Path(__file__).resolve().parents[2]
        oa = _env_key("OPENALEX_API_KEY", root) or _env_key("OPENALEX_KEY", root)
        s2 = _env_key("SEMANTIC_SCHOLAR_API_KEY", root)
        # credentials per host, attached to every call through this client (JevRev's search_openalex takes no key):
        # without them OpenAlex/S2 share one anonymous daily budget per network IP (2026-10-13: HTTP 429 all day)
        self.auth = {"api.openalex.org": ({"api_key": oa} if oa else {}, {}),
                     "api.semanticscholar.org": ({}, {"x-api-key": s2} if s2 else {})}

    def _with_auth(self, url, kw):
        for host, (params, headers) in self.auth.items():
            if host in str(url):
                if params:
                    kw["params"] = {**dict(kw.get("params") or {}), **params}
                if headers:
                    kw["headers"] = {**dict(kw.get("headers") or {}), **headers}
        return kw

    def _call(self, fn, *a, **kw):
        if a:
            kw = self._with_auth(a[0], kw)
        for k in range(self.tries):
            try:
                return fn(*a, **kw)
            except httpx.TransportError:
                if k == self.tries - 1:
                    raise
                time.sleep(5 * 2 ** k)

    def get(self, *a, **kw):
        return self._call(self.c.get, *a, **kw)

    def post(self, *a, **kw):
        return self._call(self.c.post, *a, **kw)

    def __getattr__(self, name):
        return getattr(self.c, name)


def _legacy_title_of(ref: str) -> str:
    """title_of as it was before A4 (opening quote “ or " only): used only to decide whether an old cache entry may be reused."""
    m = re.search(r"[“\"]([^”\"]{8,})[”\"]", ref)
    return (m.group(1) if m else ref).strip().rstrip(",.")


class Library:
    def __init__(self, libdir: Path, *, client: httpx.Client | None = None, project_root: Path | None = None,
                 delay: float = 1.0):
        self.dir = libdir
        (libdir / "pdf").mkdir(parents=True, exist_ok=True)
        (libdir / "text").mkdir(exist_ok=True)
        (libdir / "openalex").mkdir(exist_ok=True)
        self.http = Retrying(client or _client())
        self.store = paperstore.PaperStore.configured()
        self.owner = str(libdir.resolve())     # restricted copies stay with this job
        self.root = project_root or Path(__file__).resolve().parents[2]
        self.delay = delay
        from pipeline.literature.scholarly import Crossref, OpenAlex
        self.oa = OpenAlex(self.http, _env_key("OPENALEX_API_KEY", self.root) or _env_key("OPENALEX_KEY", self.root))
        self.cr = Crossref(self.http)

    # ---------------------------------------------------------------- resolve
    def resolve(self, rid: str, ref: str) -> LibraryEntry:
        """OpenAlex title search; Crossref if OpenAlex has no ≥ 0.9 match or its quota is gone. Only successful
        lookups are cached."""
        from pipeline.literature.scholarly import QuotaExceeded
        e = LibraryEntry(rid=rid, reference=ref)
        t = title_of(ref)
        # cache key: the reference string, as before; when the title extraction changed since those entries were written (A4: ” as an
        # opening quote), the key includes the new title so that a stale match found with the raw string is never reused
        ckey = ref if t == _legacy_title_of(ref) else ref + "\x00" + t
        cache = self.dir / "openalex" / f"{hashlib.sha256(ckey.encode()).hexdigest()[:16]}.json"
        work = json.loads(cache.read_text()) if cache.exists() else None
        if work is None:
            try:
                cands = self.oa.get("/works", {"search": t, "per-page": 5}).get("results", [])
                work = max(cands, key=lambda w: _sim(t, w.get("title") or ""), default=None) or {}
                cache.write_text(json.dumps(work, ensure_ascii=False))
            except QuotaExceeded as q:
                e.notes.append(str(q))
                work = {}
        if work:
            e.match_score = round(_sim(t, work.get("title") or ""), 3)
        if work and e.match_score >= MIN_SIM:
            e.resolved = True
            e.openalex, e.title, e.year = work.get("id"), work.get("title"), work.get("publication_year")
            e.doi = (work.get("doi") or "").replace("https://doi.org/", "") or None
            e.venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
            e.type, e.is_retracted = work.get("type"), work.get("is_retracted")
            e.abstract = _abstract(work.get("abstract_inverted_index"))
            e.__dict__["_work"] = work
            return e
        cr_cache = self.dir / "openalex" / f"cr_{hashlib.sha256(ckey.encode()).hexdigest()[:16]}.json"
        if cr_cache.exists():
            rec, score = json.loads(cr_cache.read_text()), None
            score = _sim(t, rec.get("title") or "") if rec else 0.0
        else:
            rec, score = self.cr.search_title(t)
            cr_cache.write_text(json.dumps(rec or {}, ensure_ascii=False))
        if rec and score >= MIN_SIM:
            e.resolved, e.match_score = True, round(score, 3)
            e.doi, e.title, e.year, e.venue, e.type, e.abstract = (rec["doi"], rec["title"], rec["year"], rec["venue"],
                                                                     rec["type"], rec["abstract"])
            e.is_retracted = self.cr.retracted(rec["doi"]) if rec["doi"] else None
            e.notes.append("resolved via Crossref")
            return e
        e.match_score = max(e.match_score, round(score or 0.0, 3))
        e.notes.append("unresolved: no OpenAlex/Crossref title match ≥ 0.9")
        return e

    # ---------------------------------------------------------------- full text
    def _arxiv_id(self, e: LibraryEntry) -> str | None:
        if known := arxiv_in_work(e.__dict__.get("_work") or {}):
            return known
        title = e.title or title_of(e.reference)
        q = 'ti:"' + re.sub(r'["]', "", title)[:200] + '"'
        r = self.http.get(ARXIV_API, params={"search_query": q, "max_results": 3})
        time.sleep(3.1)  # arXiv API politeness
        if r.status_code != 200:
            return None
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for ent in ET.fromstring(r.text).findall("a:entry", ns):
            t = " ".join((ent.findtext("a:title", "", ns) or "").split())
            if _sim(title, t) >= MIN_SIM:
                m = re.search(r"abs/([0-9]{4}\.[0-9]{4,5})", ent.findtext("a:id", "", ns))
                if m:
                    return m.group(1)
        return None

    def _store_pdf(self, e: LibraryEntry, data: bytes, source: str, url: str) -> bool:
        if not data.startswith(b"%PDF-"):
            return False
        p = self.dir / "pdf" / f"ref{safe_rid(e.rid)}.pdf"
        p.write_bytes(data)
        txt = extract_text(p)
        if len(txt.strip()) < 500:
            e.notes.append(f"{source}: PDF has no usable text layer")
            return False
        r = safe_rid(e.rid)
        (self.dir / "text" / f"ref{r}.txt").write_text(txt)
        e.pdf, e.text = f"pdf/ref{r}.pdf", f"text/ref{r}.txt"
        e.sha256, e.fulltext_source, e.fulltext_url = hashlib.sha256(data).hexdigest(), source, clean_url(url)
        return True

    def fulltext(self, e: LibraryEntry) -> LibraryEntry:
        try:
            safe_rid(e.rid)
        except ValueError as err:
            e.needs_human = True
            e.notes.append(str(err))
            return e
        if not self.store:
            return self._fetch(e)
        wanted = self._store_keys(e)
        with self.store.lock(wanted[0]) if wanted else contextlib.nullcontext():     # no key: nothing to wait for
            if not self._from_store(e, wanted):
                self._fetch(e)
                if e.text:
                    self._to_store(e)
        return e

    def _store_keys(self, e: LibraryEntry) -> list[str]:
        if spec := spec_of(e.reference):
            return [paperstore.spec_key(e.reference, spec)]
        arxiv = arxiv_in_work(e.__dict__.get("_work") or {})
        return paperstore.keys(doi=e.doi, arxiv=arxiv, title=e.title if e.resolved else None)   # unresolved: never by title

    def _from_store(self, e: LibraryEntry, wanted: list[str]) -> bool:
        cited = None if spec_of(e.reference) else re.search(r"arxiv\W{0,3}(?:abs/)?" + ARXIV_ID, e.reference, re.I)
        try:
            hit = self.store.get(wanted, self.owner, year=e.year)
            if not hit and cited:       # an id typed in the manuscript counts only with the right title beside it
                hit = self.store.get(paperstore.keys(arxiv=cited.group(1)), self.owner, named_in=e.reference)
        except OSError as err:
            print(f"paper store: not read ({err})")
            return False
        if not hit:
            return False
        rec, data = hit
        if rec["kind"] == "pdf":
            if not self._store_pdf(e, data, rec["source"], rec["url"]):
                return False
        else:
            self._store_text(e, data, rec["source"], rec["url"])
        e.licence, e.needs_human = rec.get("licence"), False
        e.notes.append(f"from the shared paper store (fetched {rec['date'][:10]}, licence {e.licence or 'unknown'})")
        return True

    def _to_store(self, e: LibraryEntry) -> None:
        work, spec = e.__dict__.get("_work") or {}, spec_of(e.reference)
        e.licence = licence_of(work, e.fulltext_source, e.fulltext_url)
        if spec:        # only ETSI's file is the specification; a fallback search result is not filed under it
            under = [paperstore.spec_key(e.reference, spec)] if e.fulltext_source == "etsi" else []
        else:       # the title of the resolved work only: a reference string comes from an uploaded manuscript
            ax = re.search(r"arxiv\.org/pdf/" + ARXIV_ID, e.fulltext_url)
            under = paperstore.keys(doi=e.doi, arxiv=ax.group(1) if ax else None, title=e.title)
        try:
            self.store.put((self.dir / (e.pdf or e.text)).read_bytes(), under, self.owner, kind="pdf" if e.pdf else "text",
                           source=e.fulltext_source, url=e.fulltext_url, licence=e.licence, title=e.title, year=e.year)
        except OSError as err:
            print(f"paper store: not written ({err})")

    def _store_text(self, e: LibraryEntry, data: bytes, source: str, url: str) -> None:
        r = safe_rid(e.rid)
        (self.dir / "text" / f"ref{r}.txt").write_bytes(data)
        e.text, e.fulltext_source, e.fulltext_url = f"text/ref{r}.txt", source, clean_url(url)
        e.sha256 = hashlib.sha256(data).hexdigest()

    def _fetch(self, e: LibraryEntry) -> LibraryEntry:
        if spec_of(e.reference) and self._etsi(e):
            return e
        if not e.resolved:
            e.needs_human = True
            return e
        ax = self._arxiv_id(e)
        if ax:
            url = f"https://arxiv.org/pdf/{ax}"
            r = self.http.get(url); time.sleep(3.1)
            if r.status_code == 200 and self._store_pdf(e, r.content, "arxiv", url):
                return e
        work = e.__dict__.get("_work") or {}
        if not work and e.doi:   # refresh path: the OpenAlex record is not kept in the manifest — fetch it again
            try:
                r = self.http.get(f"{OPENALEX}/doi:{e.doi}"); time.sleep(self.delay)
                work = r.json() if r.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                work = {}
            e.__dict__["_work"] = work      # the licence of the copy is read from it
        urls = [(work.get("best_oa_location") or {}).get("pdf_url")] + [l.get("pdf_url") for l in work.get("locations") or []]
        for url in dict.fromkeys(u for u in urls if u):
            for attempt in (1, 2):   # a gold-OA PDF missed on one transient refusal; retry once on 403/429/5xx
                try:                     #
                    r = self.http.get(url, **({"headers": ETSI_UA} if attempt == 2 else {})); time.sleep(self.delay)
                except httpx.HTTPError:
                    r = None
                if r is not None and (r.status_code == 200 or r.status_code not in (403, 429, 500, 502, 503, 504)):
                    break
                time.sleep(5)
            if r is not None and r.status_code == 200 and self._store_pdf(e, r.content, "oa_pdf", url):
                return e
            if r is not None:
                e.notes.append(f"oa_pdf: HTTP {r.status_code} for {url[:120]}")
        ikey = _env_key("IEEE_XPLORE_API_KEY", self.root)
        if e.doi and e.doi.startswith("10.1109/") and ikey and self._ieee(e, ikey):
            return e
        key = _env_key("ELSEVIER_API_KEY", self.root)
        if e.doi and e.doi.startswith("10.1016/") and key:
            url = ELSEVIER + e.doi
            r = self.http.get(url, params={"httpAccept": "text/plain"}, headers={"X-ELS-APIKey": key})
            time.sleep(self.delay)
            if r.status_code == 200 and len(r.text) > 5000:  # abstract-only answers are short
                self._store_text(e, r.text.encode(), "elsevier_tdm", url)
                return e
            e.notes.append(f"elsevier_tdm: HTTP {r.status_code}, {len(r.text)} chars (not entitled or abstract only)")
        e.needs_human = True
        return e

    def _etsi(self, e: LibraryEntry) -> bool:
        """3GPP TS/TR xx.yyy → ETSI TS/TR 1xxyyy PDF (same text, free). Version: see pick_version; the choice is noted."""
        kind, series, num = spec_of(e.reference)
        code = int(f"1{series}{num}")
        lo = code // 100 * 100
        base = f"{ETSI}etsi_{kind.lower()}/{lo}_{lo + 99}/{code}/"
        r = self.http.get(base, headers=ETSI_UA); time.sleep(self.delay)
        pick = pick_version(r.text, e.reference) if r.status_code == 200 else None
        if not pick:
            e.notes.append(f"etsi: 3GPP {kind} {series}.{num} not found (HTTP {r.status_code})")
            return False
        path, why = pick
        r = self.http.get("https://www.etsi.org" + path, headers=ETSI_UA); time.sleep(self.delay)
        m = re.search(r'HREF="([^"]+\.pdf)"', r.text or "", re.I) if r.status_code == 200 else None
        if not m:
            e.notes.append(f"etsi: no PDF in {path}")
            return False
        url = "https://www.etsi.org" + m.group(1)
        r = self.http.get(url, headers=ETSI_UA); time.sleep(self.delay)
        if r.status_code != 200 or not self._store_pdf(e, r.content, "etsi", url):
            e.notes.append(f"etsi: PDF download failed (HTTP {r.status_code})")
            return False
        ver = ".".join(str(int(x)) for x in path.rstrip("/").split("/")[-1].split("_")[0].split("."))
        e.title = e.title or f"3GPP {kind} {series}.{num} V{ver}"
        e.type = e.type or "standard"
        e.notes.append(f"3GPP {kind} {series}.{num} via ETSI, V{ver}: {why}")
        return True

    def _ieee(self, e: LibraryEntry, key: str) -> bool:
        """IEEE Xplore API: DOI → article number → full text if open access (CC BY). Paywalled ("LOCKED") articles
        need the institutional auth token (IEEE_XPLORE_AUTH_TOKEN → cltoken), which is not wired until we have one."""
        r = self.http.get(IEEE + "articles", params={"apikey": key, "format": "json", "doi": e.doi})
        time.sleep(self.delay)
        arts = (r.json().get("articles") or []) if r.status_code == 200 else []
        if not arts:
            e.notes.append(f"ieee_xplore: HTTP {r.status_code}, no record")
            return False
        a = arts[0]
        if str(a.get("doi") or "").strip().lower() != e.doi.strip().lower():
            e.notes.append(f"ieee_xplore: asked for DOI {e.doi}, the record states {a.get('doi') or 'none'}; not used")
            return False
        if a.get("access_type") == "LOCKED":
            e.notes.append("ieee_xplore: paywalled (LOCKED); needs institutional auth token or the inbox")
            return False
        url = IEEE + f"document/{a['article_number']}/fulltext"
        r = self.http.get(url, params={"apikey": key, "format": "json"})
        time.sleep(self.delay)
        body = ((r.json().get("response") or {}).get("body") if r.status_code == 200 else None) or {}
        text = ieee_text(body)
        if len(text) < 5000:
            e.notes.append(f"ieee_xplore: HTTP {r.status_code}, {len(text)} chars of full text")
            return False
        self._store_text(e, (ieee_record(a) + text).encode(), "ieee_xplore_oa", url)
        return True

    # ---------------------------------------------------------------- run
    def build(self, references: dict[str, str], *, fetch: bool = True, reuse: Path | None = None) -> list[LibraryEntry]:
        """`reuse`: another library dir; an entry with the identical reference string is copied, not re-fetched."""
        import shutil
        prior = {e.reference: e for e in load(reuse).values()} if reuse and (reuse / "manifest.jsonl").exists() else {}
        out = []
        for rid, ref in references.items():
            if ref in prior:
                e = LibraryEntry(**{**asdict(prior[ref]), "rid": rid})
                for kind in ("pdf", "text"):
                    old = getattr(prior[ref], kind)
                    if old:
                        new = f"{kind}/ref{safe_rid(rid)}{Path(old).suffix}"
                        shutil.copy(reuse / old, self.dir / new)
                        setattr(e, kind, new)
                e.notes = e.notes + [f"reused from {reuse}"]
                out.append(e)
                continue
            e = None
            try:
                e = self.resolve(rid, ref)
                if fetch:
                    self.fulltext(e)
            except (httpx.TransportError, httpx.HTTPStatusError, RuntimeError) as err:   # exp28 timeout; HTTP 400
                e = e or LibraryEntry(rid=rid, reference=ref)
                e.needs_human = True
                e.notes.append(f"network failure, not retried further: {type(err).__name__}: {str(err)[:120]}")
            e.__dict__.pop("_work", None)
            out.append(e)
        missing = [e for e in out if e.resolved and e.doi and not e.abstract]
        if missing:
            from pipeline.literature.scholarly import s2_abstracts
            try:
                ab = s2_abstracts([e.doi for e in missing], self.http)
            except (httpx.TransportError, RuntimeError):   # abstracts are a bonus; never abort the review for them
                ab = {}
            for e in missing:
                if e.doi.lower() in ab:
                    e.abstract = ab[e.doi.lower()]
                    e.notes.append("abstract from Semantic Scholar")
        with open(self.dir / "manifest.jsonl", "w") as f:
            for e in out:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        return out


    def refresh(self) -> dict:
        """Retry full text for entries without it (a rerun picks up sources added since). Others are untouched."""
        lib, n = load(self.dir), 0
        for e in lib.values():
            if e.text:
                continue
            try:
                notes = list(e.notes)
                e.notes = []
                self.fulltext(e)
                if e.text:
                    e.needs_human, n = False, n + 1
                e.notes = notes + [x for x in e.notes if x not in notes]
            except (httpx.TransportError, httpx.HTTPStatusError, RuntimeError) as err:
                e.notes.append(f"refresh: network failure: {type(err).__name__}")
        with open(self.dir / "manifest.jsonl", "w") as f:
            for e in lib.values():
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        return {"retried": sum(not e.text for e in lib.values()) + n, "new_full_text": n}


def load(libdir: Path) -> dict[str, LibraryEntry]:
    rows = [json.loads(l) for l in (libdir / "manifest.jsonl").read_text().splitlines() if l.strip()]
    return {r["rid"]: LibraryEntry(**r) for r in rows}


def summary(entries: list[LibraryEntry]) -> dict:
    return {"references": len(entries), "resolved": sum(e.resolved for e in entries),
            "retracted": [e.rid for e in entries if e.is_retracted],
            "fulltext": {s: sum(e.fulltext_source == s for e in entries) for s in ("arxiv", "oa_pdf", "elsevier_tdm")},
            "needs_human": [e.rid for e in entries if e.needs_human]}
