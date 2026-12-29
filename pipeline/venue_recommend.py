"""Venue recommendation from checkable evidence (EXPLORATORY, exp40).

Why the old writer never recommended anything: docs/VENUE_RECOMMENDATION.md section 1.

What this module does, in order, with no language model anywhere:
  1. read the BRIEF's target venue, if any (three accepted line forms);
  2. count, by code, the venue of every cited work (literature/library/manifest.jsonl) and, when the search lane ran, of the
     screened similar works (literature/screened.jsonl); preprint servers are not publication venues and are excluded;
  3. rank by count (ties: more cited works, then name), keep the top N (default 5) -- "cannot rank" when there is nothing to count;
  4. for each candidate FETCH, before saying anything about it, (a) its OpenAlex source record and (b) up to a few pages of the
     journal's own aims-and-scope / author-guidelines found by a web search on the venue NAME only (no manuscript text leaves the
     machine); every page is saved under sources/venues/<slug>/ and a row is appended to sources/MANIFEST.md;
  5. extract page limit, article types, template, open access / fees and review time by sentence patterns; a claim is printed only
     with the sentence that states it, and that sentence is re-checked as a substring of the saved page text (K-13). Anything else is
     "[UNVERIFIED: ...]". No venue is named, and no deadline or call for papers is stated, from memory.

The network is reached only through a Fetcher object, so tests use a fake one.
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

CHECK_SENTENCE = ("Check the current call for papers on the venue's own website before submitting: limits, templates and deadlines "
                  "change between years, and similarly named conferences exist.")
UNVERIFIED_NOT_FETCHED = "[UNVERIFIED: no page of the journal could be fetched and read]"
UA = "Mozilla/5.0 MK_paper_review-research"                      # a plain agent string; throttled less often than longer ones
SEARCH_TRIES, SEARCH_PAUSE_S, SEARCH_BACKOFF_S = 5, 3.0, 12.0
TOPICS = ("scope", "page_limit", "article_types", "template", "fees_open_access", "review_time")
TOPIC_LABEL = {"scope": "Aims and scope", "page_limit": "Page limit", "article_types": "Article types", "template": "Template",
               "fees_open_access": "Fees / open access", "review_time": "Review time",
               "openalex_homepage": "Homepage (OpenAlex)", "openalex_apc": "Article processing charge (OpenAlex)",
               "openalex_oa": "Open access status (OpenAlex)", "openalex_host": "Publisher / society (OpenAlex)"}

# venues that are not publication venues: preprint servers and repositories (generic patterns, not a venue table)
PREPRINT_RE = re.compile(r"\b(arxiv|preprint|ssrn|research\s*square|techrxiv|biorxiv|medrxiv|zenodo|figshare|osf)\b", re.I)
# hosts that are never the journal's own pages
BLOCKED_HOSTS = ("researchgate.net", "reddit.com", "quora.com", "wikipedia.org", "scholar.google", "semanticscholar.org",
                 "academia.edu", "youtube.com", "facebook.com", "linkedin.com", "x.com", "twitter.com", "stackexchange.com",
                 "stackoverflow.com", "medium.com", "scribd.com", "pinterest.")
GENERIC_ORG_TOKENS = {"society", "association", "institute", "journal", "press", "publishing", "publishers", "university",
                      "international", "limited", "group", "department", "science", "sciences", "engineering", "research",
                      "technology", "electrical", "electronics", "engineers", "american", "national", "royal"}
MAX_PAGES_PER_VENUE = 5
MAX_PAGE_BYTES = 6_000_000


# ------------------------------------------------------------------ small helpers
def normalise(venue: str) -> str:
    """Case, punctuation and spacing only. No abbreviation table: 'IEEE Trans. X' and 'IEEE Transactions on X' stay different."""
    v = htmllib.unescape(venue or "").lower().replace("&", " and ")
    return " ".join(re.sub(r"[^\w\s]", " ", v).split())


def slug(venue: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalise(venue)).strip("-")[:60] or "venue"


from pipeline.urlsafe import clean_url  # noqa: E402  (A1: one shared definition, credentials never stored or printed)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_html(raw: str) -> str:
    t = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", raw)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6]|section|article|ul|ol|table)>", "\n", t)
    t = htmllib.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t\r\f\v ]+", " ", t)
    return "\n".join(l.strip() for l in t.splitlines() if l.strip())


def ws(s: str) -> str:
    return " ".join((s or "").split())


def sentences(text: str) -> list[str]:
    """Sentences of 25-420 characters; a menu item or heading has no sentence ending, a statement does (checked per topic below)."""
    out = []
    for line in text.splitlines():
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line):
            s = ws(s)
            if 25 <= len(s) <= 420:
                out.append(s)
    return out


# ------------------------------------------------------------------ BRIEF
BRIEF_TARGET = [r"\*\*Format/target:\*\*\s*(.+)", r"(?im)^\s*target\s+venue\s*:\s*(.+)", r"(?im)^\s*target\s*:\s*(.+)"]


def brief_target(text: str) -> str | None:
    """The target venue the BRIEF states, in any of the three line forms people write. The first form is the only one the
    old package.brief_fields() reads (docs/VENUE_RECOMMENDATION.md 1b)."""
    for k, pat in enumerate(BRIEF_TARGET):
        m = re.search(pat, text or "")
        if m:
            t = m.group(1).strip()
            if k == 0:
                return t or None                       # the original form: the whole line, exactly as package.brief_fields always read it
            t = re.split(r"\s+Page limit\s*:", t, maxsplit=1, flags=re.I)[0]     # "Target venue: X. Page limit: ..." on one line
            t = re.sub(r"\s*\(as printed on the manuscript\)\.?", "", t).strip().rstrip(".")
            return t or None
    return None


# ------------------------------------------------------------------ evidence 1: counting
@dataclass
class Candidate:
    venue: str
    key: str
    cited: int
    similar: int
    examples: list

    @property
    def score(self) -> int:
        return self.cited + self.similar

    def to_dict(self) -> dict:
        return {"venue": self.venue, "key": self.key, "cited": self.cited, "similar": self.similar, "examples": list(self.examples)}

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(d["venue"], d["key"], d["cited"], d["similar"], list(d.get("examples", [])))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def collect_counts(job: Path) -> dict:
    cited = read_jsonl(job / "literature" / "library" / "manifest.jsonl")
    similar = read_jsonl(job / "literature" / "screened.jsonl")
    similar = [r for r in similar if r.get("p_include") is not None and not r.get("already_cited")]
    return {"cited": cited, "similar": similar}


def rank(cited: list[dict], similar: list[dict], n: int = 5) -> tuple[list[Candidate], dict]:
    names: dict[str, Counter] = {}
    cnt_c, cnt_s, ex = Counter(), Counter(), {}
    excluded = Counter()
    for rows, cnt in ((cited, cnt_c), (similar, cnt_s)):
        for r in rows:
            v = (r.get("venue") or "").strip()
            if not v:
                continue
            if PREPRINT_RE.search(v):
                excluded[v] += 1
                continue
            k = normalise(v)
            names.setdefault(k, Counter())[v] += 1
            cnt[k] += 1
            if cnt is cnt_c and len(ex.setdefault(k, [])) < 2 and r.get("title"):
                ex[k].append((r.get("title") or "")[:90])
    cands = [Candidate(names[k].most_common(1)[0][0], k, cnt_c[k], cnt_s[k], ex.get(k, [])) for k in names]
    cands.sort(key=lambda c: (-c.score, -c.cited, c.key))
    info = {"n_cited": len(cited), "n_cited_with_venue": sum(bool((r.get("venue") or "").strip()) for r in cited),
            "n_similar": len(similar), "excluded_preprint": dict(excluded), "n_distinct": len(cands)}
    return cands[:n], info


# ------------------------------------------------------------------ evidence 2: fetching
@dataclass
class Resp:
    status: int
    content: bytes
    url: str
    ctype: str = ""


class HttpFetcher:
    """The only network code. Polite: one request at a time, a short pause, a timeout, a size cap."""

    def __init__(self, delay: float = 1.0):
        import httpx
        self.c = httpx.Client(headers={"User-Agent": UA}, follow_redirects=True, timeout=40)
        self.delay = delay
        self.openalex_key = _env_key("OPENALEX_API_KEY") or _env_key("OPENALEX_KEY")

    def get(self, url: str, params: dict | None = None) -> Resp:
        p = dict(params or {})
        if self.openalex_key and "api.openalex.org" in url:
            p["api_key"] = self.openalex_key
        search = "duckduckgo" in url
        for attempt in range(1, SEARCH_TRIES + 1 if search else 2):
            time.sleep(SEARCH_PAUSE_S if search else self.delay)
            try:
                r = self.c.get(url, params=p)
            except Exception as e:                                       # noqa: BLE001 - recorded as status 0, never swallowed silently
                return Resp(0, f"{type(e).__name__}: {e}".encode(), url)
            if search and r.status_code in (202, 429) and attempt < SEARCH_TRIES:
                time.sleep(SEARCH_BACKOFF_S * attempt)                   # the search page throttles intermittently (HTTP 202)
                continue
            return Resp(r.status_code, r.content[:MAX_PAGE_BYTES], clean_url(str(r.url)), r.headers.get("content-type", ""))
        return Resp(0, b"unreachable", url)


def _env_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            v = re.split(r"(?:^|\s)#", v, maxsplit=1)[0].strip().strip("'\"")
            if k.strip() == name and v:
                return v
    return None


def registrable(host: str) -> str:
    parts = (host or "").lower().split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host.lower()


def host_ok(url: str, homepage: str | None, org: str | None, venue: str) -> bool:
    """A search result may be used only if its host is plausibly the journal's own: the same registrable domain as the OpenAlex
    homepage, or a domain containing a distinctive word of the host organisation's name. Never a Q&A / social / aggregator host."""
    host = urllib.parse.urlparse(url).netloc.lower()
    if not host or any(b in host for b in BLOCKED_HOSTS):
        return False
    if homepage and registrable(urllib.parse.urlparse(homepage).netloc) == registrable(host):
        return True
    dom = re.sub(r"[^a-z0-9]", "", registrable(host).split(".")[0])
    toks = [t for t in re.findall(r"[a-z0-9]+", (org or "").lower()) if len(t) >= 4 and t not in GENERIC_ORG_TOKENS]
    return any(t in dom for t in toks)


def parse_search_results(raw: str) -> list[str]:
    out = []
    for u in re.findall(r'class="result__a"[^>]*href="([^"]+)"', raw):
        u = htmllib.unescape(u)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query).get("uddg")
        out.append(q[0] if q else u)
    return [u for u in out if u.startswith("http")]


def page_text(resp: Resp) -> str:
    if "pdf" in resp.ctype.lower() or resp.content[:5] == b"%PDF-":
        if not shutil.which("pdftotext"):
            return ""
        r = subprocess.run(["pdftotext", "-layout", "-", "-"], input=resp.content, capture_output=True, timeout=120)
        return "\n".join(l.strip() for l in r.stdout.decode("utf-8", "replace").splitlines() if l.strip())
    return strip_html(resp.content.decode("utf-8", "replace"))


SMALL_WORDS = {"on", "and", "of", "the", "for", "in", "&"}


def acronym(venue: str) -> str | None:
    """First word plus the initials of the other significant words ("IEEE Transactions on Antennas and Propagation" -> "IEEE TAP").
    A rule, not a table; used only to recognise the venue on its own pages, which often abbreviate it."""
    w = [x for x in re.findall(r"[A-Za-z0-9]+", venue) if x.lower() not in SMALL_WORDS]
    return f"{w[0]} {''.join(x[0].upper() for x in w[1:])}" if len(w) >= 3 and w[0].isupper() else None


def names_venue(text: str, venue: str, issn: str | None) -> bool:
    t, v = normalise(text), normalise(venue)
    named = bool(v) and re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", t) is not None      # whole words: "journal a" is not in "journal and"
    ac = acronym(venue)
    return named or bool(issn and issn.lower() in text.lower()) or bool(ac and re.search(r"(?<!\w)" + re.escape(ac) + r"(?!\w)", text))


# claim patterns: (topic, sentence regex, optional second regex that must also match)
PATTERNS = {
    "page_limit": (r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
                   r"eighteen|twenty)[\s-]+(double-column |single-column |published |printed )?pages?\b",
                   r"(?i)\b(limit|maximum|exceed|length|overlength|up to|no more than|not more than|at most|mandatory)\b"),
    "article_types": (r"(?i)\b(regular papers?|letters?|communications?|short papers?|review (papers?|articles?)|"
                      r"article types?|types? of (papers|articles|manuscripts))\b", r"(?i)\b(paper|article|manuscript|submission|publish|type)"),
    "template": (r"(?i)\btemplates?\b", r"(?i)\b(latex|word|ieee|elsevier|springer|format|style|use|download)"),
    "fees_open_access": (r"(?i)\b(article processing charges?|APCs?|open[- ]access|page charges?|publication fees?|"
                         r"overlength page charges?)\b", r"(?i)(\$|usd|eur|€|£|fee|charge|free|hybrid|gold|mandatory|voluntary|optional)"),
    "review_time": (r"(?i)\b(\d+|one|two|three|four|five|six|eight|ten|twelve)([\s-]+to[\s-]+(\d+|one|two|three|four|five|six|eight|ten|twelve))?[\s-]+(days?|weeks?|months?)\b",
                    r"(?i)\b(review|decision|reviewers?|turnaround|time to|publication|accepted)\b"),
    "scope": (r"(?i)\b(aims? (and|&) scope|scope of|within the scope|devoted to|publishes|is dedicated to|covers|focuses on|aims to)\b", r"(?i)\b(journal|transactions|publish|papers?|articles?|research|engineering)\b"),
}


NAME_RE = re.compile(r"\b(?:[A-Z][\w&-]*\s+){0,5}(?:Transactions|Letters|Journal|Magazine)\b(?:\s+on(?:\s+(?:[A-Z][\w&-]*|and|of|the|for)){1,6})?")
LISTING_MIN_OTHER = 4        # measured on the saved TAP pages: dedicated pages name <= 2 other journals, a portal page listing sister journals 12


def other_venue_names(text: str, key: str) -> set[str]:
    """Distinct journal-like names in the text that are not the candidate (key = normalised candidate name)."""
    out = set()
    for m in NAME_RE.finditer(text or ""):
        n = re.sub(r"^the ", "", normalise(m.group(0)))
        if n and n not in key and key not in n:
            out.add(n)
    return out


def is_listing_page(text: str, key: str) -> bool:
    """A page that lists many journals (a society portal) says nothing specific about any one of them: a 'page limit' or 'article types'
    sentence there may belong to a sister journal (seen on the IoT Journal page of the first TAP run)."""
    return len(other_venue_names(text, key)) >= LISTING_MIN_OTHER


def statement_ok(topic: str, s: str, venue: str | None = None) -> bool:
    """Descriptive topics need a real statement: at least 8 words and a closing full stop; article types also reject headings of
    special issues and calls. Numeric topics and the template line may be short."""
    if topic == "fees_open_access" and len(s.split()) < 6 and not re.search(r"[$€£]|\d", s):
        return False                                                     # a heading such as "Article Processing Charges (APC)"
    if topic in ("scope", "article_types"):
        if len(s.split()) < 8 or not re.search(r"[.!?]$", s):
            return False
        if topic == "article_types" and re.search(r"(?i)\b(special|collection|call for|calls for|issue on|focus on)\b", s):
            return False
    if venue is not None:
        if other_venue_names(s, normalise(venue)):                       # the sentence itself is about another journal
            return False
        if topic == "scope" and not names_venue(s, venue, None) and not re.search(r"(?i)\b(this|the) (journal|transactions|letters)\b", s):
            return False                                                 # a scope statement must say whose scope it is
    return True


def extract_claims(pages: list[dict], venue: str | None = None) -> tuple[list[dict], list[str]]:
    """pages: [{file, url, text}] already saved. One claim per topic: the first sentence (in page order) that matches both patterns
    and sits in a page that names the venue. The quote is verified as a substring of the saved text before it is returned."""
    claims, found = [], set()
    for topic in TOPICS:
        a, b = PATTERNS[topic]
        for pg in pages:
            if pg.get("listing") and topic != "scope":
                continue                                                 # page-specific facts are never taken from a listing page
            # on a listing page "this journal" is ambiguous (the sister journals each say it): the sentence must name the venue itself
            hit = next((s for s in sentences(pg["text"]) if re.search(a, s) and re.search(b, s) and statement_ok(topic, s, venue)
                        and (not pg.get("listing") or venue is None or names_venue(s, venue, None))), None)
            if hit and ws(hit) in ws(pg["text"]):                        # K-13: the quote must occur in the saved page
                claims.append({"topic": topic, "quote": hit, "file": pg["file"], "url": pg["url"], "sha256": pg["sha256"]})
                found.add(topic)
                break
    return claims, [t for t in TOPICS if t not in found]


def openalex_claims(rec: dict, raw_file: str, raw_text: str, url: str, digest: str) -> list[dict]:
    out = []
    for topic, key in (("openalex_homepage", "homepage_url"), ("openalex_apc", "apc_usd"), ("openalex_oa", "is_oa"),
                       ("openalex_host", "host_organization_name")):
        if key in rec and rec[key] is not None:
            q = f'"{key}": {json.dumps(rec[key], ensure_ascii=False)}'
            if q in raw_text:                                            # exact field text of the saved JSON
                out.append({"topic": topic, "quote": q, "file": raw_file, "url": url, "sha256": digest})
    return out


def verify_candidate(cand: Candidate, fetcher, sources: Path, today: str, manifest_rows: list) -> dict:
    """Fetch, save, then characterise. Returns {venue, openalex, pages, claims, unverified, notes}."""
    d = sources / "venues" / slug(cand.venue)
    d.mkdir(parents=True, exist_ok=True)
    res = {"venue": cand.venue, "dir": str(d), "openalex": None, "pages": [], "claims": [], "unverified": [], "notes": []}

    def save(name: str, content: bytes, url: str, note: str) -> str:
        p = d / name
        p.write_bytes(content)
        manifest_rows.append((str(p), clean_url(url), today, sha256(content), "publisher page, saved for citation checking only", note))
        return str(p)

    # (a) OpenAlex source record: exact (normalised) name match only, never "the first hit"
    oa_url = "https://api.openalex.org/sources"
    r = fetcher.get(oa_url, {"search": cand.venue, "per-page": 5,
                             "select": "id,display_name,homepage_url,issn_l,is_oa,apc_usd,host_organization_name,type,works_count"})
    rec = None
    if r.status == 200:
        try:
            results = json.loads(r.content).get("results", [])
        except ValueError:
            results = []
        match = [x for x in results if normalise(x.get("display_name")) == cand.key]
        if match:
            rec = match[0]
            raw = json.dumps(rec, indent=1, ensure_ascii=False)
            f = save("openalex_source.json", raw.encode(), r.url, "OpenAlex source record (exact name match)")
            res["openalex"] = {"record": rec, "file": f}
            res["claims"] += openalex_claims(rec, f, raw, r.url, sha256(raw.encode()))
        else:
            res["notes"].append(f"OpenAlex returned {len(results)} sources but none with exactly this name: no record used.")
    else:
        res["notes"].append(f"OpenAlex source lookup failed (HTTP {r.status}).")
    homepage, org, issn = (rec or {}).get("homepage_url"), (rec or {}).get("host_organization_name"), (rec or {}).get("issn_l")

    # (b) the journal's own pages: homepage, then a web search on the venue NAME only
    urls = [homepage] if homepage else []
    for q in (f"{cand.venue} information for authors page limit", f"{cand.venue} aims and scope"):
        s = fetcher.get("https://html.duckduckgo.com/html/", {"q": q})
        if s.status == 200:
            urls += [u for u in parse_search_results(s.content.decode("utf-8", "replace")) if host_ok(u, homepage, org, cand.venue)]
        else:
            res["notes"].append(f"web search failed (HTTP {s.status}).")
    seen, pages = set(), []
    for u in urls:
        if u in seen or len(pages) >= MAX_PAGES_PER_VENUE:
            continue
        seen.add(u)
        pr = fetcher.get(u)
        if pr.status != 200:
            res["notes"].append(f"{u}: HTTP {pr.status}, not used.")
            continue
        text = page_text(pr)
        if len(text) < 400 or not names_venue(text, cand.venue, issn):
            res["notes"].append(f"{u}: fetched but unreadable or does not name the venue (script-rendered page?), not used.")
            continue
        n = len(pages) + 1
        ext = "pdf" if pr.content[:5] == b"%PDF-" else "html"
        save(f"page_{n}.{ext}", pr.content, pr.url, "journal page")
        tfile = save(f"page_{n}.txt", text.encode(), pr.url, "text extracted by code from the page above")
        listing = is_listing_page(text, cand.key)
        if listing:
            res["notes"].append(f"{pr.url}: lists many journals; used only for sentences that name {cand.venue}, never for limits, types, templates, fees or review time.")
        pages.append({"file": tfile, "url": pr.url, "text": text, "sha256": sha256(text.encode()), "listing": listing})
    res["pages"] = [{"file": p["file"], "url": p["url"]} for p in pages]
    claims, missing = extract_claims(pages, cand.venue)
    res["claims"] += claims
    res["unverified"] = missing
    return res


# ------------------------------------------------------------------ output
def src_host(url: str) -> str:
    return urllib.parse.urlparse(url).netloc or url


def md_cell(s: str) -> str:
    return clean_url(ws(s)).replace("|", "/")


def render(job_title: str, target: str | None, cands: list[Candidate], info: dict, results: list[dict], today: str,
           target_result: dict | None = None, level: int = 2, title: bool = True) -> str:
    """level=2: sections are '## n.'; level=3 puts them one level lower (a block inside another document, no title and no section 1)."""
    h2, h3 = "#" * level, "#" * (level + 1)
    num = (lambda x: f"{x} ") if title else (lambda x: "")          # embedded blocks carry no section numbers of their own
    L = []
    if title:
        L += [f"# Venue recommendation (evidence-based version) — {job_title}", "",
              "*Generated locally by MK_paper_review (pipeline/venue_recommend.py, exploratory). No language model is used in this step: the "
              "ranking is a count by code, and every statement about a venue is a sentence quoted from a page that was fetched and saved "
              f"on {today}. EXPLORATORY: not protocol-backed. Verify every item on the venue's own website before submitting.*", "",
              f"{h2} 1. Target venue (from the BRIEF)", "", target or "No target venue given.", ""]
    if target and target_result is not None:
        L += ["The stated target is characterised below on the same footing as the candidates.", ""]
    if title:
        L += [CHECK_SENTENCE, ""]
    L += [f"{h2} {num('2.')}How the candidates were chosen", ""]
    if not cands:
        why = ("The manuscript's reference list has no resolved venue names" if info["n_cited_with_venue"] == 0 else
               "Every venue found is a preprint server")
        L += [f"**Cannot rank.** {why} ({info['n_cited']} cited works read, {info['n_cited_with_venue']} with a venue, "
              f"{info['n_similar']} similar works). A venue is never proposed without evidence; choose from the author guidelines of "
              "the venues you know publish this topic.", ""]
        return "\n".join(L) + "\n"
    L += [f"Counted by code from {info['n_cited_with_venue']} cited works that have a venue (of {info['n_cited']}) and "
          f"{info['n_similar']} screened similar works. Score = cited works + similar works in that venue; ties are broken by cited "
          "works, then by name. Venue names are compared after lower-casing and removing punctuation only (no abbreviation table), so "
          "a venue written two ways may be counted twice. This is evidence that the community around these references publishes "
          "there, not a judgement of fit.", ""]
    if info["excluded_preprint"]:
        L += ["Excluded as not publication venues: " + ", ".join(f"{v} ({n})" for v, n in sorted(info["excluded_preprint"].items())) + ".", ""]
    L += ["| Rank | Venue | Cited works | Similar works | Score |", "|---|---|---|---|---|"]
    for i, c in enumerate(cands, 1):
        L.append(f"| {i} | {md_cell(c.venue)} | {c.cited} | {c.similar} | {c.score} |")
    L += ["", "Examples among the cited works (first two found per venue):", ""]
    L += [f"- {i}. {md_cell(c.venue)}: " + md_cell("; ".join(f"“{t}”" for t in c.examples)) for i, c in enumerate(cands, 1) if c.examples]
    L += ["", f"{h2} {num('3.')}Evidence per candidate (fetched before characterised)", ""]
    allres = list(results) + ([target_result] if target_result else [])
    for i, r in enumerate(allres, 1):
        tag = "stated target" if (target_result and r is target_result) else f"candidate {i}"
        L += [f"{h3} {num(f'3.{i}')}{md_cell(r['venue'])} ({tag})", ""]
        if not r["claims"]:
            L += [UNVERIFIED_NOT_FETCHED, ""]
        else:
            L += ["| Claim | Quoted evidence | Saved source |", "|---|---|---|"]
            for c in r["claims"]:
                L.append(f"| {TOPIC_LABEL.get(c['topic'], c['topic'])} | “{md_cell(c['quote'])}” | {Path(c['file']).name}, {src_host(c['url'])} |")
            L.append("")
        miss = [TOPIC_LABEL[t] for t in r["unverified"]]
        if miss:
            L += ["[UNVERIFIED: not found in the fetched pages: " + "; ".join(miss) + "]", ""]
        L += ["Deadlines and calls for papers: [UNVERIFIED: not stated; this step never states one unless quoted from the venue's page].", ""]
        for n in r["notes"]:
            L.append(f"- Note: {md_cell(n)}")
        L.append("")
    L += [f"{h2} {num('4.')}Where the evidence is saved", "",
          "Every page and record named above is saved under `sources/venues/<venue>/` with its full address, date and sha256 in `sources/MANIFEST.md`; "
          "each quoted sentence was re-checked as a substring of the saved text file by code.", "",
          f"{h2} {num('5.')}Limits of this recommendation", "",
          "- The ranking reflects where the cited work was published, not scope fit, impact, or acceptance chances.",
          "- Pages that could not be fetched, or that are rendered by scripts, give no claims; the matching rows say [UNVERIFIED].",
          "- Nothing here was taken from memory or from a model: if a sentence is not in a saved page it is not in this document.", ""]
    return "\n".join(L) + "\n"


def append_manifest(sources: Path, rows: list) -> None:
    m = sources / "MANIFEST.md"
    have = m.read_text() if m.is_file() else ""
    new = ["| " + " | ".join(clean_url(str(x)).replace("|", "/") for x in r) + " |" for r in rows]
    new = [n for n in dict.fromkeys(new) if not any(f"| {r[0]} |" in have and r[3] in have for r in rows if n.startswith(f"| {r[0]} |"))]
    if new:
        with m.open("a") as f:
            f.write("\n".join(new) + "\n")


def title_of(job: Path) -> str:
    b = job / "BRIEF.md"
    if b.is_file():
        m = re.search(r"Manuscript:\s*'([^']+)'", b.read_text())
        if m:
            return m.group(1)
    return job.name


def recommend(job: Path, sources: Path, fetcher, today: str | None = None, n: int = 5) -> tuple[str, dict]:
    today = today or date.today().isoformat()
    brief = (job / "BRIEF.md").read_text() if (job / "BRIEF.md").is_file() else ""
    target = brief_target(brief)
    data = collect_counts(job)
    cands, info = rank(data["cited"], data["similar"], n)
    rows: list = []
    results = [verify_candidate(c, fetcher, sources, today, rows) for c in cands]
    target_result = None
    if target and cands and normalise(target) not in {c.key for c in cands}:
        tc = Candidate(target, normalise(target), 0, 0, [])
        target_result = verify_candidate(tc, fetcher, sources, today, rows)
    append_manifest(sources, rows)
    md = render(title_of(job), target, cands, info, results, today, target_result)
    return md, {"candidates": [c.venue for c in cands], "info": info, "results": results,
                "cands": cands, "target": target, "target_result": target_result, "today": today}


# ------------------------------------------------------------------ cache (CPU step) and the block used by the package (A3)
CACHE = Path("venue") / "recommendation.json"


def manifest_sha(job: Path) -> str:
    p = job / "literature" / "library" / "manifest.jsonl"
    return sha256(p.read_bytes()) if p.is_file() else ""


def write_cache(job: Path, meta: dict) -> Path:
    """The result of the network step, stored with the hash of the reference list it was computed from."""
    out = job / CACHE
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"manifest_sha256": manifest_sha(job), "today": meta["today"], "target": meta["target"], "info": meta["info"],
            "cands": [c.to_dict() for c in meta["cands"]], "results": meta["results"], "target_result": meta["target_result"]}
    out.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True))
    return out


def package_block(job: Path) -> list[str]:
    """Markdown lines for the venue document of the package (level-3 headings, no title). Uses the cache when it was computed from the
    current reference list; otherwise ranks by code with no network and says that the evidence was not fetched (never a stale or invented
    claim). Never touches the network: package.build runs inside a GPU reservation."""
    brief = (job / "BRIEF.md").read_text() if (job / "BRIEF.md").is_file() else ""
    target = brief_target(brief)
    c = job / CACHE
    cache = json.loads(c.read_text()) if c.is_file() else None
    if cache and cache.get("manifest_sha256") == manifest_sha(job):
        cands = [Candidate.from_dict(x) for x in cache["cands"]]
        md = render(title_of(job), target, cands, cache["info"], cache["results"], cache["today"], cache.get("target_result"), level=3, title=False)
        return md.rstrip("\n").splitlines() + [""]
    data = collect_counts(job)
    cands, info = rank(data["cited"], data["similar"])
    note = ("evidence not fetched in this run" if not cache else "the saved evidence was computed from a different reference list")
    results = [{"venue": x.venue, "claims": [], "unverified": list(TOPICS), "pages": [], "openalex": None,
                "notes": [f"{note}: run `python3 -m pipeline.venue_recommend <job> --cache --sources sources` (needs network)."]} for x in cands]
    md = render(title_of(job), target, cands, info, results, date.today().isoformat(), None, level=3, title=False)
    return md.rstrip("\n").splitlines() + [""]


COLS = {3: (0.17, 0.55, 0.20), 5: (0.08, 0.50, 0.12, 0.12, 0.08)}


def fit_columns(tex: str) -> str:
    """md_to_tex gives every column the same width, which overflows the margin for the ranking table and squeezes the quotes."""
    def fix(m):
        n = m.group(1).count("p{")
        w = COLS.get(n)
        return "\\begin{longtable}{" + "".join("p{%.2f\\linewidth}" % x for x in w) + "}" if w else m.group(0)
    return re.sub(r"\\begin\{longtable\}\{((?:p\{[0-9.]+\\linewidth\})+)\}", fix, tex)


def to_pdf(md_path: Path) -> bool:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline import deliverables as D
    tex = md_path.with_suffix(".tex")
    tex.write_text(fit_columns(D.md_to_tex(md_path.read_text())))
    exe = shutil.which("xelatex") or str(Path.home() / ".local/bin/xelatex")
    r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent, capture_output=True, text=True, timeout=600)
    return r.returncode == 0 and md_path.with_suffix(".pdf").exists()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", help="job directory (BRIEF.md, literature/library/manifest.jsonl[, literature/screened.jsonl])")
    ap.add_argument("--out", help="new markdown file; refuses to overwrite")
    ap.add_argument("--cache", action="store_true", help="store the result in <job>/venue/recommendation.json (the package reads it)")
    ap.add_argument("--sources", required=True, help="the sources/ directory (venue pages are saved under sources/venues/)")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--force", action="store_true", help="with --cache: recompute even when the cache matches the current reference list")
    a = ap.parse_args(argv)
    if not a.out and not a.cache:
        ap.error("give --out and/or --cache")
    out = Path(a.out) if a.out else None
    c = Path(a.job) / CACHE
    if a.cache and not out and not a.force and c.is_file() and json.loads(c.read_text()).get("manifest_sha256") == manifest_sha(Path(a.job)):
        print(json.dumps({"cache": "fresh, not recomputed (--force to redo)"}))
        return 0
    if out and out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    md, meta = recommend(Path(a.job), Path(a.sources), HttpFetcher(), n=a.n)
    if a.cache:
        write_cache(Path(a.job), meta)
    if out:
        out.write_text(md)
    print(json.dumps({"out": str(out) if out else None, "cache": a.cache, "candidates": meta["candidates"], "info": meta["info"]}))
    if a.pdf and out:
        print("pdf:", to_pdf(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
