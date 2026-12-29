"""Stage 1 — search.

Three backends, chosen for what each is actually good at:

* **OpenAlex** — breadth, a DOI on essentially every record, and open-access
  PDF links. Abstract coverage is partial (60% of 25 sampled hits on a
  neuroscience query), so it cannot screen on its own.
* **PubMed** — full abstracts for biomedical work, with DOIs.

Missing OpenAlex abstracts are backfilled from PubMed by DOI, which is why
these are one module and not two. A record that still has no abstract after
that is kept and flagged: it cannot be screened on abstract, so it escalates
rather than silently vanishing.

* **Europe PMC** — one index over PubMed, PMC, preprint servers and
  patents, with Lucene-style boolean queries and abstracts on most records.
  `SRC:PPR` restricts it to preprints, which is how `biorxiv` is served:
  bioRxiv's own API lists by date and category and cannot take a keyword, so a
  direct "bioRxiv search" would be a lie.

Every backend reports how many records the database says it matched, not only
how many were downloaded. A systematic search that silently stops at its limit
is the failure this reporting exists to make visible.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import httpx

OPENALEX = "https://api.openalex.org/works"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
# Europe PMC answers a core-format query in ~35 s on a cold index; 30 s times out.
DEFAULT_TIMEOUT = 90.0
PUBMED_BATCH = 200


@dataclass
class SearchHit:
    source_db: str
    title: str
    abstract: str = ""
    doi: str | None = None
    pmid: str | None = None
    year: int | None = None
    venue: str | None = None
    pdf_url: str | None = None
    citations: int | None = None
    raw_id: str | None = None

    @property
    def id(self) -> str:
        """Stable identity, preferring the DOI."""
        return self.doi or (f"pmid:{self.pmid}" if self.pmid else f"{self.source_db}:{self.raw_id}")

    @property
    def screenable(self) -> bool:
        return bool(self.abstract.strip())

    def to_dict(self) -> dict:
        return {**asdict(self), "id": self.id}


# --------------------------------------------------------------------- DOI

def normalize_doi(value: str | None) -> str | None:
    """Strip every prefix form so the same paper from two databases dedupes.

    OpenAlex returns `https://doi.org/10.x/y`, PubMed returns `10.x/y`; a
    naive lowercase comparison treats those as different papers.
    """
    if not value:
        return None
    doi = value.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip("/ ") or None


def _invert_abstract(index: dict[str, list[int]] | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}."""
    if not index:
        return ""
    positions: list[tuple[int, str]] = [
        (pos, word) for word, spots in index.items() for pos in spots
    ]
    positions.sort()
    return " ".join(word for _, word in positions)


# ------------------------------------------------------------- what a search returns

@dataclass
class Retrieved:
    """One backend's answer: what came back, and what the database says exists.

    `total` is the count the API reports for the query. It is not decoration:
    when it exceeds what was downloaded, the search was capped, and a capped
    systematic search that does not say so is indistinguishable from a complete
    one afterwards.
    """

    database: str
    query: str
    hits: list["SearchHit"] = field(default_factory=list)
    total: int | None = None

    @property
    def capped(self) -> bool:
        return self.total is not None and len(self.hits) < self.total

    def __len__(self) -> int:
        return len(self.hits)

    def __iter__(self) -> Iterator["SearchHit"]:
        return iter(self.hits)


# ---------------------------------------------------------------- OpenAlex

def openalex_filter(query: str, *, year_from: int | None = None,
                    year_to: int | None = None, include_preprints: bool = True) -> str:
    """The `filter` value for one OpenAlex query.

    The query goes into `title_and_abstract.search`, a boolean field search, and
    NOT into the API's `search` parameter. `search` is a relevance ranking that
    ANDs every term it is given, so a long query returns nothing and a medium one
    returns a ranked slice — neither is a systematic search. `AND`, `OR` and
    quoted phrases work here; `*` wildcards and commas do not (see
    `protocol.validate`, which refuses them before a protocol can be frozen).
    """
    filters = [f"title_and_abstract.search:{query.strip()}"]
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    if not include_preprints:
        filters.append("type:article")
    return ",".join(filters)


def search_openalex(
    query: str,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 200,
    mailto: str | None = None,
    include_preprints: bool = True,
    client: httpx.Client | None = None,
) -> Retrieved:
    built = openalex_filter(query, year_from=year_from, year_to=year_to,
                            include_preprints=include_preprints)
    owned = client is None
    client = client or httpx.Client(timeout=DEFAULT_TIMEOUT)
    hits: list[SearchHit] = []
    total: int | None = None
    cursor = "*"
    try:
        while len(hits) < limit and cursor:
            params = {
                "filter": built,
                "per-page": str(min(200, limit - len(hits))),
                "cursor": cursor,
            }
            if mailto:
                params["mailto"] = mailto
            response = client.get(OPENALEX, params=params)
            response.raise_for_status()
            payload = response.json()
            for work in payload.get("results", []):
                best = work.get("best_oa_location") or {}
                venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
                hits.append(SearchHit(
                    source_db="openalex",
                    title=work.get("title") or "",
                    abstract=_invert_abstract(work.get("abstract_inverted_index")),
                    doi=normalize_doi(work.get("doi")),
                    year=work.get("publication_year"),
                    venue=venue,
                    pdf_url=best.get("pdf_url"),
                    citations=work.get("cited_by_count"),
                    raw_id=work.get("id"),
                ))
            meta = payload.get("meta") or {}
            if total is None:
                total = meta.get("count")
            if not payload.get("results"):
                break
            cursor = meta.get("next_cursor")
    finally:
        if owned:
            client.close()
    return Retrieved(database="openalex", query=query, hits=hits[:limit], total=total)


# ------------------------------------------------------------------ PubMed

def _pubmed_params(email: str | None, api_key: str | None) -> dict:
    params = {"tool": "jevrev"}
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key
    return params


def _parse_pubmed_article(article: ET.Element) -> SearchHit:
    sections = article.findall(".//Abstract/AbstractText")
    parts = []
    for element in sections:
        text = "".join(element.itertext()).strip()
        if not text:
            continue
        label = element.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    year = article.findtext(".//PubDate/Year") or article.findtext(".//PubDate/MedlineDate")
    if year:
        year = year[:4]
    return SearchHit(
        source_db="pubmed",
        title="".join(article.find(".//ArticleTitle").itertext()).strip()
              if article.find(".//ArticleTitle") is not None else "",
        abstract="\n\n".join(parts),
        doi=normalize_doi(article.findtext(".//ArticleId[@IdType='doi']")),
        pmid=article.findtext(".//PMID"),
        year=int(year) if year and year.isdigit() else None,
        venue=article.findtext(".//Journal/Title"),
    )


def _chunks(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def fetch_pubmed_records(
    pmids: Sequence[str],
    *,
    email: str | None = None,
    api_key: str | None = None,
    client: httpx.Client | None = None,
    pause: float = 0.34,
) -> list[SearchHit]:
    """efetch in batches. `pause` respects the 3 req/s unauthenticated limit."""
    if not pmids:
        return []
    owned = client is None
    client = client or httpx.Client(timeout=60.0)
    hits: list[SearchHit] = []
    try:
        for batch in _chunks(list(pmids), PUBMED_BATCH):
            response = client.get(f"{EUTILS}/efetch.fcgi", params={
                "db": "pubmed", "id": ",".join(batch), "retmode": "xml",
                **_pubmed_params(email, api_key),
            })
            response.raise_for_status()
            root = ET.fromstring(response.text)
            hits.extend(_parse_pubmed_article(a) for a in root.findall(".//PubmedArticle"))
            time.sleep(pause)
    finally:
        if owned:
            client.close()
    return hits


def search_pubmed(
    query: str,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 200,
    email: str | None = None,
    api_key: str | None = None,
    sort: str = "relevance",
    client: httpx.Client | None = None,
) -> Retrieved:
    term = query
    if year_from or year_to:
        term += f' AND ("{year_from or 1800}"[PDAT] : "{year_to or 3000}"[PDAT])'
    owned = client is None
    client = client or httpx.Client(timeout=60.0)
    try:
        # esearch defaults to sorting by date. Left alone, a capped search
        # silently returns the N *newest* papers rather than the N best
        # matching ones -- a recency bias invisible in the output.
        response = client.get(f"{EUTILS}/esearch.fcgi", params={
            "db": "pubmed", "term": term, "retmax": str(limit), "retmode": "json",
            "sort": sort, **_pubmed_params(email, api_key),
        })
        response.raise_for_status()
        result = response.json()["esearchresult"]
        pmids = result.get("idlist", [])
        total = int(result["count"]) if str(result.get("count", "")).isdigit() else None
        hits = fetch_pubmed_records(pmids, email=email, api_key=api_key, client=client)
        return Retrieved(database="pubmed", query=term, hits=hits, total=total)
    finally:
        if owned:
            client.close()


# -------------------------------------------------------------- Europe PMC

def _parse_europepmc(result: Mapping[str, Any]) -> SearchHit:
    pdf_url = None
    for link in ((result.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
        if link.get("documentStyle") == "pdf" and link.get("availability") in {"Open access", "Free"}:
            pdf_url = link.get("url")
            break
    return SearchHit(
        source_db="europepmc",
        title=result.get("title") or "",
        abstract=result.get("abstractText") or "",
        doi=normalize_doi(result.get("doi")),
        pmid=result.get("pmid"),
        year=int(result["pubYear"]) if str(result.get("pubYear", "")).isdigit() else None,
        venue=result.get("journalTitle") or result.get("bookOrReportDetails", {}).get("publisher"),
        pdf_url=pdf_url,
        citations=result.get("citedByCount"),
        raw_id=f"{result.get('source')}:{result.get('id')}",
    )


def search_europepmc(
    query: str,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: int = 200,
    preprints_only: bool = False,
    email: str | None = None,
    client: httpx.Client | None = None,
) -> Retrieved:
    """Lucene-style boolean search over Europe PMC.

    `preprints_only` appends `SRC:PPR`, which is how the `biorxiv` database name
    is served: bioRxiv's own API cannot take a keyword, and Europe PMC indexes
    bioRxiv and medRxiv along with everything else. The query recorded in the
    result is the one actually sent, so the protocol's record says what was
    searched rather than what was asked for.
    """
    term = query.strip()
    if year_from or year_to:
        term += f" AND (FIRST_PDATE:[{year_from or 1800}-01-01 TO {year_to or 3000}-12-31])"
    if preprints_only:
        term = f"({term}) AND SRC:PPR"

    owned = client is None
    client = client or httpx.Client(timeout=DEFAULT_TIMEOUT)
    hits: list[SearchHit] = []
    total: int | None = None
    cursor = "*"
    seen: set[str] = set()
    try:
        while len(hits) < limit and cursor:
            page_size = min(100, limit - len(hits))
            params = {
                "query": term, "format": "json", "resultType": "core",
                "pageSize": str(page_size), "cursorMark": cursor,
            }
            if email:
                params["email"] = email
            response = client.get(EUROPEPMC, params=params)
            response.raise_for_status()
            payload = response.json()
            if total is None:
                total = payload.get("hitCount")
            results = (payload.get("resultList") or {}).get("result") or []
            hits.extend(_parse_europepmc(r) for r in results)
            seen.add(cursor)
            nxt = payload.get("nextCursorMark")
            # Europe PMC keeps answering past the end: it echoes a cursorMark on
            # the last page and replays that page if you follow it, which appends
            # the same records twice. A short page IS the last page; the visited
            # set is the backstop for a server that pads one.
            cursor = nxt if (len(results) == page_size and nxt and nxt not in seen) else None
    finally:
        if owned:
            client.close()
    return Retrieved(database="europepmc", query=term, hits=hits[:limit], total=total)


# ---------------------------------------------------------------- backends

def _openalex_backend(query, **kw):
    return search_openalex(query, year_from=kw.get("year_from"), year_to=kw.get("year_to"),
                           limit=kw.get("limit", 200), mailto=kw.get("email"))


def _pubmed_backend(query, **kw):
    return search_pubmed(query, year_from=kw.get("year_from"), year_to=kw.get("year_to"),
                         limit=kw.get("limit", 200), email=kw.get("email"))


def _europepmc_backend(query, **kw):
    return search_europepmc(query, year_from=kw.get("year_from"), year_to=kw.get("year_to"),
                            limit=kw.get("limit", 200), email=kw.get("email"))


def _biorxiv_backend(query, **kw):
    return search_europepmc(query, year_from=kw.get("year_from"), year_to=kw.get("year_to"),
                            limit=kw.get("limit", 200), email=kw.get("email"),
                            preprints_only=True)


# The one place a database name becomes a runnable search. `protocol.py` reads
# its keys, so a protocol can never freeze naming a database that has no
# backend -- which is exactly what "biorxiv" did before Europe PMC was wired in.
BACKENDS = {
    "openalex": _openalex_backend,
    "pubmed": _pubmed_backend,
    "europepmc": _europepmc_backend,
    "biorxiv": _biorxiv_backend,
}


def run_search(database: str, query: str, **kwargs) -> Retrieved:
    try:
        backend = BACKENDS[database]
    except KeyError:
        raise ValueError(
            f"no backend for {database!r}; available: {', '.join(sorted(BACKENDS))}") from None
    return backend(query, **kwargs)


# ------------------------------------------------------- merge and dedupe

@dataclass
class SearchReport:
    """Per-source counts, which PRISMA requires reported before dedupe."""
    per_database: dict[str, int] = field(default_factory=dict)
    total_retrieved: int = 0
    after_dedupe: int = 0
    unscreenable: int = 0

    @property
    def duplicates_removed(self) -> int:
        return self.total_retrieved - self.after_dedupe


def deduplicate(hits: Iterable[SearchHit]) -> list[SearchHit]:
    """DOI first, normalized title second.

    On a collision the record with an abstract wins, then the one with a PDF
    link: the point of merging sources is to end up with the most screenable
    version of each paper, not the first one seen.
    """
    def better(new: SearchHit, old: SearchHit) -> bool:
        if new.screenable != old.screenable:
            return new.screenable
        if bool(new.pdf_url) != bool(old.pdf_url):
            return bool(new.pdf_url)
        return False

    by_key: dict[str, SearchHit] = {}
    order: list[str] = []
    for hit in hits:
        key = hit.doi or " ".join((hit.title or "").lower().split()) or hit.id
        if key in by_key:
            existing = by_key[key]
            merged = hit if better(hit, existing) else existing
            # keep whichever identifiers either copy had
            merged.doi = merged.doi or existing.doi or hit.doi
            merged.pmid = merged.pmid or existing.pmid or hit.pmid
            merged.pdf_url = merged.pdf_url or existing.pdf_url or hit.pdf_url
            if not merged.abstract:
                merged.abstract = existing.abstract or hit.abstract
            by_key[key] = merged
        else:
            by_key[key] = hit
            order.append(key)
    return [by_key[k] for k in order]


def backfill_abstracts(
    hits: Sequence[SearchHit],
    *,
    email: str | None = None,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> int:
    """Fill empty abstracts from PubMed by DOI. Returns how many were filled."""
    missing = [h for h in hits if not h.screenable and h.doi]
    if not missing:
        return 0
    owned = client is None
    client = client or httpx.Client(timeout=60.0)
    filled = 0
    try:
        for batch in _chunks([h.doi for h in missing], 50):
            term = " OR ".join(f'"{doi}"[AID]' for doi in batch)
            response = client.get(f"{EUTILS}/esearch.fcgi", params={
                "db": "pubmed", "term": term, "retmax": "200", "retmode": "json",
                **_pubmed_params(email, api_key),
            })
            response.raise_for_status()
            pmids = response.json()["esearchresult"].get("idlist", [])
            found = {r.doi: r for r in fetch_pubmed_records(
                pmids, email=email, api_key=api_key, client=client) if r.doi}
            for hit in missing:
                record = found.get(hit.doi)
                if record and record.abstract and not hit.abstract:
                    hit.abstract = record.abstract
                    hit.pmid = hit.pmid or record.pmid
                    filled += 1
            time.sleep(0.34)
    finally:
        if owned:
            client.close()
    return filled
