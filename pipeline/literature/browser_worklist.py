"""Browser worklist (EXPLORATORY, exp41): which cited papers still have no full text after every legal open-access route failed.

Writes <job>/literature/NEEDS_BROWSER.tsv, grouped by publisher (one publisher's papers together, so the operator's signed-in
session is used for one site at a time), columns:
    ref_id  target_file  doi_link  title  publisher  why_open_access_failed  lookup_link
Groups are the DOI prefix (all papers of one prefix are browsed on one site); references without a DOI come last. The label of a
group is the most frequent publisher among its papers according to the OpenAlex record the library already cached (top of the
host-organisation lineage; OpenAlex labels single papers oddly now and then), else "(DOI prefix 10.xxxx)". No publisher table from
memory. The reason is built from the library notes and fields.
Reads files only; no network. Header-only file when nothing is missing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import urllib.parse
from collections import Counter
from pathlib import Path

from pipeline.literature import library as L
from tools.resolve_refs import title_of

FIELDS = ["ref_id", "target_file", "doi_link", "title", "publisher", "why_open_access_failed", "lookup_link"]


QUOTED = re.compile(r"[\u201c\u201d\"]([^\u201c\u201d\"]{15,300}?),?\s*[\u201c\u201d\"]")


def display_title(e: L.LibraryEntry) -> str:
    """The resolved title; else the title quoted in the reference string (either quote style); else the whole reference."""
    if e.title:
        return " ".join(e.title.split())
    m = QUOTED.search(e.reference)
    if m:
        return " ".join(m.group(1).split())
    return " ".join((title_of(e.reference) or e.reference).split())


def prefix_of(e: L.LibraryEntry) -> str:
    m = re.match(r"(10\.\d{4,9})/", e.doi or "")
    return m.group(1) if m else ""


def publisher_of(libdir: Path, e: L.LibraryEntry) -> str:
    """The publisher OpenAlex records for this one paper, or ''."""
    cache = libdir / "openalex" / f"{hashlib.sha256(e.reference.encode()).hexdigest()[:16]}.json"
    if cache.is_file():
        try:
            src = ((json.loads(cache.read_text()).get("primary_location") or {}).get("source")) or {}
        except ValueError:
            src = {}
        lineage = src.get("host_organization_lineage_names") or []
        name = (lineage[-1] if lineage else None) or src.get("host_organization_name")
        if name:
            return name
    return ""


def why_failed(e: L.LibraryEntry) -> str:
    """Reasons, from the library's own notes and fields. Never a guess about the publisher's policy."""
    r: list[str] = []
    if not e.resolved:
        r.append("reference not resolved to a record (no OpenAlex/Crossref title match), so no DOI to try")
    elif not e.doi:
        r.append("resolved record has no DOI")
    for n in e.notes:
        if n.startswith(("oa_pdf:", "ieee_xplore:", "elsevier_tdm:", "arxiv", "etsi")) or "no usable text layer" in n:
            r.append(n)
    tried_oa = any(n.startswith("oa_pdf:") for n in e.notes)
    if e.resolved and e.doi and not tried_oa:
        r.append("no open-access PDF location in the OpenAlex record")
    return "; ".join(dict.fromkeys(r))[:500] or "no open-access full text found"


def pending(lib: dict[str, L.LibraryEntry]) -> list[L.LibraryEntry]:
    return [e for e in lib.values() if not e.text]


def rows(libdir: Path, lib: dict[str, L.LibraryEntry]) -> list[dict]:
    todo = pending(lib)
    labels: dict[str, Counter] = {}
    for e in todo:
        if prefix_of(e) and publisher_of(libdir, e):
            labels.setdefault(prefix_of(e), Counter())[publisher_of(libdir, e)] += 1
    group_label = {pre: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for pre, c in labels.items()}
    out = []
    for e in todo:
        pre = prefix_of(e)
        title = display_title(e)
        out.append({"ref_id": e.rid, "target_file": f"ref{e.rid}.pdf",
                    "doi_link": f"https://doi.org/{e.doi}" if e.doi else "",
                    "title": title,
                    "publisher": group_label.get(pre) or (f"(DOI prefix {pre})" if pre else "(no DOI)"),
                    "why_open_access_failed": why_failed(e),
                    "lookup_link": "" if e.doi else "https://www.google.com/search?q=" + urllib.parse.quote_plus(title[:200]),
                    "_group": pre or "~"})
    out.sort(key=lambda r: (r["_group"], int(r["ref_id"]) if r["ref_id"].isdigit() else 10**9, r["ref_id"]))
    return out


def write(lit: Path, lib: dict[str, L.LibraryEntry] | None = None) -> tuple[Path, list[dict]]:
    libdir = lit / "library"
    lib = lib if lib is not None else L.load(libdir)
    r = rows(libdir, lib)
    p = lit / "NEEDS_BROWSER.tsv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: x[k] for k in FIELDS} for x in r)
    return p, r


def next_line(job: Path, r: list[dict]) -> str:
    groups: dict[str, int] = {}
    for x in r:
        groups[x["publisher"]] = groups.get(x["publisher"], 0) + 1
    by = ", ".join(f"{k}: {n}" for k, n in sorted(groups.items(), key=lambda kv: (-kv[1], kv[0])))
    return (f"NEXT: browser retrieval: {len(r)} cited papers have no full text ({by}). Worklist: {job}/literature/NEEDS_BROWSER.tsv. "
            f"In an interactive Claude session with Claude-in-Chrome follow docs/BROWSER_RETRIEVAL.md (your own signed-in browser; "
            f"nothing is bypassed), then run: python3 -m pipeline.literature.ingest {job} --downloads ~/Downloads")
