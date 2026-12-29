"""Stage 2 — retrieve the full texts that survived screening.

Only open-access routes are used, in order:

1. the PDF link OpenAlex already gave us on the search hit,
2. Unpaywall by DOI, which needs a real contact email (set
   `contact_email` in the protocol -- the API rejects placeholders).

Anything not reachable that way is recorded as `needs_manual_retrieval`, not
worked around. No publisher scraping, no paywall circumvention: a review that
cannot say where its PDFs came from is not reproducible, and a review that got
them by evading access controls is not publishable.

A download is verified by its **magic bytes**, never by HTTP status or
Content-Type. Publishers routinely answer a PDF request with a 200 and an
HTML paywall page, which would otherwise be saved as a valid-looking source.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence

import httpx

UNPAYWALL = "https://api.unpaywall.org/v2"
PDF_MAGIC = b"%PDF"
USER_AGENT = "jevrev/0.1"

RETRIEVED = "retrieved"
# Everything not retrieved collapses to one actionable status: a human has to
# go and get it. The reason is kept in `note` -- a 403 from a publisher and a
# missing DOI need the same response from the reviewer, so they need the same
# row in the manifest.
NEEDS_MANUAL = "needs_manual_retrieval"


@dataclass
class FetchResult:
    record_id: str
    status: str
    path: Path | None = None
    sha256: str | None = None
    bytes: int = 0
    source_url: str | None = None
    route: str | None = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.status == RETRIEVED


def slugify(record_id: str, *, max_len: int = 80) -> str:
    """Filesystem-safe name derived from the DOI, so a file is traceable to
    its record by inspection alone."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", record_id).strip("-").lower()
    return (slug[:max_len] or "record").rstrip("-")


def sha256_of(path: str | Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def looks_like_pdf(data: bytes) -> bool:
    return data[:4] == PDF_MAGIC


def unpaywall_pdf_url(doi: str, email: str, *, client: httpx.Client) -> str | None:
    """Unpaywall requires a real address; it 422s on placeholders."""
    response = client.get(f"{UNPAYWALL}/{doi}", params={"email": email})
    if response.status_code != 200:
        return None
    best = response.json().get("best_oa_location") or {}
    return best.get("url_for_pdf")


def fetch_one(
    hit,
    dest_dir: str | Path,
    *,
    contact_email: str | None = None,
    client: httpx.Client | None = None,
    overwrite: bool = False,
) -> FetchResult:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{slugify(hit.id)}.pdf"

    if target.exists() and not overwrite:
        return FetchResult(hit.id, RETRIEVED, target, sha256_of(target),
                           target.stat().st_size, route="cached")

    owned = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=True,
                                    headers={"User-Agent": USER_AGENT})
    try:
        candidates: list[tuple[str, str]] = []
        if hit.pdf_url:
            candidates.append(("openalex", hit.pdf_url))
        if hit.doi and contact_email:
            url = unpaywall_pdf_url(hit.doi, contact_email, client=client)
            if url:
                candidates.append(("unpaywall", url))

        if not candidates:
            note = ("no open-access PDF link" if hit.doi or hit.pmid
                    else "no identifiers to resolve")
            if hit.doi and not contact_email:
                note += "; set contact_email in the protocol to try Unpaywall"
            return FetchResult(hit.id, NEEDS_MANUAL, note=note)

        last_note = ""
        for route, url in candidates:
            try:
                response = client.get(url)
            except httpx.HTTPError as exc:
                last_note = f"{route}: {type(exc).__name__}"
                continue
            if response.status_code != 200:
                last_note = f"{route}: HTTP {response.status_code}"
                continue
            body = response.content
            if not looks_like_pdf(body):
                # Near-certainly an HTML paywall or interstitial served at 200.
                last_note = f"{route}: response was not a PDF ({len(body)} bytes)"
                continue
            target.write_bytes(body)
            return FetchResult(hit.id, RETRIEVED, target, sha256_of(target),
                               len(body), source_url=url, route=route)
        return FetchResult(hit.id, NEEDS_MANUAL, note=last_note or "all routes exhausted")
    finally:
        if owned:
            client.close()


def fetch_all(
    hits: Sequence,
    dest_dir: str | Path,
    *,
    contact_email: str | None = None,
    overwrite: bool = False,
) -> list[FetchResult]:
    results = []
    with httpx.Client(timeout=60.0, follow_redirects=True,
                      headers={"User-Agent": USER_AGENT}) as client:
        for hit in hits:
            results.append(fetch_one(hit, dest_dir, contact_email=contact_email,
                                     client=client, overwrite=overwrite))
    return results


# ------------------------------------------------------------- manifest

MANIFEST_HEADER = (
    "| record | status | file | sha256 | bytes | route | source url | retrieved |\n"
    "|---|---|---|---|---|---|---|---|\n"
)


def manifest_rows(results: Iterable[FetchResult], *, on: str | None = None) -> str:
    stamp = on or date.today().isoformat()
    lines = []
    for r in results:
        lines.append(
            f"| {r.record_id} | {r.status} | {r.path.name if r.path else '-'} | "
            f"{(r.sha256 or '-')[:16]} | {r.bytes or '-'} | {r.route or '-'} | "
            f"{r.source_url or r.note or '-'} | {stamp if r.ok else '-'} |"
        )
    return "\n".join(lines) + "\n"


def write_manifest_jsonl(results: Sequence[FetchResult], path: str | Path) -> Path:
    """Full digests, machine-readable.

    The Markdown manifest truncates the hash for readability, and `verify()`
    otherwise compares against digests held in memory -- which do not survive
    a restart. This is what makes verification possible tomorrow.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for r in results:
            row = {**r.__dict__, "path": str(r.path) if r.path else None}
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def load_manifest(path: str | Path) -> list[FetchResult]:
    results = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["path"] = Path(row["path"]) if row.get("path") else None
        results.append(FetchResult(**row))
    return results


def write_manifest(results: Sequence[FetchResult], path: str | Path, *, on: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Source manifest\n\nEvery full text this review relies on. A row with "
        f"status `{NEEDS_MANUAL}` must be resolved by hand before the paper cites it.\n\n"
        + MANIFEST_HEADER + manifest_rows(results, on=on),
        encoding="utf-8",
    )
    return path


@dataclass
class VerifyReport:
    ok: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.changed and not self.missing


def verify(results: Sequence[FetchResult]) -> VerifyReport:
    """Re-hash every retrieved file. A source that changed under you is not the
    source you read."""
    report = VerifyReport()
    for r in results:
        if not r.ok or r.path is None:
            continue
        if not Path(r.path).exists():
            report.missing.append(r.record_id)
        elif sha256_of(r.path) != r.sha256:
            report.changed.append(r.record_id)
        else:
            report.ok.append(r.record_id)
    return report
