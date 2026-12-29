"""Browser-download ingest (EXPLORATORY, exp41): PDFs the operator downloaded in a signed-in browser -> literature/inbox/ref<N>.pdf.

    python3 -m pipeline.literature.ingest <job_dir> [--downloads ~/Downloads] [--since-hours 72 | --all] [--dry-run]
                                          [--override <file>=<ref id> ...]

What it does, for every candidate PDF (the job's literature/inbox/ first, then the downloads folder):
  1. is it a whole, readable PDF?  (%PDF header, %%EOF near the end, size, text on the first pages) -- else REFUSED (corrupt);
  2. WHICH reference is it?  identity is established only from the file itself, never from its name:
       a. a reference's DOI printed in the PDF metadata or on its first two pages  (method "doi"), else
       b. a reference's full title found, as a whole, in the first-page text        (method "title"; also needed for references
          without a DOI);
     a DOI printed in the file that DIFFERS from the matched reference's DOI refuses the file (the paper is probably another one);
     no match at all, or two references matching, refuses the file;
  3. accepted files are copied to <job>/literature/inbox/ref<N>.pdf and stored in the library (pdf + extracted text), with the
     sha256 and a row in <job>/literature/browser_manifest.csv (rid, doi, url, date, bytes, sha256, method, source file name);
  4. every decision (accepted / refused / duplicate / already have) is appended to <job>/literature/ingest_log.jsonl.

Files in the downloads folder are only READ: never moved, renamed or deleted. Refused files in the job's inbox are moved to
inbox/rejected/ (never deleted), so the next run does not retry them. Nothing is sent anywhere, no cookies or credentials are read
or stored, and the PDF text is extracted locally. `--override file=N` accepts one named file for reference N although its identity
could not be verified; it is logged as method "operator_override" and is the operator's explicit decision.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from pipeline.literature import library as L

MIN_BYTES = 20_000
MIN_TEXT = 500
DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\]\)\}\\,;]+", re.I)
MANIFEST_FIELDS = ["rid", "doi", "url", "date", "bytes", "sha256", "method", "source_file", "source"]
SKIP_SUFFIX = (".crdownload", ".part", ".tmp", ".download")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_doi(s: str) -> str:
    return s.strip().rstrip(".,;:)]}'\"").lower()


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}


def norm_alnum(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ reading a PDF
def _run(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def inspect_pdf(p: Path, min_bytes: int = MIN_BYTES) -> dict:
    """{ok, reason, text (first two pages), flat (same, no whitespace), meta_dois, size}. Never raises on a bad file."""
    out = {"ok": False, "reason": "", "text": "", "flat": "", "meta_dois": set(), "size": 0}
    try:
        data = p.read_bytes()
    except OSError as e:
        out["reason"] = f"cannot read the file ({type(e).__name__})"
        return out
    out["size"] = len(data)
    if not data.startswith(b"%PDF-"):
        out["reason"] = "not a PDF (the header is not %PDF: a saved web page, a login or paywall page?)"
    elif len(data) < min_bytes:
        out["reason"] = f"too small to be a paper ({len(data)} bytes)"
    elif b"%%EOF" not in data[-2048:]:
        out["reason"] = "truncated or corrupt PDF (no %%EOF marker at the end: an interrupted download?)"
    if out["reason"]:
        return out
    txt = _run(["pdftotext", "-l", "2", "-layout", str(p), "-"])
    if txt is None:
        out["reason"] = "corrupt PDF (pdftotext could not read it)"
        return out
    if len(txt.strip()) < MIN_TEXT:
        out["reason"] = "no extractable text on the first pages (scanned image or protected PDF)"
        return out
    meta = (_run(["pdfinfo", str(p)]) or "") + data[:300_000].decode("latin-1") + data[-300_000:].decode("latin-1")
    out.update(ok=True, reason="ok", text=txt, flat=re.sub(r"\s+", "", txt.lower()),
               meta_dois={clean_doi(m) for m in DOI_RE.findall(meta)})
    return out


def printed_dois(info: dict) -> set[str]:
    return {clean_doi(m) for m in DOI_RE.findall(info["text"])} | info["meta_dois"]


# ------------------------------------------------------------------ identity
def doi_in(doi: str, info: dict) -> bool:
    d = clean_doi(doi)
    if not d:
        return False
    if d in info["meta_dois"]:
        return True
    return re.search(re.escape(d) + r"(?![0-9a-z])", info["flat"]) is not None      # flat: survives a line break inside the DOI


def title_in(title: str, info: dict) -> bool:
    """The whole title, as a whole, in the first-page text (case, punctuation and spacing aside). Four significant words at least:
    a short title would match any paper that uses those words."""
    t = norm_alnum(title)
    if len(words(title)) < 4:
        return False
    page1 = info["text"].split("\f")[0]
    return t in norm_alnum(page1)


def identify(info: dict, entries: list[L.LibraryEntry], hint_rid: str | None = None) -> tuple[str | None, str, str]:
    """-> (rid or None, method, reason). The reason is always filled in: it is what the operator reads when a file is refused."""
    printed = printed_dois(info)
    by_doi = [e for e in entries if e.doi and doi_in(e.doi, info)]
    by_title = [e for e in entries if e.title and title_in(e.title, info)]
    cands, method = (by_doi, "doi") if by_doi else (by_title, "title")
    if len(cands) > 1:
        both = [e for e in by_doi if e in by_title]
        if len(both) == 1:
            cands, method = both, "doi+title"
    if len(cands) > 1:
        return None, "", "ambiguous: matches references " + ", ".join(e.rid for e in cands)
    if not cands:
        seen = sorted(printed)[:3]
        return None, "", ("no reference's DOI or full title appears in the file"
                          + (f" (it prints DOI {', '.join(seen)})" if seen else " (it prints no DOI)"))
    e = cands[0]
    if method == "title" and e.doi and printed and clean_doi(e.doi) not in printed:
        return None, "", (f"title matches reference {e.rid} but the file prints DOI {', '.join(sorted(printed)[:3])}, "
                          f"not the reference's {e.doi}: probably a different paper")
    if hint_rid and hint_rid != e.rid:
        return None, "", f"named ref{hint_rid}.pdf but its content is reference {e.rid} ({method})"
    return e.rid, method, f"matched reference {e.rid} by {method}"


# ------------------------------------------------------------------ the run
def candidates(lit: Path, downloads: list[Path], since_hours: float | None) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    inbox = lit / "inbox"
    if inbox.is_dir():
        out += [(p, "inbox") for p in sorted(inbox.glob("*.pdf")) if p.is_file()]
    cutoff = time.time() - since_hours * 3600 if since_hours else None
    for d in downloads:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pdf")):
            if p.is_file() and not p.name.lower().endswith(SKIP_SUFFIX) and (cutoff is None or p.stat().st_mtime >= cutoff):
                out.append((p, "downloads"))
    return out


def _write_manifest(libdir: Path, lib: dict) -> None:
    with open(libdir / "manifest.jsonl", "w") as f:
        for e in lib.values():
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")


def store(lit: Path, e: L.LibraryEntry, src: Path, origin: str, method: str, row_date: str) -> dict:
    """Copy src -> inbox/ref<N>.pdf (when it is not already there) and into the library; update and return the manifest row."""
    sr = L.safe_rid(e.rid)
    inbox_dst = lit / "inbox" / f"ref{sr}.pdf"
    inbox_dst.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    if src.resolve() != inbox_dst.resolve():
        inbox_dst.write_bytes(data)
    lib = lit / "library"
    (lib / "pdf").mkdir(parents=True, exist_ok=True)
    (lib / "text").mkdir(parents=True, exist_ok=True)
    (lib / "pdf" / f"ref{sr}.pdf").write_bytes(data)
    (lib / "text" / f"ref{sr}.txt").write_text(L.extract_text(lib / "pdf" / f"ref{sr}.pdf"))
    digest = hashlib.sha256(data).hexdigest()
    url = f"https://doi.org/{e.doi}" if e.doi else (e.openalex or "")
    e.pdf, e.text, e.sha256 = f"pdf/ref{sr}.pdf", f"text/ref{sr}.txt", digest
    e.fulltext_source = "browser_download" if origin == "downloads" else "human_inbox"
    e.fulltext_url, e.needs_human = url or src.name, False
    e.notes = e.notes + [f"full text added {row_date[:10]} by the browser ingest ({origin}, matched by {method})"]
    return {"rid": e.rid, "doi": e.doi or "", "url": url, "date": row_date, "bytes": len(data), "sha256": digest, "method": method,
            "source_file": src.name, "source": origin}


def ingest(job: Path, downloads: list[Path] | None = None, since_hours: float | None = 72, dry_run: bool = False,
           overrides: dict[str, str] | None = None, min_bytes: int = MIN_BYTES) -> dict:
    """Returns {accepted: [...], refused: [...], duplicate: [...], already: [...]} (each item a dict with file, rid, method, reason)."""
    lit = job / "literature"
    libdir = lit / "library"
    if not (libdir / "manifest.jsonl").is_file():
        raise SystemExit(f"{libdir}/manifest.jsonl not found: run the library stage first (or mirror the job's manifest.jsonl there)")
    lib = L.load(libdir)
    entries = list(lib.values())
    overrides = overrides or {}
    res = {"accepted": [], "refused": [], "duplicate": [], "already": [], "downloads_scanned": 0}
    taken: dict[str, str] = {}                                    # rid -> sha256 accepted in this run
    seen_sha: dict[str, str] = {e.sha256: e.rid for e in entries if e.sha256}
    log_rows: list[dict] = []
    manifest_rows: list[dict] = []
    stamp = now()
    cands = candidates(lit, downloads or [], since_hours)
    res["downloads_scanned"] = sum(1 for _, o in cands if o == "downloads")
    cands.sort(key=lambda po: (0 if po[1] == "inbox" else 1, po[0].name, po[0].stat().st_size))
    for p, origin in cands:
        info = inspect_pdf(p, min_bytes)
        digest = sha256_file(p) if p.is_file() else ""
        item = {"file": p.name, "origin": origin, "sha256": digest, "rid": None, "method": "", "reason": ""}
        hint = re.fullmatch(r"ref(.+)\.pdf", p.name)
        if p.name in overrides and info["ok"]:
            rid = overrides[p.name]
            ok_ref = rid in lib
            rid, method, why = (rid, "operator_override", f"operator override: accepted for reference {rid} without identity check") if ok_ref else (None, "", f"override names unknown reference {rid}")
        elif not info["ok"]:
            rid, method, why = None, "", info["reason"]
        else:
            rid, method, why = identify(info, entries, hint.group(1) if (hint and origin == "inbox") else None)
        item.update(rid=rid, method=method, reason=why)
        if rid is None:
            item["decision"] = "refused"
            res["refused"].append(item)
        elif digest in seen_sha:
            item.update(decision="duplicate", reason=f"identical file already stored for reference {seen_sha[digest]}")
            res["duplicate"].append(item)
        elif lib[rid].text and rid not in taken:
            item.update(decision="already_have", reason=f"reference {rid} already has full text ({lib[rid].fulltext_source})")
            res["already"].append(item)
        elif rid in taken:
            item.update(decision="duplicate", reason=f"reference {rid} was already satisfied by another file in this run")
            res["duplicate"].append(item)
        else:
            item["decision"] = "accepted"
            res["accepted"].append(item)
            taken[rid] = digest
            seen_sha[digest] = rid
            if not dry_run:
                manifest_rows.append(store(lit, lib[rid], p, origin, method, stamp))
        log_rows.append({"date": stamp, **item})
        if origin == "inbox" and item["decision"] == "refused" and not dry_run:      # quarantine, never delete; downloads are never touched
            (lit / "inbox" / "rejected").mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), lit / "inbox" / "rejected" / p.name)
    if not dry_run and (log_rows or manifest_rows):
        lit.mkdir(parents=True, exist_ok=True)
        with open(lit / "ingest_log.jsonl", "a") as f:
            for r in log_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if manifest_rows:
            mp = lit / "browser_manifest.csv"
            new = not mp.exists()
            with open(mp, "a", newline="") as f:
                w = csv.DictWriter(f, MANIFEST_FIELDS)
                if new:
                    w.writeheader()
                w.writerows(manifest_rows)
            _write_manifest(libdir, lib)
    return res


def report(res: dict, job: Path, dry_run: bool) -> str:
    L_ = [f"{'DRY RUN: nothing written. ' if dry_run else ''}browser ingest for {job}: downloads scanned {res['downloads_scanned']}, "
          f"accepted {len(res['accepted'])}, refused {len(res['refused'])}, duplicate {len(res['duplicate'])}, already have {len(res['already'])}"]
    for k, tag in (("accepted", "OK      "), ("duplicate", "DUPLICATE"), ("already", "HAVE    "), ("refused", "REFUSED ")):
        for it in res[k][:25]:
            L_.append(f"  {tag} {it['file']}" + (f" -> ref{it['rid']}.pdf ({it['method']})" if it["decision"] == "accepted" else f": {it['reason']}"))
        if len(res[k]) > 25:
            L_.append(f"  ... and {len(res[k]) - 25} more {k}")
    return "\n".join(L_)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("job", type=Path, help="job directory (jobs/<slug>), or a mirror holding literature/library/manifest.jsonl")
    ap.add_argument("--downloads", type=Path, action="append", default=None, help="folder to scan (repeatable; default ~/Downloads)")
    ap.add_argument("--since-hours", type=float, default=72, help="only PDFs modified within this many hours (default 72)")
    ap.add_argument("--all", action="store_true", help="scan every PDF in the downloads folder, whatever its age")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--override", action="append", default=[], metavar="FILE=REF", help="accept FILE for reference REF without identity check (logged)")
    ap.add_argument("--min-bytes", type=int, default=MIN_BYTES)
    a = ap.parse_args(argv)
    dl = a.downloads if a.downloads is not None else [Path.home() / "Downloads"]
    ov = dict(x.split("=", 1) for x in a.override if "=" in x)
    res = ingest(a.job, dl, None if a.all else a.since_hours, a.dry_run, ov, a.min_bytes)
    print(report(res, a.job, a.dry_run))
    if res["accepted"] and not a.dry_run:
        print(f"NEXT: if this job lives on another machine, copy the new files: scp {a.job}/literature/inbox/ref*.pdf "
              f"<host>:<job dir>/literature/inbox/ ; then rerun the review command (citation checks are redone only for the papers that just arrived).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
