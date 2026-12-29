"""Literature tracking workbook (literature.xlsx): every record, every decision, PRISMA counts.

Sheets: PRISMA · Evidence (for the author: each citing sentence next to the sentences quoted from the cited paper,
where they are, whether code found them there, and a column to confirm) · References (cited works: resolution,
retraction, full text) · Citation checks (sentence × reference verdicts) · Search log (query → matched/retrieved per database) · Records (every deduplicated
hit and its screening decision) · Label sample (stratified sample for the human to label → calibrated threshold).
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.utils import get_column_letter

from pipeline.literature.evidence import where

HEAD = PatternFill("solid", fgColor="DCE6F1")
GOOD, BAD, WARN, GREY = (PatternFill("solid", fgColor=c) for c in ("E2F0D9", "F8D7DA", "FFF3CD", "EEEEEE"))
VERDICT_FILL = {"SUPPORTED": GOOD, "OK_TOPICAL": GOOD, "include": GOOD, "NOT_SUPPORTED": BAD, "CONTRADICTED": BAD, "NOT_FOUND": BAD, "CLEARLY_WRONG": BAD,
                "exclude": GREY, "UNCLEAR": WARN, "unsure": WARN, "NO_EVIDENCE": WARN, "UNSTABLE": WARN,
                **{v: GOOD for v in ("yes", "yes (ignoring PDF line breaks, hyphens, case)")}, "NO: not in the cited paper": BAD}
FOUND = {"exact": "yes", "normalized": "yes (ignoring PDF line breaks, hyphens, case)"}


def _sheet(wb, name, header, rows, widths=None, color_col=None):
    ws = wb.create_sheet(name)
    ws.append(header)
    for c in ws[1]:
        c.font, c.fill, c.alignment = Font(bold=True), HEAD, Alignment(wrap_text=True, vertical="top")
    for r in rows:
        vals = [json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for v in r]
        ws.append([ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v for v in vals])  # PDF text has control chars
    for i, w in enumerate(widths or [], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        if color_col is not None:
            f = VERDICT_FILL.get(str(row[color_col].value))
            if f:
                row[color_col].fill = f
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def build(path: Path, *, library: list, checks: list | None = None, search_log: dict | None = None,
          records: list | None = None, protocol: dict | None = None, seed: int = 0):
    wb = Workbook()
    wb.remove(wb.active)
    checks, records = checks or [], records or []
    lib = [asdict(e) if hasattr(e, "__dataclass_fields__") else e for e in library]
    chk = [asdict(c) if hasattr(c, "__dataclass_fields__") else c for c in checks]

    screened = [r for r in records if r.get("screen_choice") not in (None, "not screened")]
    prisma = [
        ("Cited works in the reference list", len(lib)),
        ("  resolved to a bibliographic record", sum(e["resolved"] for e in lib)),
        ("  retracted", sum(bool(e["is_retracted"]) for e in lib)),
        ("  full text obtained", sum(bool(e["text"]) for e in lib)),
        ("  full text needs a human", sum(bool(e["needs_human"]) for e in lib)),
        ("Citation checks (sentence × reference)", len(chk)),
        ("  supported (full text, verified quote)", sum(c["verdict"] == "SUPPORTED" for c in chk)),
        ("  topical match (abstract only)", sum(c["verdict"] == "OK_TOPICAL" for c in chk)),
        ("  flagged: not supported / clearly wrong / self-citation", sum(c["verdict"] in ("CONTRADICTED", "NOT_FOUND", "NOT_SUPPORTED", "CLEARLY_WRONG") or c["self_citation_flag"] for c in chk)),
        ("  unclear / no evidence", sum(c["verdict"] in ("UNCLEAR", "NO_EVIDENCE") for c in chk)),
        ("  unstable: runs disagreed, author decides from the quotes", sum(c["verdict"] == "UNSTABLE" for c in chk)),
        ("  with ≥ 1 sentence quoted from the cited paper and found there by code", sum(bool(c.get("quote_verified")) for c in chk)),
        ("    from its full text", sum(bool(c.get("quote_verified")) and c["evidence"] == "fulltext" for c in chk)),
        ("    from its abstract only", sum(bool(c.get("quote_verified")) and c["evidence"] == "abstract" for c in chk)),
        ("Records identified by search (before deduplication)", (search_log or {}).get("retrieved")),
        ("Records after deduplication", len(records)),
        ("  already cited by the manuscript", sum(bool(r.get("already_cited")) for r in records)),
        ("Records screened (title + abstract)", len(screened)),
        ("  include", sum(r.get("screen_choice") == "include" for r in screened)),
        ("  exclude", sum(r.get("screen_choice") == "exclude" for r in screened)),
        ("  unsure", sum(r.get("screen_choice") == "unsure" for r in screened)),
        ("  retrieved (kept for full-text reading)", sum(bool(r.get("retrieve")) for r in screened)),
        ("  escalated to a human", sum(bool(r.get("needs_human")) for r in screened)),
    ]
    ws = _sheet(wb, "PRISMA", ["Stage", "Count"], prisma, [60, 12])
    if protocol:
        ws.append([]); ws.append(["Review question", protocol.get("review_question")])
        ws.append(["Inclusion", protocol.get("inclusion")]); ws.append(["Exclusion", protocol.get("exclusion")])
        for q in protocol.get("queries", []):
            ws.append(["Query", q])

    ev = []
    for c in chk:
        qs = c.get("quotes") or ([{"quote": c["quote"], "found": bool(c["quote_verified"]), "match": "exact",
                                   "location": "fulltext", "page": None, "source_span": c["quote"]}] if c.get("quote") else [])
        for j, e in enumerate(qs or [None]):
            first = j == 0
            ev.append([c["page"] if first else None, c["rid"], c["sentence"] if first else "″",
                       (e["source_span"] if e["found"] else e["quote"]) if e else "(no quote: " + (
                           "reference string only" if c["evidence"] == "reference_string" else c["evidence"]) + ")",
                       where(e) if e else None, (FOUND[e["match"]] if e["found"] else "NO: not in the cited paper") if e else None,
                       c["verdict"] if first else None, None, None])
    _sheet(wb, "Evidence", ["Manuscript page", "Ref", "Citing sentence (manuscript)", "Quoted from the cited paper",
                            "Where in the cited paper", "Found by code", "Verdict", "Author confirms (y/n)", "Author note"],
           ev, [9, 6, 60, 70, 14, 11, 15, 12, 30], color_col=5)

    _sheet(wb, "References", ["Ref", "Reference entry", "Resolved", "Title (OpenAlex)", "Year", "Venue", "Type", "DOI",
                              "Retracted", "Full text source", "Full text URL", "sha256", "Needs human", "Notes"],
           [[e["rid"], e["reference"], e["resolved"], e["title"], e["year"], e["venue"], e["type"], e["doi"],
             e["is_retracted"], e["fulltext_source"], e["fulltext_url"], e["sha256"], e["needs_human"], e["notes"]] for e in lib],
           [6, 50, 9, 40, 7, 25, 10, 24, 9, 12, 30, 18, 9, 30])
    _sheet(wb, "Citation checks", ["Page", "Marker", "Ref", "Citing sentence", "Evidence", "Verdict", "Self-citation flag",
                                   "Quote (verbatim, cited paper)", "Quote found by code", "Quotes found / proposed",
                                   "Copy-exactly retry", "Verdict per run", "Top paragraph scores", "Judge note"],
           [[c["page"], c["marker"], c["rid"], c["sentence"], c["evidence"], c["verdict"], c["self_citation_flag"],
             c["quote"], c["quote_verified"],
             f'{sum(e["found"] for e in c["quotes"])}/{len(c["quotes"])}' if c.get("quotes") else None,
             c.get("quote_retry"), " / ".join(c.get("run_verdicts") or []) or None, c["top_paragraph_scores"],
             c["justification"]] for c in chk],
           [6, 10, 6, 60, 10, 15, 10, 50, 9, 9, 8, 24, 14, 50], color_col=5)
    if search_log:
        _sheet(wb, "Search log", ["Database", "Query", "Matched (database count)", "Retrieved"],
               [[q["database"], q["query"], q["matched"], q["retrieved"]] for q in search_log.get("queries", [])], [16, 80, 14, 10])
    if records:
        recs = sorted(records, key=lambda r: -(r.get("p_include") or -1))
        _sheet(wb, "Records", ["Record id", "Title", "Year", "Venue", "Source", "DOI", "Citations", "Already cited",
                               "Decision", "P(include)", "Retrieve", "Needs human", "Reason", "PDF URL", "Abstract"],
               [[r["id"], r["title"], r["year"], r["venue"], r["source_db"], r["doi"], r["citations"], r["already_cited"],
                 r.get("screen_choice"), r.get("p_include"), r.get("retrieve"), r.get("needs_human"), r.get("reason"),
                 r["pdf_url"], (r["abstract"] or "")[:1500]] for r in recs],
               [26, 50, 6, 22, 12, 22, 8, 8, 10, 9, 8, 8, 30, 25, 60], color_col=8)
        # stratified label sample: 10 per P(include) band, for the calibrate stage (JevRev validate.load_labels)
        rng, bands = random.Random(seed), [(0, .1), (.1, .5), (.5, .9), (.9, 1.01)]
        sample = []
        for lo, hi in bands:
            pool = [r for r in screened if r.get("p_include") is not None and lo <= r["p_include"] < hi]
            sample += rng.sample(pool, min(10, len(pool)))
        # column names match jevrev.validate.load_labels (id, human_include); `run.py screen --labels literature.xlsx`
        _sheet(wb, "Label sample", ["id", "human_include", "Title", "P(include)", "Abstract"],
               [[r["id"], None, r["title"], r.get("p_include"), (r["abstract"] or "")[:1500]] for r in sample],
               [26, 14, 50, 9, 80])
    wb.save(path)
    return path
