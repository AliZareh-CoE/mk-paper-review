"""S5 review report, rendered from the ledger only (K-37–K-40; goal C7 "every finding has evidence", C8 "deliverables
render from one ledger").

Sections: summary counts (computed here from the ledger) · Confirmed findings · For the author to check
(NEEDS_AUTHOR, CANDIDATE) · what was checked and found in order (one line per stage). REJECTED findings are counted,
never listed. A CONFIRMED finding with no evidence item that passed its check is a ledger error: rendering stops.
Quotes are the cited paper's own words (located by code), shown next to the manuscript sentence.

usage: python -m pipeline.report <job_dir>   → <job_dir>/deliverables/review.md
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
from collections import Counter
from pathlib import Path

from pipeline.ledger import STATUSES, Finding, load

STAGE_TITLE = {"S0-prepass": "Manuscript checks", "S1-citation": "Citations", "S3-math": "Equations",
               "S3-numbers": "Numbers and claims"}
BY = {"code": "checked by code", "model": "model judgement", "human": "checked by a person"}


class LedgerError(ValueError):
    pass


def _loc(f: Finding) -> str:
    l = f.location
    parts = []
    if l.get("page"):
        parts.append(f"p. {l['page']}")
    if l.get("marker"):
        parts.append(f"cites {l['marker']}")
    if l.get("equation"):
        parts.append(f"eq. ({l['equation']})")
    if l.get("runs") and l.get("n_runs", 1) > 1:
        parts.append(f"{'flagged' if f.stage == 'S1-citation' else 'found'} in {len(l['runs'])} of {l['n_runs']} runs")
    basis = {"abstract": "judged on the abstract only", "reference_string": "judged on the title only — add the PDF"}
    if l.get("evidence_basis") in basis:
        parts.append(basis[l["evidence_basis"]])
    if l.get("ref") and f.stage != "S1-citation":
        parts.append(f"ref [{l['ref']}]")

    if l.get("span"):
        parts.append(f"“{l['span']}”")
    return ", ".join(parts) or "—"


def _finding(f: Finding) -> list[str]:
    out = [f"### {f.id} · {_loc(f)}", "", f.claim, ""]
    if f.location.get("sentence"):
        out += [f"**Manuscript:** “{f.location['sentence'].strip()}”", ""]
    for e in f.evidence:
        mark = "✔" if e["verified"] else ("✘" if e["by"] == "code" else "·")
        if e["type"] == "quote":
            if e["verified"]:
                out += [f"> “{e['text']}”  ", f"> — {e['where']} ({BY[e['by']]}: found in the cited paper)", ""]
            continue          # unlocated quotes are never shown as the paper's words
        out += [f"- {mark} *{e['type']}* ({BY[e['by']]}{', ' + e['where'] if e['where'] else ''}): {e['text']}"]
    return out + ["", f"<sub>provenance: {f.provenance}</sub>", ""]


def check(found: list[Finding]):
    bad = [f.id for f in found if f.status == "CONFIRMED" and not any(e["verified"] for e in f.evidence)]
    if bad:
        raise LedgerError(f"CONFIRMED without verified evidence: {bad}")


HOW_TO_READ = """**How to read this report.** *Confirmed* = independent evidence supports it (a vision model re-read the
equation on the page image, or code established a fact). *For the author to check* = a model or a lint raised it but
nothing independent confirmed it — every item shows its evidence; for citations, the sentences quoted from the cited
paper were found in that paper by code (page given), so you can verify them in seconds. Findings rejected by
verification are counted, not listed. Nothing here is a verdict on the paper; you decide."""


def coverage(job: Path) -> list[str]:
    """What was checked, from the job's own files (shown under the title)."""
    out = []
    man = job / "literature" / "library" / "manifest.jsonl"
    if man.exists():
        lib = [json.loads(l) for l in man.read_text().splitlines() if l.strip()]
        out.append(f"references {len(lib)} (resolved {sum(e['resolved'] for e in lib)}, full text "
                   f"{sum(bool(e['text']) for e in lib)}, retracted {sum(bool(e['is_retracted']) for e in lib)})")
    cc = job / "literature" / "citation_checks.json"
    if cc.exists():
        chk = json.loads(cc.read_text())
        out.append(f"citations checked {len(chk)} (against the cited paper's full text {sum(c['evidence'] == 'fulltext' for c in chk)}, "
                   f"abstract only {sum(c['evidence'] == 'abstract' for c in chk)}, title only "
                   f"{sum(c['evidence'] == 'reference_string' for c in chk)}; with a sentence quoted from the cited paper "
                   f"{sum(bool(c.get('quote_verified')) for c in chk)})")
    eq = job / "manuscript" / "equations.json"
    if eq.exists():
        out.append(f"numbered equations {len(json.loads(eq.read_text()))}")
    return out


def render(found: list[Finding], title: str = "Pre-submission review", job: Path | None = None) -> str:
    check(found)
    c = Counter(f.status for f in found)
    runs = sorted({f.location.get("n_runs") for f in found if f.stage == "S3-math" and f.location.get("n_runs")})
    cov = (coverage(job) if job else []) + ([f"math seat runs {runs[-1]}"] if runs else [])
    lines = [f"# {title}", ""] + ([f"*Checked:* {' · '.join(cov)} — {datetime.date.today().isoformat()}", ""] if cov else []) + \
            [HOW_TO_READ, "",
             f"Findings in the ledger: {len(found)} — confirmed {c['CONFIRMED']}, for the author to check "
             f"{c['NEEDS_AUTHOR'] + c['CANDIDATE']}, rejected by verification {c['REJECTED']} (not listed).", "",
             "| Area | Confirmed | To check |", "|---|---|---|"]
    for st, name in STAGE_TITLE.items():
        fs = [f for f in found if f.stage == st]
        if fs:
            lines.append(f"| {name} | {sum(f.status == 'CONFIRMED' for f in fs)} | "
                         f"{sum(f.status in ('NEEDS_AUTHOR', 'CANDIDATE') for f in fs)} |")
    for heading, statuses in (("Confirmed findings", ("CONFIRMED",)), ("For the author to check", ("NEEDS_AUTHOR", "CANDIDATE"))):
        lines += ["", f"## {heading}", ""]
        sel = [f for f in found if f.status in statuses]
        if not sel:
            lines += ["None.", ""]
        for st, name in STAGE_TITLE.items():
            fs = [f for f in sel if f.stage == st]
            if fs:
                lines += [f"#### {name}", ""]
                def order(f):   # equations in paper order, so findings on one equation sit together (exp27 M2:
                    eq = re.match(r"\d+", str(f.location.get("equation") or ""))   # the merge never joins distinct
                    return (STATUSES.index(f.status), int(eq.group()) if eq else 10**6,     # problems, so a few
                            -len(f.location.get("runs") or []), str(f.location.get("page") or ""), f.id)  # duplicates remain)
                for f in sorted(fs, key=order):
                    lines += _finding(f)
    return "\n".join(lines).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    a = ap.parse_args()
    d = a.job / "deliverables"
    d.mkdir(exist_ok=True)
    head = a.job / "manuscript" / "text_order_sanitized.txt"
    title = "Pre-submission review"
    if head.exists():
        from pipeline.literature.related import manuscript_head
        t, _ = manuscript_head(a.job / "manuscript")
        title = f"Pre-submission review — {t}" if t else title
    (d / "review.md").write_text(render(load(a.job), title, a.job))
    print(d / "review.md")


if __name__ == "__main__":
    main()
