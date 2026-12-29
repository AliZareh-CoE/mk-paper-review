"""Audit a written review package against its own rules (S6 consistency, first part — code only, no model):
  1. every issue id cited in any document ([F-xxxxxxxx]) exists in the ledger;
  2. every CONFIRMED finding (and every finding the package calls major) appears in the expert review and major issues;
  3. every quoted manuscript passage (strengths, issue locations, fix targets "Current: …", grammar edits) occurs in the
     LaTeX source or the PDF text (council.located) — none may be invented; quotes of cited papers are exempt (they
     were located in the cited paper);
  4. every document has a PDF (1_deliverables_pdf/);
  5. no deliverable (Markdown, LaTeX, README, PDF text) contains the strings api_key or x-api-key (A1: credentials never
     leave the project's env file; the message names only the file and line, never what follows the name);
  6. no manuscript quote is printed in more than one report, each issue has exactly one detail block (package_dedup.check_no_repeat);
  7. (sweep-mk12) no sentence longer than 60 characters appears twice in one document (self-repeat) nor, in --split output, in two documents.
Layouts: default = deliverables/review.md + review.pdf (one document); --split = 2_sources_md_tex/*.md + 1_deliverables_pdf/*.pdf (the mode is read from the files).
Exit status 1 on any violation; the report is printed and written to deliverables/internal/CHECK.md.

usage: python -m pipeline.check_package <job_dir>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pipeline.council import located
from pipeline.deliverables import findings
from pipeline.package import DOCS
from pipeline.urlsafe import leaks

ID = re.compile(r"\bF-[0-9a-f]{8}\b")
QUOTE_MD = re.compile(r"^\s*>\s*“(.+?)”\s*$", re.M)          # strengths and issue locations: > “…”
EDIT_MD = re.compile(r"^- “(.+?)” → ", re.M)                    # grammar audit: - “quote” → “fix”
CURRENT_MD = re.compile(r"^- Current: “(.+?)”\s*$", re.M)       # fixes: - Current: “…”


def displayed_located(job: Path) -> set[str]:
    """Displayed forms (council.show: \\cite → [n], LaTeX stripped) of every raw quote the council already located:
    issue members' current / fix[].current / quote, and the ledger's quote evidence. The documents print the displayed
    form, which no longer substring-matches the source ("\\log" → "log ", "\\Sigma" → "Σ"; smoke39 71/78 ✘)."""
    import json
    from pipeline.council import show
    raws: set[str] = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("current", "quote", "located_quote") and isinstance(v, str) and v.strip():
                    raws.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    p = job / "council/issues.json"
    if p.is_file():
        walk(json.loads(p.read_text()))
    for name in ("ledger/findings.jsonl",):
        q = job / name
        if q.is_file():
            for line in q.read_text().splitlines():
                if line.strip():
                    try:
                        walk(json.loads(line))
                    except ValueError:
                        pass
    out = set()
    for r in raws:
        try:
            out.add(" ".join(show(job, r).split()))
        except Exception:  # noqa: BLE001
            pass
    return out


def check(job: Path) -> tuple[list[str], dict]:
    from pipeline.package import is_major
    disp = displayed_located(job)

    def ok(q: str) -> bool:
        return bool(located(job, q)) or " ".join(q.split()) in disp
    d = job / "deliverables"
    src, pdfd = d / "2_sources_md_tex", d / "1_deliverables_pdf"
    single = (d / "review.md").exists()
    F = findings(job)
    ids = {f.id for f in F["all"]}
    bad, stats = [], {"ids_cited": 0, "quotes_checked": 0, "edits_checked": 0, "fixes_checked": 0}
    import json
    led = d / "internal" / "issue_ledger.jsonl"
    lrows = [json.loads(l) for l in led.read_text().splitlines() if l.strip()] if led.exists() else []
    home = {r["id"]: r.get("home") for r in lrows}
    if single:
        docs = {"review": (d / "review.md").read_text()}
        if not (d / "review.pdf").exists():
            bad.append("missing PDF: review.pdf")
    else:
        docs = {n: (src / f"{n}.md").read_text() for n in DOCS if (src / f"{n}.md").exists()}
        for n in DOCS:
            flow_needed = n != "flow_feedback" or "flow_feedback" in home.values()      # a package without flow issues may omit the flow document
            if n not in docs and flow_needed:
                bad.append(f"missing document: {n}.md")
            if not (pdfd / f"{n}.pdf").exists() and (flow_needed or n in docs):
                bad.append(f"missing PDF: {n}.pdf")
    for n, t in docs.items():
        for i in set(ID.findall(t)):
            stats["ids_cited"] += 1
            if i not in ids:
                bad.append(f"{n}: cites {i}, which is not in the ledger")
        for q in QUOTE_MD.findall(t):
            stats["quotes_checked"] += 1
            if q.count("“") == 0 and not ok(q) and not _cited_paper_quote(t, q):
                bad.append(f"{n}: quoted text not in the manuscript: “{q[:80]}”")
        for q in CURRENT_MD.findall(t):
            stats["fixes_checked"] += 1
            if not ok(q):
                bad.append(f"{n}: fix target not in the manuscript: “{q[:80]}”")
    bad += credential_leaks(d)
    from pipeline.package_dedup import RENDERERS, check_no_repeat, check_sentences           # rule 6: duplication across reports is a bug (same check the build runs)
    lids = {r["id"] for r in lrows}
    bad += [f"repeat: {b}" for b in check_no_repeat(docs if single else {n: t for n, t in docs.items() if n in RENDERERS}, lids)]
    bad += [f"repeat: {b}" for b in check_sentences(docs, cross=not single)]                   # rule 7: self-repeat in a document; cross-document in --split output
    for f in F["all"]:
        if is_major(f):
            want = ("flow_feedback",) if home.get(f.id) == "flow_feedback" else ("expert_review", "major_issues")
            for n in want:
                t = docs.get("review") if single else docs.get(n)
                if t is not None and f.id not in t:
                    bad.append(f"{'review' if single else n}: major finding {f.id} is missing")
    for q in EDIT_MD.findall(docs.get("review" if single else "grammar_audit", "")):
        stats["edits_checked"] += 1
        if not ok(q):
            bad.append(f"grammar_audit: edit quote not in the manuscript: “{q[:80]}”")
    return bad, stats


def credential_leaks(d: Path) -> list[str]:
    """Rule 5: api_key / x-api-key in any text file of the package (not internal/, which holds logs) or in the text of any PDF.
    Reports file and line numbers only. A PDF is read with pdftotext; if that tool is missing the check says so instead of passing."""
    import shutil
    import subprocess
    bad = []
    for p in sorted(d.rglob("*")):
        if not p.is_file() or "internal" in p.relative_to(d).parts:
            continue
        rel = p.relative_to(d)
        if p.suffix.lower() in (".md", ".tex", ".txt", ".json", ".jsonl", ".tsv", ".csv", ".html"):
            text = p.read_text(errors="replace")
        elif p.suffix.lower() == ".pdf":
            if not shutil.which("pdftotext"):
                bad.append(f"credential check could not read {rel}: pdftotext is not installed")
                continue
            r = subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, timeout=120)
            text = r.stdout.decode("utf-8", "replace")
        else:
            continue
        bad += [f"{rel}: contains a credential name ({w}); remove the credential and rotate the key" for w in leaks(text)]
    return bad


def _cited_paper_quote(doc: str, q: str) -> bool:
    """Quotes of a cited paper (citation evidence) are followed by "— ref [N]" and were located in that paper by code."""
    return bool(re.search(re.escape(q[:60]) + r".{0,2000}?— ref \[", doc, re.S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    a = ap.parse_args()
    bad, stats = check(a.job)
    lines = ["# Package check", "", f"ids cited {stats['ids_cited']} · manuscript quotes checked {stats['quotes_checked']} · "
             f"fix targets checked {stats['fixes_checked']} · grammar edits checked {stats['edits_checked']}", ""] + ([f"- ✘ {b}" for b in bad] or ["All checks pass."])
    (a.job / "deliverables" / "internal").mkdir(parents=True, exist_ok=True)
    (a.job / "deliverables" / "internal" / "CHECK.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
