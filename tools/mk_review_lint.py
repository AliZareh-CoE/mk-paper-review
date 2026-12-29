#!/usr/bin/env python3
"""Consistency lint of a finished review package against the job's state (Step 5, D5). Rule ids L1..L9 plus LIT.

  python tools/mk_review_lint.py <package_dir> <job_dir>     exit 0 = clean, 1 = problems (printed as 'Lx file:line text')
Writes <package>/3_checks/consistency_lint.json when the folder is writable. Used by `mk_review_gate.py final`."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import job_state as S      # noqa: E402

DOCS = ["model_council_synthesis", "expert_review", "major_issues", "math_audit", "equation_corrections",
        "grammar_audit", "similar_papers", "journal_recommendation"]
PLACEHOLDER = re.compile(r"\((?:[^()\n]{0,60})(?:not generated|summary not available)(?:[^()\n]{0,100})\)", re.I)
LOCAL_WRITER = re.compile(r"local writer|local models only|no local writer model", re.I)
LIT_CLAIM = re.compile(r"real literature judge|plus the real|plus the literature judge|literature judge for the literature stage", re.I)
NOT_RUN = re.compile(r"literature stage not run", re.I)
FOREIGN = ["NeuroGate", "Communications Biology"]


def _j(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _lines(p: Path):
    return p.read_text(errors="replace").splitlines() if p.exists() else []


def _is_quote(line: str) -> bool:
    return "“" in line or line.lstrip().startswith(">")


def action_rows(md: Path) -> tuple[int, int]:
    """(total rows, rows marked major) of the 'Prioritized action list' table."""
    L = _lines(md)
    start = next((i for i, l in enumerate(L) if re.match(r"#+\s*\d*\.?\s*Prioritized action list", l)), None)
    if start is None:
        return 0, 0
    rows, hdr = [], None
    for l in L[start + 1:]:
        if l.startswith("#"):
            break
        if l.startswith("|"):
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            if hdr is None:
                hdr = [c.lower() for c in cells]
            elif not set("".join(cells)) <= set("-: "):
                rows.append(cells)
    si = hdr.index("severity") if hdr and "severity" in hdr else None
    return len(rows), sum(1 for r in rows if si is not None and r[si].lower() == "major") if si is not None else len(rows)


def lint(pkg: Path, job: Path) -> list[dict]:
    pkg, job = Path(pkg), Path(job)
    P: list[dict] = []

    def add(rule, file, line, text):
        P.append({"rule": rule, "file": str(file), "line": line, "text": text[:160]})

    st = S.load(job)
    lit = st["literature"]
    inp = S.parse_input_flags(job)["input"]
    claude = str(inp.get("seats", "claude")).lower() == "claude"
    srcs = {n: pkg / "2_sources_md_tex" / f"{n}.md" for n in DOCS}
    texts = {**srcs, "review": pkg / "2_sources_md_tex" / "review.md", "README": pkg / "README.md"}
    # L1 forbidden phrases against state
    for n, p in texts.items():
        for i, l in enumerate(_lines(p), 1):
            if _is_quote(l):
                continue
            if lit not in ("ran", "partial") and LIT_CLAIM.search(l):
                add("L1", p.relative_to(pkg), i, "claims a literature judge although literature state is " + lit + ": " + l.strip())
            if lit == "ran" and NOT_RUN.search(l):
                add("L1", p.relative_to(pkg), i, "says the literature stage did not run although it ran: " + l.strip())
            if claude and LOCAL_WRITER.search(l):
                add("L1", p.relative_to(pkg), i, "local-writer wording in the Claude branch: " + l.strip())
            if PLACEHOLDER.search(l):
                add("L1", p.relative_to(pkg), i, "placeholder '(... not generated ...)': " + l.strip())
    # L2 empty tables, heading followed by heading
    for n, p in srcs.items():
        L = _lines(p)
        for i, l in enumerate(L):
            if l.startswith("|") and i + 1 < len(L) and re.match(r"\|[\s:|-]+\|?\s*$", L[i + 1]) and not (i > 0 and L[i - 1].startswith("|")):
                if not (i + 2 < len(L) and L[i + 2].startswith("|")):
                    add("L2", p.relative_to(pkg), i + 1, "table header with no data row: " + l.strip())
            if re.match(r"#{1,6}\s", l):
                nxt = next((x for x in L[i + 1:] if x.strip()), "")
                if re.match(r"#{1,6}\s", nxt) and not l.startswith("# ") and len(re.match(r"#+", nxt).group(0)) <= len(re.match(r"#+", l).group(0)):
                    add("L2", p.relative_to(pkg), i + 1, "heading directly followed by a heading: " + l.strip())
    # L3 severity
    rows = _j(pkg / "3_checks" / "ledger.json") or []
    issues = _j(job / "council" / "issues.json") or []
    live_major = sum(S.severity(g) == "major" for g in issues if g.get("status") != "REJECTED")
    led_major = sum(r.get("severity") == "major" for r in rows)
    led_council_major = sum(r.get("severity") == "major" and r.get("stage") == "S3-council" for r in rows)
    if issues and led_council_major != live_major:
        add("L3", "3_checks/ledger.json", 0, f"ledger has {led_council_major} major council issues, council/issues.json has {live_major} live major")
    m = re.search(r"(\d+) issues: (\d+) major", "\n".join(_lines(pkg / "README.md")))
    if m and int(m.group(2)) != led_major:
        add("L3", "README.md", 0, f"README says {m.group(2)} major, ledger has {led_major}")
    if not m:
        add("L3", "README.md", 0, "README has no 'N issues: M major' line")
    n_all, n_maj = action_rows(srcs["expert_review"])
    if n_all == 0 and rows:
        add("L3", "2_sources_md_tex/expert_review.md", 0, "the prioritized action list has no rows")
    elif n_maj != led_major:
        add("L3", "2_sources_md_tex/expert_review.md", 0, f"action list has {n_maj} major rows, ledger has {led_major}")
    mi = sum(1 for l in _lines(srcs["major_issues"]) if re.match(r"##\s+Issue \d+", l))
    if mi != led_major:
        add("L3", "2_sources_md_tex/major_issues.md", 0, f"major_issues has {mi} issues, ledger has {led_major}")
    # L4 counts across documents: every document that states 'N issues' / 'N major' agrees with README
    if m:
        for n in ("review",):
            for i, l in enumerate(_lines(texts[n]), 1):
                mm = re.search(r"(\d+) issues: (\d+) major", l)
                if mm and (mm.group(1), mm.group(2)) != (m.group(1), m.group(2)):
                    add("L4", f"2_sources_md_tex/{n}.md", i, f"counts {mm.group(0)} differ from README {m.group(0)}")
    # L5 venue
    jr = "\n".join(_lines(srcs["journal_recommendation"]))
    for v in st["venue_targets"]:
        if v.lower() not in jr.lower():
            add("L5", "2_sources_md_tex/journal_recommendation.md", 0, f"target journal '{v}' is not named")
        elif not re.search(re.escape(v) + r"[^\n]*(fit|verdict|suit|did not answer)|(fit|verdict|did not answer)[^\n]*" + re.escape(v), jr, re.I) and "seat did not answer" not in jr:
            add("L5", "2_sources_md_tex/journal_recommendation.md", 0, f"target journal '{v}' has no verdict and no 'seat did not answer' line")
    # L6 foreign text
    own = " ".join(_lines(job / "BRIEF.md")) + json.dumps(_j(job / "manuscript" / "intake.json") or {})
    for n, p in texts.items():
        for i, l in enumerate(_lines(p), 1):
            for w in FOREIGN:
                if w.lower() in l.lower() and w.lower() not in own.lower() and not _is_quote(l):
                    add("L6", p.relative_to(pkg), i, f"text from another job: '{w}'")
    # L7 sections present and non-empty
    for n, need in S.SECTIONS.items():
        L = _lines(srcs[n])
        heads = [(i, l) for i, l in enumerate(L) if l.startswith("#")]
        for h in need:
            hit = next(((i, l) for i, l in heads if h in l.lower()), None)
            if not hit:
                add("L7", f"2_sources_md_tex/{n}.md", 0, f"missing section '{h}'")
            else:
                i = hit[0]
                body = [x for x in L[i + 1:] if x.strip()]
                nxt = next((k for k, x in enumerate(L[i + 1:]) if x.startswith("#")), None)
                if nxt is not None and not any(x.strip() for x in L[i + 1:i + 1 + nxt]):
                    add("L7", f"2_sources_md_tex/{n}.md", i + 1, f"section '{h}' is empty")
                elif not body:
                    add("L7", f"2_sources_md_tex/{n}.md", i + 1, f"section '{h}' is empty")
    # L8 waiver sentence
    if st["waived"]:
        w = S.LIT_SENTENCE["waived"]
        if w not in "\n".join(_lines(pkg / "README.md")):
            add("L8", "README.md", 0, "literature waiver sentence missing from the README")
        if w not in "\n".join(_lines(texts["review"]))[:6000]:
            add("L8", "2_sources_md_tex/review.md", 0, "literature waiver sentence not on the first page of review")
    # L9 newest package, build report matches the sources
    newest = S.newest_package(job)
    if newest and newest.resolve() != pkg.resolve():
        add("L9", pkg.name, 0, f"not the newest package ({newest.name})")
    rep = _j(pkg / "3_checks" / "pdf_build_report.json")
    if isinstance(rep, dict) and isinstance(rep.get("sources_sha256"), dict):
        for n, h in rep["sources_sha256"].items():
            f = pkg / "2_sources_md_tex" / f"{n}.md"
            if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() != h:
                add("L9", f"2_sources_md_tex/{n}.md", 0, "does not match the sha256 in pdf_build_report.json")
    # LIT: literature mandatory unless waived
    if lit not in ("ran", "waived"):
        add("LIT", "STATE.json", 0, f"literature state is '{lit}' and the input has no 'literature: waive'")
    if st["writer"] != "ok":
        add("WRITER", "deliverables/internal/.writer_cache.prompts.jsonl", 0, "writer prompts without an answer in the cache: the writer step did not run")
    return P


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2:
        print(__doc__)
        return 3
    pkg, job = Path(a[0]), Path(a[1])
    P = lint(pkg, job)
    try:
        (pkg / "3_checks").mkdir(exist_ok=True)
        (pkg / "3_checks" / "consistency_lint.json").write_text(json.dumps({"problems": P, "n": len(P)}, indent=1))
    except OSError:
        pass
    for p in P:
        print(f"{p['rule']} {p['file']}:{p['line']} {p['text']}")
    print(f"consistency lint: {'CLEAN' if not P else str(len(P)) + ' problem(s)'} for {pkg.name}")
    return 1 if P else 0


if __name__ == "__main__":
    sys.exit(main())
