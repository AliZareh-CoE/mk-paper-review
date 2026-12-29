#!/usr/bin/env python3
"""Report building and the closing gate, used by pipeline/driver.py.

  python tools/mk_review_gate.py preflight            (input on stdin) choose the literature judge route
  python tools/mk_review_gate.py lit-claude           (input on stdin) run the wider literature search
  python tools/mk_review_gate.py final --package DIR  re-check a finished package
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import job_state      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SEATS = ["math", "physics", "methods", "prior_art", "editorial"]
DOCS = ["model_council_synthesis", "expert_review", "major_issues", "math_audit", "equation_corrections",
        "grammar_audit", "similar_papers", "journal_recommendation"]
KEYS = ["pdf", "latex", "main", "authors", "venue", "brief", "seats", "local_only", "math_runs", "allow_names", "slug", "papers", "bib", "literature", "guidelines"]
# model and vendor names the finished package must not contain (word-bounded, any case); allow_names in the input lifts single names
NAMES = ["claude", "sonnet", "opus", "haiku", "anthropic", "gpt", "chatgpt", "openai", "gemini", "gemma", "glm", "zhipu", "qwen",
         "llama", "mistral", "mixtral", "deepseek", "kimi", "moonshot", "grok", "copilot", "perplexity", "jev", "typesafe", "bard"]
# the reviewer's own strings (backends, tiers) -> neutral labels; manuscript quotes (lines with a quote mark) are never touched
SCRUB = [(r"Claude (?:Sonnet|Opus|Haiku)(?:,? (?:run \d|figure reader|supplement audit|prior-art reader))?", "review model"),
         (r"claude-(?:sonnet|opus)(?:-\w+)*", "review-model"), (r"Claude models?", "review models"),
         (r"Qwen ?3\.\d+(?:-\d+B)?(?:-FP8)?", "model family A"), (r"GLM-?5\.\d(?:-Flash)?", "model family B"),
         (r"Jev(?: \(Typesafe API\))?", "literature judge"), (r"\bQwen\b", "model family A"), (r"\bGLM\b", "model family B"),
         (r"\bAnthropic\b", "the model vendor"), (r"\bClaude\b", "the review model")]


# ------------------------------------------------------------------ input
def parse(text: str) -> dict:
    text = text.strip()
    parts = re.split(r"(?:^|\s)(%s)\s*[:=]\s*" % "|".join(KEYS), text, flags=re.I)
    kv = {parts[i].lower(): parts[i + 1].strip().strip("\"'") for i in range(1, len(parts) - 1, 2)}
    first = re.match(r"\S+\.pdf\b", parts[0].strip(), re.I)
    if "pdf" not in kv and first:
        kv["pdf"] = first.group(0)
    if not kv.get("pdf"):
        raise SystemExit("input needs the manuscript PDF path: 'pdf: /path/paper.pdf' (the path on the node that runs the branch)")
    seats = kv.get("seats", "local").lower()
    if seats not in ("local", "claude"):
        raise SystemExit("seats: must be local (default) or claude")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(kv["pdf"]).stem).strip("-.")[:40] or "manuscript"
    slug = kv.get("slug") or stem
    if not re.fullmatch(r"[A-Za-z0-9._-]+", slug):
        raise SystemExit("slug: letters, digits, . _ - only")
    authors = [a.strip() for a in re.split(r"[;,]", kv.get("authors", "")) if a.strip()]
    lit = kv.get("literature", "").lower()
    if lit not in ("", "waive", "require"):
        raise SystemExit("literature: must be 'waive' (skip the literature stage on purpose) or omitted")
    return {"papers": kv.get("papers", ""), "bib": kv.get("bib", ""), "literature": lit, "guidelines": kv.get("guidelines", ""),
            "pdf": kv["pdf"], "latex": kv.get("latex", ""), "main": kv.get("main", "main.tex"), "authors": authors, "venue": kv.get("venue", ""),
            "brief": kv.get("brief", ""), "seats": seats, "local_only": kv.get("local_only", "").lower() or None,
            "math_runs": int(kv.get("math_runs", 3)), "allow_names": [n.strip().lower() for n in kv.get("allow_names", "").split(",") if n.strip()],
            "slug": slug, "job": f"jobs/{slug}"}


def read_input() -> dict:
    return parse(sys.stdin.read())


def skipped(inp: dict, branch: str) -> bool:
    if inp["seats"] != branch:
        print(f"skipped: this run has seats: {inp['seats']}, this step is the {branch} branch")
        return True
    return False


def die(msg: str, code: int = 1):
    print(msg, file=sys.stderr)
    sys.exit(code)


def writer_prep(inp: dict):
    """Run the package build once without PDFs so that every prompt the Claude writer must answer is logged (deliverables/.writer_cache.prompts.jsonl)."""
    if skipped(inp, "claude"):
        return
    job = ROOT / inp["job"]
    from pipeline import package_claude as PC
    pr = job / "deliverables" / "internal" / ".writer_cache.prompts.jsonl"
    pr.parent.mkdir(parents=True, exist_ok=True)
    pr.write_text("")            # a log of misses, regenerated here; the answers live in .writer_cache.json
    PC.build(job, False, True)
    keys = {json.loads(l)["key"]: json.loads(l) for l in pr.read_text().splitlines() if l.strip()}
    cache = job_state._j(job / "deliverables" / "internal" / ".writer_cache.json") or {}
    todo = {k: v for k, v in keys.items() if k not in cache}
    ms = job / "council" / "model_summary.txt"
    if not (ms.exists() and ms.read_text().strip()):        # section 1 of the expert review: the Claude writer's summary of the manuscript
        from pipeline import council as C, deliverables as D
        src = C.source_text(job) or D.manuscript(job)[0]
        todo["model_summary"] = {"key": "model_summary", "file": "council/model_summary.txt", "max_tokens": 1500, "prompt":
                                 "Summarize this manuscript for the first section of a peer review, in 5-8 sentences: the problem, the approach, the analysis, and the main numerical "
                                 "results exactly as the authors state them. Plain prose, no markdown.\n\n" + src[:60000]}
    (job / "deliverables" / "internal" / ".writer_todo.json").write_text(json.dumps(list(todo.values()), ensure_ascii=False, indent=1))
    print(f"writer-prep: {len(todo)} prompts to answer in {job}/deliverables/internal/.writer_todo.json -> answers to {job}/deliverables/internal/.writer_answers.json as {{key: text}}")


def writer_collect(inp: dict):
    if skipped(inp, "claude"):
        return
    job = ROOT / inp["job"]
    d = job / "deliverables" / "internal"
    todo = job_state._j(d / ".writer_todo.json") or []
    ans = job_state._j(d / ".writer_answers.json")
    if todo and not isinstance(ans, dict):
        die(f"writer answers missing: {d}/.writer_answers.json", 1)
    cache = job_state._j(d / ".writer_cache.json") or {}
    miss = []
    for it in todo:
        a = (ans or {}).get(it["key"])
        if isinstance(a, str) and a.strip():
            if it.get("file"):
                (job / it["file"]).write_text(a.strip() + "\n")
            else:
                cache[it["key"]] = a
        else:
            miss.append(it["key"][:8])
    (d / ".writer_cache.json").write_text(json.dumps(cache, ensure_ascii=False))
    job_state.update(job, writer="ok" if not miss else "missing")
    if miss:
        die(f"writer answers missing for {len(miss)} of {len(todo)} prompts: {miss[:8]}", 1)
    print(f"writer-collect: {len(todo)} answers merged into the cache")


# ------------------------------------------------------------------ package
def scrub(text: str, corpus: str = "") -> str:
    """Operator's rule: no deliverable names a model or provider. The manuscript's and cited works' words (corpus) are kept."""
    from pipeline import neutral as N
    return N.neutral(text, corpus)


def _get(o, k, d=None):
    return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)


def ledger_rows(job: Path) -> list[dict]:
    from pipeline import deliverables as D
    from pipeline import ledger as L
    from pipeline import package as P
    fs = D.findings(job)
    live = [f for f in fs["all"] if f.status != "REJECTED"]
    # 20261222d (D2): a council group is major exactly when the audit says so (job_state.severity); other stages keep their own rule
    sev = lambda f: job_state.severity(f) if f.stage == "S3-council" else ("major" if D.is_major(f) else "minor")
    fs = {"major": [f for f in live if sev(f) == "major"], "minor": [f for f in live if sev(f) != "major"]}
    rows = []
    for sev, lst in (("major", fs["major"]), ("minor", fs["minor"])):
        for f in lst:
            quotes = L.quotes_of(f)
            row = {"id": f.id, "severity": sev, "status": f.status, "stage": f.stage, "kind": f.kind, "title": f.claim[:200],
                   "where": D.heading(f), "quotes": quotes}
            if why := L.quote_exempt(f, quotes):
                row["quote_exempt"] = why
            rows.append(row)
    return rows


def severity_note(job: Path, rows: list[dict]) -> str:
    """README paragraph: the one severity rule (job_state.severity) with the counts of the audit and of the ledger side by side."""
    ip = job / "council" / "issues.json"
    if not ip.exists():
        return "Severity: council severities not available for this job; the package severities are the ledger's."
    live = [g for g in json.loads(ip.read_text()) if g.get("status") != "REJECTED"]
    maj = [g for g in live if job_state.severity(g) == "major"]
    tags = {}
    for g in maj:
        tags[job_state.ruling_tag(g)] = tags.get(job_state.ruling_tag(g), 0) + 1
    n_council_major = sum(r["severity"] == "major" and r.get("stage") == "S3-council" for r in rows)
    return ("Severity rule. A council group is major when a seat rated it major and it is still live (needs the author); the second-model ruling is shown as a tag and does not change "
            f"the severity. {len(live)} live council groups, {len(maj)} major ("
            + ", ".join(f"{n} {k}" for k, n in sorted(tags.items())) + f"). Council groups rated major in the ledger: {n_council_major}. "
            "Ledger entries that are not council groups (citation readings, equation checks, code facts) keep their own rule (a NOT_FOUND citation verdict is never major).")


def readme_checks(job: Path) -> str:
    """Sentences about check scripts and verdicts as counts read from council/checks.json (nothing fixed), plus the literature sentence."""
    ck = job_state._j(job / "council" / "checks.json")
    items = list(ck.values()) if isinstance(ck, dict) else (ck or [])
    n = len(items)
    rep = sum(1 for v in items if isinstance(v, dict) and v.get("status") == "reproduced")
    return (f"{n} check scripts were run by code in a sandbox ({rep} reproduced the stated number). NOT_FOUND citation verdicts are never major. "
            + job_state.sentence("literature", job))


def package(inp: dict, branch: str):
    if skipped(inp, branch):
        return
    job = ROOT / inp["job"]
    from pipeline import deliverables as D, package as P, package_dedup as X
    if branch == "claude":
        from pipeline import package_claude as PC
        PC.install()
        report = PC.build(job, True, True)
    else:
        report = P.build(job, None, "sonnet", True, True)
    from pipeline import neutral as N
    corpus = N.job_corpus(job)
    clean = lambda s: scrub(s, corpus)
    d = job / "deliverables"
    pkg = job_state.next_package(job, inp["slug"], dt.date.today().isoformat())
    pdfd, src, chk = pkg / "1_deliverables_pdf", pkg / "2_sources_md_tex", pkg / "3_checks"
    for p in (pdfd, src, chk):
        p.mkdir(parents=True)
    docs = {}
    for n in DOCS:
        md = d / "2_sources_md_tex" / f"{n}.md"
        if md.exists():
            docs[n] = clean(md.read_text())
            if (job / "source_build").is_dir():          # a driver job with LaTeX source: built from it, or compiled to check the PDF
                how = "built from the uploaded LaTeX source" if (job_state._j(job / "RUN_STATE.json") or {}).get("built_pdf") \
                    else "the supplied PDF was reviewed; the LaTeX source was compiled to check it"
                docs[n] = docs[n].replace("no LaTeX source supplied", how).replace(
                    "found in your LaTeX source by code", "found in the manuscript text by code")
            (src / f"{n}.md").write_text(docs[n])
    for n in docs:
        if D.to_pdf(src / f"{n}.md", job) and (src / f"{n}.pdf").exists():
            shutil.move(str(src / f"{n}.pdf"), pdfd / f"{n}.pdf")
    titles = {n: P.TITLES.get(n, n) for n in docs}
    combined = clean(X.combine_single(job, docs, [n for n in DOCS if n in docs], titles))
    if job_state.literature(job) == "waived":          # D5/L8: the waiver is printed on the first page
        lines = combined.splitlines(keepends=True)
        k = next((i for i, l in enumerate(lines) if l.startswith("# ")), -1) + 1
        combined = "".join(lines[:k]) + "\n**" + job_state.LIT_SENTENCE["waived"] + "**\n" + "".join(lines[k:])
    p1 = job_state._j(job / "PAGE1.json")
    if p1:
        note = []      # which models ran stays in PAGE1.json, outside the package
        if p1["missing"]:
            note.append("**This report is incomplete. Missing:** " + "; ".join(p1["missing"]) + ".")
        lines = combined.splitlines(keepends=True)
        k = next((i for i, l in enumerate(lines) if l.startswith("# ")), -1) + 1
        if note:
            combined = "".join(lines[:k]) + "\n" + "\n\n".join(note) + "\n\n" + "".join(lines[k:])
        if p1["citations"]:
            combined += "\n\n## Citation verdicts\n\n" + "".join(f"- [{c['ref']}] {c['verdict']}: {c['why']}\n" for c in p1["citations"])
    auto = lambda s: s.replace("waived by the operator ('literature: waive')", "not run") if p1 else s   # no operator waived it in a driver run
    (src / "review.md").write_text(clean(auto(combined)))
    if D.to_pdf(src / "review.md", job) and (src / "review.pdf").exists():
        shutil.move(str(src / "review.pdf"), pkg / "review.pdf")
    rows = ledger_rows(job)
    (chk / "ledger.json").write_text(clean(json.dumps(rows, indent=1, ensure_ascii=False)))
    (chk / "pdf_build_report.json").write_text(clean(json.dumps(report, indent=1, default=str)))
    cj = job / "council/checks.json"
    (chk / "check_report.md").write_text(clean(f"# Check report\n\nEvery check script of the council, with its output (council/checks.json), and the passage code located for each quote "
                                               f"(council/issues.json).\n\n```json\n{cj.read_text() if cj.exists() else '[]'}\n```\n"))
    for tex in src.glob("*.tex"):
        tex.write_text(clean(tex.read_text()))
    n_maj = sum(r["severity"] == "major" for r in rows)
    (pkg / "README.md").write_text(
        f"# Review package: {inp['slug']}\n\nGenerated {dt.date.today().isoformat()} by the mk-paper-review pipeline. The manuscript was not edited.\n\n"
        "- `review.pdf`: all documents in one PDF, each issue printed once.\n"
        "- `1_deliverables_pdf/`: the eight documents as PDF: model council synthesis, expert review, major issues, mathematical audit, equation corrections, "
        "grammar audit, similar papers and prior art, journal recommendation.\n- `2_sources_md_tex/`: the same documents as Markdown and LaTeX.\n"
        "- `3_checks/`: the issue ledger, every check script with its output, and the PDF build report.\n\n"
        f"Start with the expert review and the major issues. {len(rows)} issues: {n_maj} major, {len(rows) - n_maj} minor. {readme_checks(job)}\n\n"
        + severity_note(job, rows) + "\n")
    (pkg / "README.md").write_text(auto((pkg / "README.md").read_text()))
    job_state.update(job, writer=job_state.writer_state(job))
    print(f"package written: {pkg}")
    final(inp, pkg)


# ------------------------------------------------------------------ final gate
def final(inp: dict | None, pkg: Path | None = None):
    if pkg is None:
        job = ROOT / inp["job"]
        pkg = job_state.newest_package(job)      # numeric suffix: -10 is newer than -9
        if pkg is None:
            die("no PACKAGE_* folder: the package step did not run", 1)
    bad = []
    for n in DOCS:
        p = pkg / "1_deliverables_pdf" / f"{n}.pdf"
        if not p.is_file() or p.stat().st_size < 2000 or p.read_bytes()[:5] != b"%PDF-":
            bad.append(f"PDF missing or broken: 1_deliverables_pdf/{n}.pdf")
        for e in ("md", "tex"):
            if not (pkg / "2_sources_md_tex" / f"{n}.{e}").is_file():
                bad.append(f"source missing: 2_sources_md_tex/{n}.{e}")
    rp = pkg / "review.pdf"
    if not rp.is_file() or rp.stat().st_size < 2000 or rp.read_bytes()[:5] != b"%PDF-":
        bad.append("PDF missing or broken: review.pdf")
    for need in ("README.md", "3_checks/ledger.json"):
        if not (pkg / need).is_file():
            bad.append(f"missing: {need}")
    lj = pkg / "3_checks/ledger.json"
    rows = json.loads(lj.read_text()) if lj.is_file() else []
    for r in rows:
        if not any((q.get("text") or "").strip() for q in r.get("quotes", [])) and not r.get("quote_exempt"):
            bad.append(f"issue {r.get('id')} has no quoted text")
        if r.get("severity") == "major" and re.search(r"NOT_FOUND", json.dumps(r)) and "CONTRADICTED" not in json.dumps(r):
            bad.append(f"issue {r.get('id')}: a NOT_FOUND verdict rated major")
    known = {r.get("id") for r in rows}
    lf = pkg.parent / "ledger/findings.jsonl"     # 2026-12-24: the documents list REJECTED issues by id; they are known, just not live
    if lf.is_file():
        known |= {x.get("id") for x in map(json.loads, lf.read_text().splitlines()) if x.get("status") == "REJECTED"}
    for md in (pkg / "2_sources_md_tex").glob("*.md"):
        for fid in set(re.findall(r"\bF-[0-9a-f]{8}\b", md.read_text(errors="replace"))) - known:
            bad.append(f"{md.name}: names issue {fid}, which is not in 3_checks/ledger.json")
    # 20261222d (D5/D6): consistency lint against the job state; the verdict is written to FINAL_GATE.json, which `status` reads
    job_dir = pkg.parent
    from tools import mk_review_lint as lint_mod
    lint = lint_mod.lint(pkg, job_dir) if (job_dir / "PIPELINE_INPUT.json").exists() or (job_dir / "council").exists() else []
    try:
        (pkg / "3_checks").mkdir(exist_ok=True)
        (pkg / "3_checks" / "consistency_lint.json").write_text(json.dumps({"problems": lint, "n": len(lint)}, indent=1))
    except OSError:
        pass
    named = " ".join((job_state._j(job_dir / "PAGE1.json") or {}).get("missing", []))
    if "writer model" in named:      # a driver run without the writer is published degraded, and page 1 says so
        lint = [p for p in lint if p["rule"] != "WRITER"]
    bad += [f"lint {p['rule']} {p['file']}:{p['line']} {p['text']}" for p in lint if not p["text"].startswith(("heading directly followed", "table header with no data row"))]   # cosmetic: recorded, not fatal
    from pipeline import neutral as N
    bad = N.scan_package(pkg, N.job_corpus(job_dir)) + bad
    write_final_gate(job_dir, pkg, bad)
    if bad:
        die(f"FINAL GATE FAILED for {pkg} ({len(bad)} problems):\n- " + "\n- ".join(bad[:60]), 1)
    if job_state.literature(job_dir) == "waived":
        print("WAIVER: " + job_state.LIT_SENTENCE["waived"])
    print(f"FINAL GATE PASSED: {pkg}: 8 PDFs + review.pdf, {len(rows)} issues all quoted")


def input_sha(job: Path) -> str:
    import hashlib
    p = job / "PIPELINE_INPUT.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def write_final_gate(job: Path, pkg: Path, problems: list[str]):
    """D6: the file `status` reads. pass only when the final gate found no problem for the package named in it."""
    (job / "FINAL_GATE.json").write_text(json.dumps({"pass": not problems, "package": pkg.name, "problems": problems[:60], "input_sha": input_sha(job),
                                                    "at": dt.datetime.now().isoformat(timespec="seconds")}, indent=1))


AFTER_LIT = {"seat-info", "collect-seats", "checks-claude", "build-claude", "writer-prep", "writer-collect", "audit", "package"}


def lit_claude(inp: dict):
    from pipeline import lit_stage
    job = ROOT / inp["job"]
    route = "waived" if inp["literature"] == "waive" else lit_stage.judge_route()
    judges = {} if route == "waived" else lit_stage.real_judges(job, ROOT)
    sys.exit(lit_stage.run_lit(job, inp, route, lit_stage.real_hub(job, inp, ROOT, sys.executable), judges,
                               stop_after=os.environ.get("MKPR_LIT_STOP_AFTER") or None))


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd = a[0]
    if cmd == "final" and "--package" in a:
        return final({"allow_names": []}, Path(a[a.index("--package") + 1]).resolve())
    if cmd not in ("preflight", "lit-claude"):
        die(f"unknown command {cmd}", 3)
    inp = read_input()
    job = ROOT / inp["job"]
    job.mkdir(parents=True, exist_ok=True)
    if cmd == "lit-claude":
        return lit_claude(inp)
    from pipeline import lit_stage
    route = "waived" if inp["literature"] == "waive" else lit_stage.judge_route()
    (job / "PIPELINE_INPUT.json").write_text(json.dumps(inp, indent=1))
    if route == "none":
        die("no literature judge: set TYPESAFE_API_KEY or MKPR_JUDGE_URL, or add 'literature: waive'", 3)
    print(f"literature route {route}")


if __name__ == "__main__":
    main()
