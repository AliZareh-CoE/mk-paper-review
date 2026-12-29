"""S5 deliverables package (the example's 8 documents), written locally from the ledger, the literature files and the
manuscript. Accuracy rules (K-37–K-40, project rules 2 and 4):
  - every issue in any document is a ledger finding (id shown); nothing is added by a writer model;
  - model-written prose (summary, strengths, language edits, equation-correction suggestions) may quote the manuscript
    only with passages that code finds in the manuscript text (`evidence.locate`); unlocated quotes are dropped;
  - a section the pipeline cannot assess says so instead of being filled.
Models: the local reasoning judge (Qwen3.8 on 127.0.0.1) only.

usage: python -m pipeline.deliverables <job_dir> --url http://127.0.0.1:8142/v1 --model sonnet [--no-llm] [--pdf]
       → <job_dir>/deliverables/{synthesis,expert_review,major_issues,math_audit,equation_corrections,
          similar_papers,language_audit,venue_recommendation}.md (+ .pdf)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from pipeline import job_state

from pipeline.ledger import load
from pipeline.literature.evidence import locate
from pipeline.report import BY, STAGE_TITLE, _finding, _loc, coverage
from pipeline.urlsafe import redact_text

DOCS = ["synthesis", "expert_review", "major_issues", "math_audit", "equation_corrections", "similar_papers",
        "language_audit", "venue_recommendation"]
NOTE = "*Generated locally by MK_paper_review. Every issue below is a ledger finding (id in brackets); quoted manuscript " \
       "text was located in the manuscript by code. This is a pre-submission aid, not a verdict.*"
NOTE_LANG = "*Generated locally by MK_paper_review. Language suggestions from two independent checkers: the local model " \
            "and a rule-based grammar checker (LanguageTool) — not ledger findings: accept or reject each. Every quoted " \
            "passage was found on its page by code.*"
# severity: confirmed facts that are production nits, not scientific issues
MINOR_KINDS = {"unembedded_fonts", "reference_never_cited", "type3_or_unembedded_fonts",
               # a search that did not find the passage is not evidence against the author (TS 38.213 cl. 7.4 was
               # there; the old NOT_SUPPORTED conflated "not found" with "contradicted" and made it the only major issue)
               "citation_not_found", "citation_not_supported"}


# ------------------------------------------------------------------ local model + located quotes
class Writer:
    """Local writer model with an answer cache (deliverables/.writer_cache.json): re-rendering a package after a
    ledger change needs no GPU — only prompts not seen before go to the model."""
    def __init__(self, url: str | None, model: str | None, cache: Path | None = None):
        self.url, self.model, self.cache_path = url, model, cache
        self.http = httpx.Client(timeout=900) if url else None
        self.cache = json.loads(cache.read_text()) if cache and cache.exists() else {}

    def ask(self, prompt: str, max_tokens: int = 3000, thinking: bool = False) -> str:
        import hashlib
        key = hashlib.sha256(f"{self.model}|{thinking}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if not self.http:
            return ""
        r = self.http.post(f"{self.url.rstrip('/')}/chat/completions", json={
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "user", "content": prompt}]})
        text = r.json()["choices"][0]["message"].get("content") or ""
        self.cache[key] = text
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False))
        return text

    def ask_json(self, prompt: str, max_tokens: int = 3000):
        m = re.search(r"[\[{].*[\]}]", self.ask(prompt, max_tokens), re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return None


def manuscript(job: Path) -> tuple[str, list[str]]:
    p = job / "manuscript" / "text_order_sanitized.txt"
    t = (p if p.exists() else job / "manuscript" / "text_order.txt").read_text(errors="replace")
    pages = t.split("\f")
    body = re.split(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", t)[0]
    return body, pages


def located(text: str, quote: str) -> dict | None:
    e = locate(text, quote)
    return e if e["found"] else None


# ------------------------------------------------------------------ shared pieces
def is_major(f) -> bool:
    """Confirmed scientific errors, and citation problems raised by every run that are not pointer citations."""
    if f.kind in MINOR_KINDS or f.location.get("pointer_name"):
        return False
    return f.status == "CONFIRMED" or (f.status == "NEEDS_AUTHOR" and
                                       len(f.location.get("runs") or []) == f.location.get("n_runs", 0) > 0)


def findings(job: Path):
    fs = load(job)
    return {"all": fs, "major": [f for f in fs if is_major(f)],
            "minor": [f for f in fs if f.status != "REJECTED" and not is_major(f)],
            "rejected": [f for f in fs if f.status == "REJECTED"]}


def heading(f) -> str:
    loc = _loc(f)
    return loc if loc != "—" else f.kind.replace("_", " ")


def one_line(f) -> str:
    return f"[{f.id}] {heading(f)} — {f.claim}"


def title_of(job: Path) -> str:
    from pipeline.literature.related import manuscript_head
    t, _ = manuscript_head(job / "manuscript")
    return t or job.name


# ------------------------------------------------------------------ documents
def synthesis(job, F, W) -> str:
    fs = F["all"]
    by = Counter((f.stage, f.status) for f in fs)
    agree = [f for f in fs if f.location.get("runs") and len(f.location["runs"]) == f.location.get("n_runs") and f.status != "REJECTED"]
    split = [f for f in fs if f.status == "NEEDS_AUTHOR" and (f.kind == "citation_unstable" or (f.location.get("runs") and len(f.location["runs"]) < f.location.get("n_runs", 0)))]
    single = [f for f in fs if f.location.get("runs") and len(f.location["runs"]) == 1 and f.location.get("n_runs", 1) > 1]
    L = [f"# Model council synthesis — {title_of(job)}", "", NOTE, "", "*Checked:* " + " · ".join(coverage(job)), "",
         "## 1. Where the independent runs agree", ""]
    L += [f"- {one_line(f)}" for f in agree] or ["- (no finding was raised by every run)"]
    L += ["", "## 2. Where they disagree (the author decides from the evidence; no vote)", ""]
    L += [f"- {one_line(f)}" for f in split] or ["- (none)"]
    L += ["", "## 3. Raised by a single run only", ""] + ([f"- {one_line(f)}" for f in single] or ["- (none)"])
    L += ["", "## 4. Overview by area", "", "| Area | Confirmed | For the author | Rejected by verification |", "|---|---|---|---|"]
    for st, name in STAGE_TITLE.items():
        if any(k[0] == st for k in by):
            L.append(f"| {name} | {by[(st, 'CONFIRMED')]} | {by[(st, 'NEEDS_AUTHOR')] + by[(st, 'CANDIDATE')]} | {by[(st, 'REJECTED')]} |")
    L += ["", "## 5. Adjudication", "",
          "Equation findings were adjudicated by a vision model re-reading the printed equation on the page image; "
          "citation findings by located quotes from the cited paper. Findings rejected by verification are listed in "
          "the math audit, not here."]
    return "\n".join(L) + "\n"


def expert_review(job, F, W) -> str:
    body, pages = manuscript(job)
    head = "\n".join(pages[:2])[:9000]
    tail = "\n".join(pages[-6:])[:7000]
    sj = W.ask_json(
        "You are writing the summary part of a peer review. From the manuscript excerpts below, return JSON "
        '{"summary": "<4-6 sentences: problem, method, main results, as the authors state them>", '
        '"strengths": [{"point": "<one sentence>", "quote": "<a sentence copied exactly from the excerpts that shows it>"}]} '
        "with 3-5 strengths. Copy quotes character for character.\n\nBEGINNING:\n" + head + "\n\nEND:\n" + tail, 2500) or {}
    strengths = [s for s in sj.get("strengths") or [] if isinstance(s, dict) and located(body, s.get("quote", ""))]
    L = [f"# Expert peer review — {title_of(job)}", "", NOTE, "", "## 1. Summary of the paper", "",
         sj.get("summary") or job_state.sentence("writer"), "",
         "## 2. Assessment against the literature", ""]
    cc = job / "literature" / "citation_checks.json"
    if cc.exists():
        chk = json.loads(cc.read_text())
        L.append(f"{len(chk)} citation uses were checked; {sum(c['evidence'] == 'fulltext' for c in chk)} against the cited paper's full "
                 f"text. Citation problems are listed under the issues below. A full novelty assessment against prior art "
                 f"is not automated in this version (see similar_papers).")
    L += ["", "## 3. Strengths", ""]
    for s in strengths:
        L += [f"- {s['point']}  ", f"  > “{located(body, s['quote'])['source_span']}”"]
    if not strengths:
        L.append("- (no strength with a quote located in the manuscript)")
    L += ["", "## 4. Major issues (confirmed, or raised by every run)", ""]
    for i, f in enumerate(F["major"], 1):
        L += [f"### Issue {i} — {heading(f)}", ""] + _finding(f)[2:]
    if not F["major"]:
        L.append("None.")
    L += ["", "## 5. Minor issues and items to check", ""] + [f"- {one_line(f)}" for f in F["minor"]] + (["- None."] if not F["minor"] else [])
    L += ["", "## 6. Questions to the authors", ""] + [f"{i}. Please address [{f.id}]: {f.claim}" for i, f in enumerate(F["major"] + F["minor"], 1)]
    return "\n".join(L) + "\n"


def major_issues(job, F, W) -> str:
    L = [f"# Major issues — {title_of(job)}", "", NOTE, ""]
    for i, f in enumerate(F["major"], 1):
        L += [f"## Issue {i} — {heading(f)}", ""] + _finding(f)[2:]
    return "\n".join(L + (["No confirmed issue and no issue raised by every run."] if not F["major"] else [])) + "\n"


def math_audit(job, F, W) -> str:
    eqs = json.loads((job / "manuscript" / "equations.json").read_text())
    math = [f for f in F["all"] if f.stage == "S3-math"]
    L = [f"# Mathematical audit — {title_of(job)}", "", NOTE, "", "## 0. Verdict", ""]
    if not eqs:
        L.append("The manuscript has no numbered equations; the math seat was not run. In-text formulas are not audited in this version.")
        return "\n".join(L) + "\n"
    c = Counter(f.status for f in math)
    L += [f"{len(eqs)} numbered equations; {c['CONFIRMED']} confirmed errors, {c['NEEDS_AUTHOR']} to check, "
          f"{c['REJECTED']} flags rejected by the page-image verifier.", "", "## 1. Equation by equation", "",
          "| Eq. | Findings | Status |", "|---|---|---|"]
    for e in eqs:
        n = str(e["number"]); fs = [f for f in math if f.location.get("equation") == n]
        L.append(f"| ({n}) | {len(fs) or '—'} | {', '.join(sorted({f.status for f in fs})) or 'no flag'} |")
    L += ["", "## 2. Findings", ""]
    for f in sorted(math, key=lambda f: (int(re.match(r'\d+', f.location['equation']).group()) if re.match(r'\d+', f.location.get('equation', '')) else 0)):
        L += _finding(f) if f.status != "REJECTED" else [f"### {f.id} · {_loc(f)} — rejected by verification", "", f.claim, ""] + \
             [f"- {e['text']}" for e in f.evidence if e["type"] == "crop"] + [""]
    return "\n".join(L) + "\n"


def equation_corrections(job, F, W) -> str:
    src = job / "manuscript" / "latex_eqs.json"
    eqs = json.loads(src.read_text()) if src.exists() else {}
    conf = [f for f in F["all"] if f.stage == "S3-math" and f.status == "CONFIRMED"]
    L = [f"# Equation corrections (suggested) — {title_of(job)}", "", NOTE, "",
         "Suggested corrections are written by the local model for each **confirmed** error. They are proposals: check "
         "each against your derivation before adopting it.", ""]
    for f in conf:
        n = f.location["equation"]; tex = eqs.get(n)
        L += [f"## Eq. ({n}) — [{f.id}]", "", f"**Problem:** {f.claim}", ""]
        if tex and (W.http or W.cache):
            out = W.ask_json("An equation in a paper has this confirmed error:\n" + f.claim + "\n\nCurrent LaTeX:\n" + tex +
                             '\n\nReturn JSON {"corrected_latex": "...", "change": "<one sentence>"} — change only what the error requires.', 1500)
            if out and out.get("corrected_latex"):
                L += ["Current:", "", "```latex", tex, "```", "", "Suggested:", "", "```latex", out["corrected_latex"], "```", "",
                      f"*Change:* {out.get('change', '')}", ""]
                continue
        L += ["The correction needs the LaTeX source, which this job does not have." if job_state.source_kind(job) == "pdf-only" else job_state.sentence("writer"), ""]
    return "\n".join(L + (["No confirmed equation errors."] if not conf else [])) + "\n"


def cited_cells(e: dict) -> tuple[str, str, str]:
    """Title, year and venue cells of one cited work. A resolved entry shows its record; an unresolved one shows the raw reference string
    as printed in the manuscript and a visible marker in the other cells, never a blank (A4)."""
    raw = " ".join((e.get("reference") or "").split())
    title = (e.get("title") or raw[:300] or "(empty reference)").replace("|", "/")
    mark = "— (unresolved)" if not e.get("resolved") else "— (not recorded)"
    year = str(e.get("year") or mark)
    venue = (e.get("venue") or "").replace("|", "/")[:40] or mark
    return title, year, venue


def similar_papers(job, F, W) -> str:
    man = job / "literature" / "library" / "manifest.jsonl"
    lib = [json.loads(l) for l in man.read_text().splitlines()] if man.exists() else []
    cc = job / "literature" / "citation_checks.json"
    chk = json.loads(cc.read_text()) if cc.exists() else []
    per = {}
    for c in chk:
        per.setdefault(c["rid"], Counter())[c["verdict"]] += 1
    L = [f"# Similar papers and cited works — {title_of(job)}", "", NOTE, "", "## (a) Cited works", "",
         "| Ref | Title | Year | Venue | Full text | Retracted | Citation checks |", "|---|---|---|---|---|---|---|"]
    for e in lib:
        v = ", ".join(f"{k} {n}" for k, n in sorted(per.get(e["rid"], {}).items()))
        title, year, venue = cited_cells(e)
        L.append(f"| [{e['rid']}] | {title} | {year} | {venue} | {'yes' if e.get('text') else 'no'} | "
                 f"{'**YES**' if e.get('is_retracted') else 'no'} | {v} |")
    sc = job / "literature" / "screened.jsonl"
    L += ["", "## (b) Possibly missing prior work (search lane)", ""]
    if sc.exists():
        rows = [json.loads(l) for l in sc.read_text().splitlines()]
        # a ranking, not verdicts: the binary "include" keeps few, but the
        # screening score ranks them well
        top = sorted([r for r in rows if r.get("p_include") is not None and not r.get("already_cited")],
                     key=lambda r: -r["p_include"])[:40]
        L += ["The 40 uncited works ranked closest to the manuscript by the local screening model (out of "
              f"{sum(r.get('p_include') is not None for r in rows)} screened). A ranking for you to read, not a verdict: "
              "in validation the paper's own references ranked ~7× above chance in the top 100.", "",
              "| # | Work | Year | Venue | Score |", "|---|---|---|---|---|"]
        L += [f"| {i} | {r['title'].replace('|', '/')} | {r.get('year') or ''} | {(r.get('venue') or '').replace('|', '/')[:40]} | "
              f"{r['p_include']:.3f} |" for i, r in enumerate(top, 1)] or ["(nothing screened)"]
    else:
        L.append("The search lane did not run: approve `literature/search_protocol.json` (its queries leave the machine) and rerun.")
    L += ["", "## (c) Novelty claims", "", "Not assessed automatically in this version."]
    return "\n".join(L) + "\n"


OFF_LANE = re.compile(r"\bcit(e|es|ed|ation|ations)\b|\breference|\bclaim|\bevidence\b|\bauthors? (should|must)", re.I)


def grammar_section(job, model_edits: list[tuple[int, dict]]) -> tuple[list[str], set[int]]:
    """LanguageTool flags (pipeline/grammar.py) → markdown lines; returns also the indices of model edits the rule-based
    checker confirms (same page, flagged words inside the model's quote)."""
    p = job / "grammar.json"
    if not p.exists():
        return ["## Grammar checker (LanguageTool)", "", "Not run for this review.", ""], set()
    flat = lambda q: re.sub(r"\s+", " ", q).strip()
    both, own = set(), []
    for g in json.loads(p.read_text()):
        hit = [k for k, (pg, x) in enumerate(model_edits) if pg == g["page"] and flat(g["flagged"]) in flat(x["quote"])]
        both.update(hit)
        if not hit:
            own.append(g)
    L = ["## Grammar checker (LanguageTool, rule-based)", "",
         f"{len(own)} further flags from the rule-based checker (not raised by the model above). Each quote is copied from "
         "the page; the fix replaces the flagged words.", ""]
    for g in own:
        q = flat(g["quote"])
        fixed = q.replace(flat(g["flagged"]), g["fix"][0], 1) if g["fix"] else q
        L.append(f"- “{q}” → “{fixed}” — p. {g['page']}: {g['message']}")
    return L + [""], both


def language_audit(job, F, W) -> str:
    body, pages = manuscript(job)
    L = [f"# Language, style and typesetting audit — {title_of(job)}", "", NOTE_LANG, ""]
    if not W.http and not W.cache:   # cached answers are enough to re-render without the model
        return "\n".join(L + [job_state.sentence("writer"), ""]
                         + grammar_section(job, [])[0]) + "\n"
    stop = next((i for i, p in enumerate(pages) if re.search(r"\n\s*(References|REFERENCES)\s*\n", p)), len(pages))
    def page_issues(i):
        if len(pages[i].strip()) < 200:     # blank or near-empty page: nothing to copy-edit, no model call
            return i, []
        out = W.ask_json(
            "Copy-edit this page of a scientific manuscript (extracted PDF text; ignore broken hyphenation, line breaks, "
            "table cells and equation fragments from extraction). Report only clear grammar, spelling, punctuation or "
            "wording errors that a copy editor would fix. Do NOT comment on citations, references, claims, content or "
            "style preferences; correct English stays as it is. "
            'Return a JSON list: [{"quote": "<exact words copied from the page, 4-25 words>", "problem": "<at most 12 words>", '
            '"fix": "<rewritten words>"}], at most 8 items, [] if the page is clean.\n\nPAGE:\n' + pages[i][:7000], 3000)
        keep = [x for x in out or [] if isinstance(x, dict) and located(pages[i], x.get("quote", ""))
                and not OFF_LANE.search(x.get("problem", "") + " " + x.get("fix", ""))
                and x.get("fix", "").strip() and x.get("fix", "").strip() != x.get("quote", "").strip()]
        flat = lambda q: re.sub(r"[^a-z0-9]", "", q.lower())
        keep = [x for k, x in enumerate(keep)   # overlapping quotes of one problem: keep the longest
                if not any(k != j and flat(x["quote"]) in flat(y["quote"]) and (flat(x["quote"]) != flat(y["quote"]) or j < k)
                           for j, y in enumerate(keep))]
        return i, keep
    with ThreadPoolExecutor(8) as ex:
        res = sorted(ex.map(page_issues, range(min(stop + 1, len(pages)))))
    n = sum(len(x) for _, x in res)
    edits = [(i + 1, x) for i, items in res for x in items]
    gram, both = grammar_section(job, edits)
    L += [f"{n} edits whose quoted text was found on the page by code (model suggestions that quoted text not on the "
          f"page were dropped); {len(both)} of them also flagged by the rule-based grammar checker (✔).", ""]
    k = 0
    for i, items in res:
        if items:
            L += [f"## Page {i + 1}", ""]
            for x in items:
                L.append(f"- “{x['quote']}” → “{x.get('fix', '')}” — {x.get('problem', '')}" + (" ✔" if k in both else ""))
                k += 1
            L.append("")
    return "\n".join(L + gram) + "\n"


def venue_recommendation(job, F, W) -> str:
    man = job / "literature" / "library" / "manifest.jsonl"
    lib = [json.loads(l) for l in man.read_text().splitlines()] if man.exists() else []
    venues = Counter((e.get("venue") or "").strip() for e in lib if e.get("venue"))
    L = [f"# Venue recommendation — {title_of(job)}", "", NOTE, "",
         "## 1. Where the work this manuscript builds on was published", "", "| Venue | Cited works |", "|---|---|"]
    L += [f"| {v.replace('|', '/')} | {n} |" for v, n in venues.most_common(15)]
    L += ["", "## 2. Recommendation", "",
          "Venues that publish the cited work are natural candidates. Page limits, scope statements and deadlines are not "
          "checked automatically in this version: verify them on each venue's author guidelines before submitting."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ PDF (Markdown subset → LaTeX → tectonic)
# The presentation layer lives in pipeline/pdf_render.py (template, tables, issues table, colours); pipeline/pdf_qc.py checks it.
def md_to_tex(md: str, job: Path | None = None) -> str:
    from pipeline.pdf_render import render_tex
    return render_tex(md, job)


def to_pdf(md_path: Path, job: Path | None = None) -> bool:
    from pipeline.pdf_render import render
    res = render(md_path, job, qc_dir=md_path.parent.parent / "internal" / "qc" if md_path.parent.name == "2_sources_md_tex" else None)
    return res.get("returncode") == 0 and md_path.with_suffix(".pdf").exists()


def build(job: Path, url: str | None = None, model: str | None = None, pdf: bool = False) -> dict:
    d = job / "deliverables"; d.mkdir(exist_ok=True)
    W = Writer(url, model, d / ".writer_cache.json")
    F = findings(job)
    out = {}
    for name in DOCS:
        p = d / f"{name}.md"
        p.write_text(redact_text(globals()[name](job, F, W)))     # A1: no credential ever reaches a deliverable
        out[name] = {"md": str(p), "pdf": to_pdf(p) if pdf else None}
    (d / "INDEX.md").write_text("# Review package\n\n" + "\n".join(f"- [{n}]({n}.md)" for n in ["review"] + DOCS) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path); ap.add_argument("--url"); ap.add_argument("--model", default="sonnet")
    ap.add_argument("--no-llm", action="store_true"); ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="only (re)build the PDFs of the existing .md files")
    a = ap.parse_args()
    if a.render_only:
        d = a.job / "deliverables"
        res = {p.stem: to_pdf(p) for p in sorted(d.glob("*.md")) if p.stem != "INDEX"}
        print(json.dumps(res, indent=1)); return
    res = build(a.job, None if a.no_llm else a.url, a.model, a.pdf)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
