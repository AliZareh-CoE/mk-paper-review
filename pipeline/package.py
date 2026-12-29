"""S5 review package in the example's shape: eight documents, the expert
review in eleven sections, PDFs in 1_deliverables_pdf/, Markdown + LaTeX in 2_sources_md_tex/, a README.

Accuracy rules (unchanged from deliverables.py, K-37–K-40):
  - every issue is a ledger finding (council issue groups, math, citations, lints) — nothing is added by the writer;
  - every manuscript quote shown was located by code (in the LaTeX source or the PDF text); fixes are shown as
    Current → Proposed only when "Current" was located;
  - the status of each issue (upheld by the second model / one model only / computed by code) is printed with it;
  - a section the pipeline cannot fill says so.

usage: python -m pipeline.package <job> [--url http://127.0.0.1:8142/v1 --model sonnet] [--pdf]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from pipeline import job_state
from pipeline import council as C
from pipeline import deliverables as D
from pipeline import urlsafe as U
from pipeline import venue_recommend as VR
from pipeline.venue_recommend import brief_target

DOCS = ["model_council_synthesis", "expert_review", "major_issues", "flow_feedback", "math_audit", "equation_corrections",
        "similar_papers", "grammar_audit", "journal_recommendation"]
# Reading order of the single review.pdf (sweep-mk12): synthesis -> major issues -> flow -> math/equations -> citations & similar papers -> grammar -> venue.
# expert_review (summary of the paper, strengths, science/design minor issues, verdict) is an overview and follows the synthesis.
SINGLE_ORDER = ["model_council_synthesis", "expert_review", "major_issues", "flow_feedback", "math_audit", "equation_corrections",
                "similar_papers", "grammar_audit", "journal_recommendation"]
TITLES = {"model_council_synthesis": "Model council synthesis", "expert_review": "Expert peer review",
          "major_issues": "Major issues", "flow_feedback": "Flow and paragraph feedback", "math_audit": "Mathematical audit", "equation_corrections": "Equation corrections",
          "similar_papers": "Similar papers and prior art", "grammar_audit": "Grammar, style and typesetting audit",
          "journal_recommendation": "Venue recommendation"}
SEAT_NAME = {"math": "mathematical rigor", "physics": "physical realism and standards", "methods": "simulation and "
             "statistical methodology", "prior_art": "prior art and references", "editorial": "editorial quality and venue",
             "flow": "flow and paragraph structure"}
MODEL_NAME = {"qwen": "model family A", "glm": "model family B", "code": "code (venue lint)"}
NOTE = ("*Generated on this machine by MK_paper_review (local models only). Each issue shows who raised it and what "
        "checked it: **upheld** = a second model family re-read the manuscript and agreed; **one model** = not confirmed "
        "by anyone else; **computed** = code re-ran the seat's own calculation. Quoted manuscript text was found in the "
        "manuscript by code. You decide.*")


# ------------------------------------------------------------------ inputs
def brief_fields(job: Path) -> dict:
    t = C.brief(job)
    f = {}
    tg = brief_target(t)         # A3: one shared reader (**Format/target:**, Target venue:, Target:); the UI writes 'Target venue: ...'
    if tg:
        f["target"] = tg
    m = re.search(r"(\d+)\s*pp?\b|(\d+)-page limit|page limit[^\d]{0,20}(\d+)", t)
    if m:
        f["page_limit"] = int(next(g for g in m.groups() if g))
    m = re.search(r"\b(IEEE [A-Z][A-Za-z]+ \d{4}|ICC \d{4}|GLOBECOM \d{4}|[A-Z]{3,} \d{4})\b", t)
    if m:
        f["venue"] = m.group(1)
    return f


def txt(job: Path, text) -> str:
    """Model prose for a reader: \\(…\\) → $…$, then LaTeX rendered as in council.show (unchanged when plain)."""
    t = re.sub(r"\\\((.+?)\\\)", r"$\1$", str(text or ""), flags=re.S)
    return C.show(job, t)


def council_findings(F) -> list:
    return [f for f in F["all"] if f.stage == "S3-council"]


def members(f) -> list[dict]:
    return f.location.get("council") or []


def is_major(f) -> bool:
    if f.stage == "S3-council":
        return f.status == "NEEDS_AUTHOR" and f.location.get("severity") == "major"
    return D.is_major(f)


def tag(f) -> str:
    """Who raised it and what checked it, in words."""
    ms = members(f)
    if not ms:
        return {"CONFIRMED": "confirmed", "NEEDS_AUTHOR": "for you to check", "CANDIDATE": "one check only"}.get(f.status, f.status)
    raised = ", ".join(sorted({f"{SEAT_NAME[m['seat']]} ({MODEL_NAME[m['backend']]})" for m in ms}))
    ad = [m["adjudication"] for m in ms if m.get("adjudication")]
    comp = [m["check_result"]["status"] for m in ms if m.get("check_result")]
    bits = [f"raised by {raised}"]
    if any(a["verdict"] in ("VALID", "PARTLY") and not a.get("same_family") for a in ad):
        bits.append("**upheld** by the other model family")
    elif any(a["verdict"] in ("VALID", "PARTLY") for a in ad):
        bits.append("upheld on a fresh re-read by the same model family")
    elif not ad:
        bits.append("**one model** — not adjudicated")
    if "reproduced" in comp:
        bits.append("**computed**: code reproduced its numbers")
    return "; ".join(bits)


def order(fs: list) -> list:
    """Most-supported first: raised by both families, then upheld by the other family, then computed."""
    def key(f):
        ms = members(f)
        return (-len({m["backend"] for m in ms}), -sum(bool(m.get("adjudication") and not m["adjudication"].get("same_family")
                                                           and m["adjudication"]["verdict"] in ("VALID", "PARTLY")) for m in ms),
                -sum(bool(m.get("check_result") and m["check_result"]["status"] == "reproduced") for m in ms))
    return sorted(fs, key=key)


def best(ms: list[dict], field: str) -> str:
    """The longest non-empty value of a field across the group's members (the most specific write-up)."""
    vals = [str(m.get(field) or "").strip() for m in ms]
    return max(vals, key=len) if any(vals) else ""


def fixes(ms: list[dict]) -> list[dict]:
    seen, out = set(), []
    for m in ms:
        for x in m.get("fix") or []:
            if x.get("located") and x.get("proposed") and x["current"] not in seen:
                seen.add(x["current"]); out.append(x)
    return out


def code_line(ms: list[dict]) -> list[str]:
    out = []
    for m in ms:
        c = m.get("check_result")
        if c:
            mark = {"reproduced": "✔", "differs": "✘"}.get(c["status"], "·")
            out.append(f"- {mark} code ({MODEL_NAME[m['backend']]} {m['seat']} seat's script, run in a sandbox): "
                       f"{c['status']} — " + "; ".join(c.get("notes") or [])[:400])
    return out


def adjudication_lines(job: Path, ms: list[dict]) -> list[str]:
    out = []
    for m in ms:
        a = m.get("adjudication")
        if a:
            by = MODEL_NAME[a["by"]] + (" (same family, fresh context)" if a.get("same_family") else "")
            out.append(f"- Adjudication by {by}: **{a['verdict']}** — {txt(job, a.get('reason', ''))}")
    return out


def issue_block(f, k: int, level: str = "###", job: Path | None = None) -> list[str]:
    """One issue in the example's format: Location · Evidence · Why it matters · Fix (current → proposed)."""
    ms = members(f)
    if not ms:   # math / citation / lint finding
        return [f"{level} Issue {k} — {D.heading(f)}", "", f"*{tag(f)}* · [{f.id}]", ""] + D._finding(f)[2:]
    title = f.claim.split(":", 1)[0]
    L = [f"{level} Issue {k} — {title}", "", f"*{tag(f)}* · [{f.id}]", "",
         f"**Location.** {f.location.get('where') or best(ms, 'location')}", ""]
    cur = next((m for m in ms if m.get("located")), None)
    if cur:
        L += [f"> “{C.show(job, str(cur['current']))}”", ""]
    L += ["**Evidence.**", "", txt(job, best(ms, "problem")), ""]
    ev = best(ms, "evidence")
    if ev:
        L += [txt(job, ev), ""]
    L += code_line(ms) + adjudication_lines(job, ms)
    why = best(ms, "why_it_matters")
    if why:
        L += ["", f"**Why it matters.** {txt(job, why)}"]
    fx = fixes(ms)
    if fx:
        L += ["", "**Fix.**", ""]
        for x in fx:
            L += [f"- Current: “{C.show(job, x['current'])}”", f"  Proposed: “{C.show(job, str(x['proposed']))}”"]
    return L + [""]


# ------------------------------------------------------------------ documents
def header(job: Path, name: str) -> list[str]:
    bf = brief_fields(job)
    pages = C.pages(job)
    facts = f"The compiled PDF has {pages} pages"
    if bf.get("page_limit"):
        facts += f" against a {bf['page_limit']}-page limit" + (" (**over the limit**)" if pages > bf["page_limit"] else "")
    return [f"# {TITLES[name]} — {D.title_of(job)}", "", f"**Target.** {bf.get('target', 'not given in the BRIEF')}  ",
            f"**Facts computed by code.** {facts}.", "", NOTE, ""]


def basis(job: Path, F) -> str:
    cf = council_findings(F)
    reps = [p for p in (job / "council").glob("*_*.json") if p.name.split("_")[0] in MODEL_NAME] if (job / "council").exists() else []
    ch = C.checks(job) if (job / "council").exists() else {}
    cc = job / "literature" / "citation_checks.json"
    chk = json.loads(cc.read_text()) if cc.exists() else []
    n_full = sum(c["evidence"] == "fulltext" for c in chk)
    s = (f"Five seats ({', '.join(v for k, v in SEAT_NAME.items() if k in C.SEATS)}) read the full LaTeX source on each of two local model families "
         f"({len(reps)} seat reports). Every issue's quoted text was located in the manuscript by code; "
         f"{len(ch)} calculation scripts written by the seats were run by code in a sandbox "
         f"({sum(v['status'] == 'reproduced' for v in ch.values())} reproduced, {sum(v['status'] == 'differs' for v in ch.values())} "
         f"did not, {sum(v['status'] == 'failed' for v in ch.values())} failed to run). Each issue was adjudicated by the model "
         f"family that did not raise it. {len(chk)} citation uses were checked: {n_full} against the cited paper's full text, "
         f"{len(chk) - n_full} from the title or abstract only (those cannot show whether the paper says what is claimed).")
    if not cf:
        s = "The review council did not run for this manuscript; issues come from the equation, citation and number checks only. " + s.split(". ", 1)[-1]
    return s


def summary(job: Path, W) -> str:
    src = C.source_text(job) or D.manuscript(job)[0]
    out = W.ask("Summarize this manuscript for the first section of a peer review, in 5-8 sentences: the problem, the "
                "approach, the analysis, and the main numerical results exactly as the authors state them. Plain prose, "
                "no markdown.\n\n" + src[:60000], 1500) if (W.http or W.cache) else ""
    return out.strip() or job_state.sentence("writer")


def expert_review(job, F, W) -> str:
    cf = council_findings(F)
    major = order([f for f in F["all"] if is_major(f)])
    minor = order([f for f in F["all"] if f.status != "REJECTED" and not is_major(f)])
    L = header(job, "expert_review") + [f"**Basis of this review.** {basis(job, F)}", "",
                                       "**Council seats.** " + "; ".join(f"{k} = {v}" for k, v in SEAT_NAME.items() if k in C.SEATS) + ".",
                                       "", "## 1. Summary of the paper", "", summary(job, W), ""]
    L += ["## 2. Assessment of the contribution against the literature", ""]
    pa = [a for a in C.assessments(job) if a["seat"] == "prior_art"] if (job / "council").exists() else []
    for a in pa:
        L += [f"**{MODEL_NAME[a['backend']]} (prior-art seat).** {a['assessment']}", ""]
    if not pa:
        L += ["The prior-art seat did not run.", ""]
    L += ["Prior-art issues are listed under Sections 5–7. The automatic search for uncited related work "
          "(similar_papers, part b) " + ("ran." if (job / "literature" / "screened.jsonl").exists() else
                                         "did not run: its queries leave this machine and need your approval "
                                         "(`literature/search_protocol.json`)."), ""]
    L += ["## 3. Strengths", ""]
    st = C.strengths(job) if (job / "council").exists() else []
    seen = set()
    k = 0
    for s in st:
        key = re.sub(r"\W", "", s["quote"].lower())[:60]
        if key in seen:
            continue
        seen.add(key); k += 1
        L += [f"{k}. **{s['point']}** ({MODEL_NAME[s['backend']]}, {s['seat']} seat)  ", f"   > “{C.show(job, s['quote'])}”"]
        if k >= 8:
            break
    if not k:
        L.append("(no strength with a quote found in the manuscript)")
    L += ["", "## 4. Resolution of council disagreements (settled by evidence)", ""]
    rows = disagreements(job, cf + [f for f in F["rejected"] if f.stage == "S3-council"])
    L += rows if rows else ["No disagreement between the seats, the adjudicators and the code checks."]
    L += ["", "## 5. Major issues (most supported first)", ""]
    for i, f in enumerate(major, 1):
        L += issue_block(f, i, job=job)
    if not major:
        L += ["No issue was rated major by a seat and upheld by the other model family.", ""]
    L += ["## 6. Minor issues", ""]
    for i, f in enumerate([f for f in minor if f.stage == "S3-council"], 1):
        ms = members(f)
        fx = fixes(ms)
        L.append(f"{i}. **{txt(job, f.claim.split(':', 1)[0])}** ({f.location.get('where', '')}; {tag(f)}) — {txt(job, best(ms, 'problem')[:600])}"
                 + (f" Fix: “{C.show(job, fx[0]['current'])}” → “{C.show(job, str(fx[0]['proposed']))}”." if fx else ""))
    other = [f for f in minor if f.stage != "S3-council" and not f.stage.startswith("S1")]
    for f in other:
        L.append(f"- [{f.id}] {D.heading(f)} — {f.claim[:400]} ({tag(f)})")
    L += ["", "## 7. Missing and wrong references", ""] + references_section(job, F)
    L += ["", "## 8. Anticipated reviewer criticisms that would be wrong, and the stronger answer", ""]
    wc = C.wrong_criticisms(job) if (job / "council").exists() else []
    for i, w in enumerate(wc, 1):
        L.append(f"{i}. **“{w.get('criticism', '')}”** {w.get('why_wrong', '')} ({MODEL_NAME[w['backend']]}, {w['seat']} seat; model judgement)")
    if not wc:
        L.append("(none raised)")
    L += ["", "## 9. Prioritized action list", "", "| # | Action | Issue |", "|---|---|---|"]
    if not major:
        L.append("| – | No major issue was found; see the minor issues in Section 6 | – |")
    for i, f in enumerate(major, 1):
        fx = fixes(members(f))
        L.append(f"| {i} | {f.claim.split(':', 1)[0]}" + (f" — apply the proposed text ({len(fx)} edit{'s' * (len(fx) > 1)})" if fx else "") + f" | {i} |")
    L += page_plan(job, F)
    L += ["", "## 10. Comparison with the previous round", "", previous_round(job), ""]
    L += ["## 11. Verdict", ""] + verdict(job, major)
    return "\n".join(L) + "\n"


def disagreements(job: Path, fs: list) -> list[str]:
    """R1, R2, …: every seat issue that a ruling or a script contradicted, with the evidence that settled it."""
    rows, k = [], 0
    for f in fs:
        for m in members(f):
            a, c = m.get("adjudication"), m.get("check_result")
            if (a and a["verdict"] == "INVALID") or (c and c["status"] == "differs"):
                k += 1
                res = []
                if a and a["verdict"] == "INVALID":
                    res.append(f"{MODEL_NAME[a['by']]} ruled it INVALID: {txt(job, a.get('reason', ''))}" +
                               (f" Manuscript: “{C.show(job, a['quote'])}”" if a.get("quote_located") else ""))
                if c and c["status"] == "differs":
                    res.append("the seat's own script did not reproduce its numbers (" + "; ".join(c.get("notes") or [])[:300] + ")")
                outcome = "rejected" if m["status"] == "REJECTED" else "kept as disputed (no passage cited)" if m["status"] == "CANDIDATE" else "kept"
                rows += [f"**R{k} — {MODEL_NAME[m['backend']]} ({m['seat']} seat): {txt(job, m.get('title', ''))}.** "
                         f"{txt(job, str(m.get('problem', ''))[:400])}", "",
                         f"*Resolution:* {' '.join(res)} → {outcome}.", ""]
    return rows


def references_section(job: Path, F) -> list[str]:
    L = []
    pa = [f for f in council_findings(F) if f.status != "REJECTED" and any(m["seat"] == "prior_art" for m in members(f))]
    if pa:
        L += ["**From the prior-art seat:**", ""] + [f"- {f.claim[:500]} ({tag(f)})" for f in pa] + [""]
    cites = [f for f in F["all"] if f.stage == "S1-citation" and f.status != "REJECTED"]
    if cites:
        L += ["**Citation checks** (each cited sentence against the cited paper; the quotes are the cited paper's own words, "
              "found in it by code):", ""]
        for f in cites:
            L += [f"- [{f.id}] {D.heading(f)} — {f.claim}"]
            q = next((e for e in f.evidence if e["type"] == "quote" and e["verified"]), None)
            if q:
                L += [f"  > “{q['text']}” — {q['where']}"]
        L.append("")
    lib = job / "literature" / "library" / "manifest.jsonl"
    if lib.exists():
        rows = [json.loads(l) for l in lib.read_text().splitlines()]
        no = [r["rid"] for r in rows if not r.get("text")]
        if no:
            L.append(f"Not checked against full text (no copy on this machine): refs {', '.join(no)}. Put their PDFs in "
                     f"`literature/inbox/` as `ref<N>.pdf` and rerun to check them.")
        ret = [r["rid"] for r in rows if r.get("is_retracted")]
        L.append(f"Retracted references: {', '.join(ret) if ret else 'none'} (Crossref/OpenAlex).")
    return L or ["(nothing to report)"]


def page_plan(job: Path, F) -> list[str]:
    bf = brief_fields(job)
    pages = C.pages(job)
    if not bf.get("page_limit") or pages <= bf["page_limit"]:
        return []
    L = ["", f"**Page plan ({pages} → {bf['page_limit']} pages).** Cuts proposed by the editorial seats:", ""]
    cuts = []
    for f in council_findings(F):
        if f.status == "REJECTED":
            continue
        for m in members(f):
            if m["seat"] == "editorial" and re.search(r"page|length|cut|shorten|limit|space", str(m.get("title", "")) + str(m.get("problem", "")), re.I):
                cuts += [x for x in m.get("fix") or [] if x.get("located") and x.get("proposed")]
    for x in cuts[:12]:
        L.append(f"- “{C.show(job, x['current'])[:300]}” → “{C.show(job, str(x['proposed']))[:300]}”")
    if not cuts:
        L.append("- (no concrete cut was proposed with located text; see the editorial issues above)")
    return L


def previous_round(job: Path) -> str:
    p = job / "previous_round.txt"
    if p.exists():
        return p.read_text().strip()
    return "No earlier round of this tool on record for this manuscript."


def verdict(job: Path, major: list) -> list[str]:
    vs = C.assessments(job) if (job / "council").exists() else []
    L = [f"- {MODEL_NAME[v['backend']]}, {v['seat']} seat: {v['verdict']}" for v in vs if v.get("verdict")]
    pages, lim = C.pages(job), brief_fields(job).get("page_limit")
    over = bool(lim and pages > lim)
    overall = "Major revision before submission" if (major or over) else "Minor revision"
    why = []
    if over:
        why.append(f"the draft has {pages} pages against a {lim}-page limit")
    if major:
        why.append(f"{len(major)} major issue{'s' * (len(major) > 1)} upheld by a second model")
    return [f"**{overall}**" + (f": {' and '.join(why)}." if why else "."), ""] + L


def major_issues(job, F, W) -> str:
    major = order([f for f in F["all"] if is_major(f)])
    L = header(job, "major_issues")
    for i, f in enumerate(major, 1):
        L += issue_block(f, i, "##", job=job)
    return "\n".join(L + (["No major issue was upheld."] if not major else [])) + "\n"


def math_audit(job, F, W) -> str:
    eqs = json.loads((job / "manuscript" / "equations.json").read_text()) if (job / "manuscript" / "equations.json").exists() else []
    seat = [f for f in F["all"] if f.stage == "S3-math"]
    cm = [f for f in council_findings(F) if any(m["seat"] == "math" for m in members(f))]
    L = header(job, "math_audit") + ["## 0. Verdict", ""]
    c = Counter(f.status for f in seat)
    up = [f for f in cm if f.status == "NEEDS_AUTHOR"]
    L += [f"{len(eqs)} numbered equations. Equation check (3 runs, page-image verifier): {c['CONFIRMED']} confirmed "
          f"errors, {c['NEEDS_AUTHOR'] + c['CANDIDATE']} to check, {c['REJECTED']} flags rejected. Mathematical-rigor seats "
          f"(derivations, missing terms, approximations): {len(up)} issues upheld, "
          f"{sum(f.status == 'REJECTED' for f in cm)} rejected.", ""]
    L += ["## 1. Equation-by-equation audit", "", "| Eq. | Equation check | Council |", "|---|---|---|"]
    for e in eqs:
        n = str(e["number"])
        fs = [f for f in seat if f.location.get("equation") == n]
        cs = [f for f in cm if re.search(rf"\(\s*{n}\s*\)|Eq\.?\s*\(?{n}\b|eq:{n}\b", f.location.get("where", "") + f.claim)]
        L.append(f"| ({n}) | {', '.join(sorted({f.status for f in fs})) or 'no flag'} | "
                 f"{'; '.join(f.claim.split(':', 1)[0] + ' (' + f.status + ')' for f in cs) or '—'} |")
    L += ["", "## 2. Issues from the mathematical-rigor seats", ""]
    for i, f in enumerate(order([f for f in cm if f.status != "REJECTED"]), 1):
        L += issue_block(f, i, job=job)
    L += ["## 3. Equation-check findings", ""]
    for f in seat:
        if f.status != "REJECTED":
            L += D._finding(f)
    rej = [f for f in seat + cm if f.status == "REJECTED"]
    L += ["## 4. Rejected flags (kept for the record)", ""] + [f"- [{f.id}] {f.claim[:300]}" for f in rej] + ([] if rej else ["(none)"])
    return "\n".join(L) + "\n"


def equation_corrections(job, F, W) -> str:
    L = header(job, "equation_corrections") + ["Each correction is a proposal tied to an issue; check it against your "
                                               "derivation. *Current* was found in your LaTeX source by code.", ""]
    k = 0
    for f in order([f for f in F["all"] if f.status != "REJECTED"]):
        for x in fixes(members(f)):
            if "$" in x["current"] or "\\" in x["current"] or "$" in str(x["proposed"]) or "\\begin" in str(x["proposed"]):
                k += 1
                L += [f"## {k}. {f.claim.split(':', 1)[0]} — [{f.id}]", "", f"*{tag(f)}*", "", "Current:", "", "```latex",
                      x["current"].strip(), "```", "", "Proposed:", "", "```latex", str(x["proposed"]).strip(), "```", ""]
    conf = [f for f in F["all"] if f.stage == "S3-math" and f.status == "CONFIRMED"]
    for f in conf:
        k += 1
        L += [f"## {k}. Eq. ({f.location['equation']}) — [{f.id}]", "", f"**Problem (confirmed on the page image):** {f.claim}", ""]
    return "\n".join(L + (["No equation correction was proposed."] if not k else [])) + "\n"


def similar_papers(job, F, W) -> str:
    old = D.similar_papers(job, F, W).split("\n", 3)[-1]          # (a) cited works table, (b) search lane
    old = old.split("## (c) Novelty claims")[0]
    L = header(job, "similar_papers") + [old.strip(), "", "## (c) Novelty and attribution (prior-art seats)", ""]
    for a in [a for a in C.assessments(job) if a["seat"] == "prior_art"] if (job / "council").exists() else []:
        L += [f"**{MODEL_NAME[a['backend']]}.** {a['assessment']}", ""]
    pa = [f for f in council_findings(F) if f.status != "REJECTED" and any(m["seat"] == "prior_art" for m in members(f))]
    for i, f in enumerate(order(pa), 1):
        L += issue_block(f, i, job=job)
    m = re.search(r"\(vi\)\s*missing related work:(.+?)(?:\n\n|\*\*|$)", C.brief(job), re.S)
    if m:
        L += ["## (d) Related work named in the BRIEF", "", "Named by the authors as related; the library has not "
              "resolved or read these (approve the search lane to fetch them):", "", m.group(1).strip(), ""]
    return "\n".join(L) + "\n"


def section_of(job: Path, quote: str) -> str:
    src = C.source_text(job)
    e = D.locate(src, quote) if src else {"found": False}
    if not e["found"]:
        return "Unplaced (found on the page, not in the source)"
    heads = [(m.start(), m.group(1)) for m in re.finditer(r"\\(?:sub)*section\*?\{([^}]*)\}", src)]
    before = [h for h in heads if h[0] < e["offset"]]
    return before[-1][1] if before else "Title, abstract and keywords"


def grammar_audit(job, F, W) -> str:
    old = D.language_audit(job, F, W)
    edits = re.findall(r"^- “(.+?)” → “(.*?)” — (.*)$", old, re.M)
    L = header(job, "grammar_audit") + ["## 1. Summary of systematic issues", ""]
    ed = [f for f in council_findings(F) if f.status != "REJECTED" and any(m["seat"] == "editorial" for m in members(f))]
    sysi = [f for f in ed if re.search(r"notation|symbol|consisten|hyphen|spelling|term", f.claim, re.I)]
    L += [f"- {f.claim[:400]} ({tag(f)})" for f in sysi] or ["(no systematic issue raised by the editorial seats)"]
    L += ["", "## 2. Line-level edits by section", "", "Each edit quotes the page text (found on the page by code). "
          "✔ = found by both the local model and the rule-based checker (LanguageTool).", ""]
    by = {}
    for q, fix, why in edits:
        by.setdefault(section_of(job, q), []).append((q, fix, why))
    for sec, items in by.items():
        L += [f"### {sec}", ""] + [f"- “{q}” → “{fx}” — {w}" for q, fx, w in items] + [""]
    if not edits:
        L.append("(no line-level edits)")
    L += ["## 3. Notation, wording and consistency (editorial seats)", ""]
    for i, f in enumerate(order([f for f in ed if f not in sysi]), 1):
        L += issue_block(f, i, job=job)
    return "\n".join(L) + "\n"


def journal_recommendation(job, F, W) -> str:
    bf = brief_fields(job)
    pages, lim = C.pages(job), bf.get("page_limit")
    L = header(job, "journal_recommendation") + ["## 1. Target venue (from the BRIEF)", "",
                                                 bf.get("target", "No target venue given."), ""]
    if lim:
        L += [f"**Page check (code):** {pages} pages against {lim}: " + ("over the limit — a desk-reject risk; see the page plan "
              "in the expert review, Section 9." if pages > lim else "within the limit."), ""]
    L += ["Check the current call for papers on the venue's own website before submitting: limits, templates and deadlines "
          "change between years, and similarly named conferences exist.", ""]
    L += ["## 2. Candidate venues, ranked by evidence", ""] + VR.package_block(job)      # A3: a venue is named, with its evidence or [UNVERIFIED]
    L += ["## 3. Editorial and venue seats", ""]
    for v in [v for v in C.assessments(job) if v["seat"] == "editorial"] if (job / "council").exists() else []:
        L += [f"**{MODEL_NAME[v['backend']]}.** {v['assessment']} *Verdict:* {v['verdict']}", ""]
    table = D.venue_recommendation(job, F, W).split("## 2. Recommendation")[0].split("published", 1)[-1]
    L += ["## 4. Where the cited work was published", "", table.strip()]
    return "\n".join(L) + "\n"


def model_council_synthesis(job, F, W) -> str:
    cf = council_findings(F)
    L = header(job, "model_council_synthesis") + ["## 1. Seats and models", "",
                                                  "| Seat | Model | Issues raised | Upheld | Rejected | Verdict |", "|---|---|---|---|---|---|"]
    for seat in C.SEATS:
        for be in ("qwen", "glm"):
            ms = [(f, m) for f in cf + [x for x in F["rejected"] if x.stage == "S3-council"] for m in members(f)
                  if m["seat"] == seat and m["backend"] == be]
            ms = list({m["id"]: (f, m) for f, m in ms}.values())
            if not ms and not (job / "council" / f"{be}_{seat}.json").exists():
                continue
            v = next((a["verdict"] for a in C.assessments(job) if a["seat"] == seat and a["backend"] == be), "")
            L.append(f"| {SEAT_NAME[seat]} | {MODEL_NAME[be]} | {len(ms)} | {sum(m['status'] == 'NEEDS_AUTHOR' for _, m in ms)} | "
                     f"{sum(m['status'] == 'REJECTED' for _, m in ms)} | {v[:80]} |")
    both = [f for f in cf if len({m["backend"] for m in members(f)}) > 1 and f.status != "REJECTED"]
    L += ["", "## 2. Raised independently by both model families", ""] + ([f"- [{f.id}] {f.claim[:300]}" for f in both] or ["(none)"])
    L += ["", "## 3. Disagreements and how they were settled", ""]
    rows = disagreements(job, cf + [f for f in F["rejected"] if f.stage == "S3-council"])
    L += rows if rows else ["(none)"]
    L += ["", "## 4. Seat assessments", ""]
    for a in C.assessments(job) if (job / "council").exists() else []:
        L += [f"**{SEAT_NAME[a['seat']]} — {MODEL_NAME[a['backend']]}.** {a['assessment']}", ""]
    L += ["## 5. Other checks", "", "*Checked:* " + " · ".join(D.coverage(job)), ""]
    return "\n".join(L) + "\n"


def flow_feedback(job, F, W) -> str:
    """Base renderer of the flow home section; package_dedup.flow_feedback replaces it (it needs the ledger)."""
    return "\n".join(header(job, "flow_feedback")) + "\nThe flow stage did not run.\n"


# ------------------------------------------------------------------ layout
README = """# Review package — {title}

Generated on this machine by MK_paper_review on {date}. Nothing in it left the machine.

- `1_deliverables_pdf/`: the eight documents as PDF — council synthesis, expert review, major issues, math audit,
  equation corrections, similar papers, grammar audit, venue recommendation.
- `2_sources_md_tex/`: the same documents as Markdown (and the LaTeX used for the PDFs).
- Start with the expert review: Section 5 (major issues) and Section 9 (action list).

How the issues were produced: five review seats (mathematical rigor, physical realism and standards, methodology,
prior art, editorial and venue) read the LaTeX source on two local model families. Code located every quoted passage
in the manuscript and re-ran every calculation script a seat wrote; each issue was then adjudicated by the model family
that did not raise it. Citations were checked sentence by sentence against the cited papers' text where a copy was
available. Internal files (ledger, check report, caches) are in `../ledger/`, `../council/` and `internal/`.
"""


README_DEDUP = """
Layout rule: **duplication across reports is a bug, enforced by the build.** Each issue has one home report (`internal/issue_ledger.jsonl`, issue index in the
model council synthesis); the other reports name it by id. A manuscript quote printed in two reports fails the build (`internal/CHECK_NO_REPEAT.md`).
Check the lane of each issue in `internal/lane_audit.md` (⚠ = least certain).
"""

README_SINGLE = """# Review package — {title}

Generated on {date} by MK_paper_review.

{files}
Parts: A synthesis · B expert review (summary, strengths, science and design issues, verdict) · C major issues · D flow and paragraph feedback ·
E mathematical audit · F equation corrections · G citations and similar papers · H grammar, style and typesetting · I venue recommendation.
Start with B and C. Every issue is printed in full once, in its own {unit}; elsewhere it is named by its id (F-xxxxxxxx) only.

{how}
Working files (issue ledger, lane audit, check report, caches) are in `internal/` of the job folder on the review machine; they are not part of this handout.
"""
README_HOW = ("How the issues were produced: review seats read the manuscript source on local model families; code located every quoted passage in the manuscript "
              "and re-ran every calculation script a seat wrote; each issue was adjudicated by the model family that did not raise it; citations were checked against "
              "the cited papers' text where a copy was available. Nothing left the machine.")


def single_files_text(have_pdf: bool) -> str:
    return ("- `review.pdf`: the whole review in one document.\n- `review.md`: the same text as Markdown.\n" if have_pdf
            else "- `review.md`: the whole review in one Markdown document (the PDF was not built).\n")


def split_files_text(have_pdf: bool) -> str:
    return (("- `1_deliverables_pdf/`: the documents as PDF — council synthesis, expert review, major issues, flow and paragraph feedback, math audit,\n"
             "  equation corrections, similar papers, grammar audit, venue recommendation.\n" if have_pdf else "")
            + "- `2_sources_md_tex/`: the same documents as Markdown.\n")


def _park(d: Path, internal: Path, names: list[Path], tag: str):
    """Move stale files of the other layout out of the delivered folder (kept under internal/, never deleted)."""
    for x in names:
        if x.exists():
            dest = internal / f"previous_{tag}" / x.relative_to(d)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(x), dest)


def build(job: Path, url: str | None = None, model: str | None = None, pdf: bool = False, split: bool = False) -> dict:
    """Default: ONE review.md (+ review.pdf when pdf) in deliverables/. split=True: the documents separately (2_sources_md_tex/, 1_deliverables_pdf/)."""
    import datetime
    d = job / "deliverables"
    src, pdfd, internal = d / "2_sources_md_tex", d / "1_deliverables_pdf", d / "internal"
    internal.mkdir(parents=True, exist_ok=True)
    for old in [x for x in list(d.glob("*.md")) + list(d.glob("*.tex")) + list(d.glob("*.pdf")) if not x.name.startswith(("review.", "README."))]:   # the pre-exp34 flat layout
        shutil.move(str(old), internal / old.name)
    if (d / ".writer_cache.json").exists():
        shutil.move(str(d / ".writer_cache.json"), internal / ".writer_cache.json")
    W = D.Writer(url, model, internal / ".writer_cache.json")
    F = D.findings(job)
    out = {}
    # One issue ledger, each issue's detail in ONE report, hard no-repeat check. A repeated manuscript quote raises DuplicateQuoteError and nothing of this
    # build is left in the delivered folder (a stale earlier build must not pass for this one). Credentials are redacted inside.
    from pipeline import package_dedup as X
    if split:
        _park(d, internal, [d / "review.md", d / "review.pdf"], "single")
        for x in (src, pdfd):
            x.mkdir(parents=True, exist_ok=True)
    else:
        _park(d, internal, [src, pdfd], "split")
    stale = ([src / f"{n}.{e}" for n in DOCS for e in ("md", "tex")] + [pdfd / f"{n}.pdf" for n in DOCS]) if split else [d / "review.md", d / "review.pdf"]
    try:
        docs = X.render_package(job, F, W, {n: globals()[n] for n in DOCS}, internal)
        text = None if split else X.combine_single(job, docs, SINGLE_ORDER, {n: TITLES.get(n, n) for n in DOCS})
        if text is not None:
            X.check_single(text, internal)
        else:
            seen: set = set()                                # print once across the split documents, in reading order
            for n in [x for x in SINGLE_ORDER if x in docs] + [x for x in docs if x not in SINGLE_ORDER]:
                docs[n] = X.print_once(docs[n], seen, note="(printed in an earlier document of this package)")
            bad = X.check_sentences(docs, cross=True)
            if bad:
                (internal / "CHECK_NO_REPEAT.md").write_text("# No-repeat check\n\n" + "\n".join(f"- ✘ {b}" for b in bad) + "\n")
                raise X.DuplicateQuoteError(f"{len(bad)} repeated-sentence failures, e.g. {bad[:3]}; see deliverables/internal/CHECK_NO_REPEAT.md")
    except X.DuplicateQuoteError:
        for stale_f in stale:
            stale_f.unlink(missing_ok=True)
        raise
    date = datetime.date.today().isoformat()
    if split:
        for name in DOCS:
            p = src / f"{name}.md"
            p.write_text(docs[name])
            ok = D.to_pdf(p) if pdf else None
            if ok:
                shutil.move(str(p.with_suffix(".pdf")), pdfd / f"{name}.pdf")
            out[name] = ok
        if not any(pdfd.glob("*.pdf")):
            shutil.rmtree(pdfd, ignore_errors=True)
        (d / "README.md").write_text(README_SINGLE.format(title=D.title_of(job), date=date, files=split_files_text(pdfd.exists()), unit="document", how=README_HOW))
    else:
        p = d / "review.md"
        (d / "review.pdf").unlink(missing_ok=True)   # a PDF of an earlier build must not sit beside this build's review.md
        p.write_text(text)
        ok = D.to_pdf(p) if pdf else None
        out["review"] = ok
        (d / "README.md").write_text(README_SINGLE.format(title=D.title_of(job), date=date, files=single_files_text(bool(ok)), unit="part", how=README_HOW))
    return out


def render_only(job: Path) -> dict:
    """Presentation only: re-typeset the existing .md into PDF (review.md -> review.pdf, or the split documents).
    Never rewrites a .md, never calls a model (no GPU); returns the sha256 of each .md so the caller can prove it."""
    import hashlib
    d = job / "deliverables"
    src, pdfd = d / "2_sources_md_tex", d / "1_deliverables_pdf"
    out = {}
    if (d / "review.md").exists():
        items = [("review", d / "review.md", d)]
    else:
        pdfd.mkdir(exist_ok=True)
        items = [(n, src / f"{n}.md", pdfd) for n in DOCS if (src / f"{n}.md").exists()]
    for name, p, dest in items:
        h0 = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = D.to_pdf(p, job)
        if ok and dest != p.parent:
            shutil.move(str(p.with_suffix(".pdf")), dest / f"{name}.pdf")
        out[name] = {"pdf": bool(ok), "md_sha256": h0, "md_unchanged": h0 == hashlib.sha256(p.read_bytes()).hexdigest()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path); ap.add_argument("--url"); ap.add_argument("--model", default="sonnet")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--split", action="store_true", help="the old layout: separate documents (2_sources_md_tex/, 1_deliverables_pdf/) instead of one review.pdf")
    ap.add_argument("--render-only", action="store_true", help="re-typeset the existing .md files only (no model, no GPU)")
    a = ap.parse_args()
    if a.render_only:
        print(json.dumps(render_only(a.job), indent=1)); return
    print(json.dumps(build(a.job, a.url, a.model, a.pdf, a.split), indent=1))


if __name__ == "__main__":
    main()
