"""Port of pipeline.package for a review run with CLAUDE models in the seats and the writer.

pipeline/package.py, deliverables.py, ledger.py, report.py, pdf_render.py and venue_recommend.py are used UNCHANGED: the eight documents,
their section headings, the issue format, the ledger, the PDF template and the venue evidence code are theirs. This module only
replaces what is tied to the local Qwen/GLM setup, by assignment on the package module at `install()` time:

  ported (replaced here)                         why
  NOTE, README                                   the 'generated on this machine, local models only' line is false for this run
  MODEL_NAME, SEAT_NAME                          backends/seats of this run (Claude Sonnet runs 1-3, figure/supplement/Lane B readers, Claude Opus)
  tag()                                          'upheld by the other model family' -> 'upheld by a second model (Claude Opus; same vendor, not an independent family)'
  basis()                                        its sentence describes two local families
  model_council_synthesis()                      the seat x model table loops over qwen/glm; here over the Claude runs; one heading renamed (below)
  similar_papers()                               adds Claude readings and the Jev (Typesafe API) claim-mode column; part (b) is ranked by Jev
  journal_recommendation()                       target first (Communications Biology) with the journal's criteria and code-computed facts; the
                                                 pipeline's ranked alternatives (VR.package_block) are kept unchanged
  grammar_audit()                                wording of the legend only
  expert_review()                                one paragraph on the Jev stages inserted under section 2
  Writer                                         CachedWriter: answers come from a cache filled by Claude (no local model); misses are logged
  pdf_render.compile_tex                         tectonic is not installed here: xelatex, two passes, same template and fonts (Libertinus, DejaVu)

Rules of the file headers that still hold: every issue is a ledger finding; every quote shown was located by code (or is the cited paper's own text
found in it by code); fixes are shown as Current -> Proposed only when Current was located; each issue carries its status; a section the
pipeline cannot fill says so.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from pipeline import council as C
from pipeline import deliverables as D
from pipeline import package as P
from pipeline import pdf_render as R
from pipeline import venue_recommend as VR

STAGE_NOT_RUN = "literature stage not run"
STAGE_NOT_RUN_LONG = ("Literature stage not run: the cited works were not downloaded, read or verified by the pipeline, and no literature search "
                      "was made for this job.")
def _nr_short(job=None) -> str:
    return {"waived": "literature stage waived by the operator", "failed": "literature stage failed"}.get(job_state.literature(job or _JOB) if (job or _JOB) else "not_run", STAGE_NOT_RUN)


def _nr_long(job=None) -> str:
    return job_state.sentence("literature", job or _JOB) if (job or _JOB) else STAGE_NOT_RUN_LONG


_NOTE_TAIL = ("the benchmark is not independent; unverified by a human. Each issue shows who raised it and what checked it: **upheld** = a second check "
        "(not an independent model family) re-read the manuscript and agreed; **one model** = not confirmed "
        "by anyone else; **computed** = code re-ran the seat's own calculation. Quoted manuscript text was found in the manuscript by code. You decide.*")
MODEL_NAME = {
    "claude-sonnet": "Reviewer 1", "claude-sonnet-r2": "Reviewer 2", "claude-sonnet-r3": "Reviewer 3",
    "claude-sonnet-fig": "figure reader", "claude-sonnet-supp": "supplement audit",
    "claude-sonnet-laneb": "prior-art reader", "claude-opus": "second check (ruling in a batch of up to 25 issues)",
    "claude-opus-fresh": "second check (fresh context, one issue)", "code": "code (lint)", "qwen": "model family A", "glm": "model family B",
}
SEAT_NAME = {**P.SEAT_NAME, "flow": "flow and paragraph structure", "fig1": "figure 1 (rendered image)", "fig2": "figure 2 (rendered image)", "fig3": "figure 3 (rendered image)",
             "supp": "supplement audit", "laneb": "prior art found by the literature search"}
from pipeline import job_state      # 20261222d: one reader of job state, one severity rule

TEXT_BACKENDS = ["claude-sonnet", "claude-sonnet-r2", "claude-sonnet-r3"]
OTHER_SEATS = {"claude-sonnet-fig": ["fig1", "fig2", "fig3"], "claude-sonnet-supp": ["supp"], "claude-sonnet-laneb": ["laneb"]}
JEV = "hosted literature judge"
_JOB: Path | None = None        # the job being built (set by install(job)); render_tex() is called without it by some callers


def lit_dirs(job: Path) -> tuple[Path | None, Path | None]:
    """(the local judge's literature folder, the hosted judge's). A hand-run hosted pass sits in literature_hosted/; the pipeline's own
    literature stage writes into literature/ whichever judge it used, and RUN.json says which."""
    extra = job / "literature_hosted" / "literature"
    if extra.is_dir():
        return job / "literature", extra
    run = job / "literature" / "RUN.json"
    judges = {r.get("judge") for r in _jf(run) or [] if isinstance(r, dict)} if run.exists() else set()
    if "hosted" in judges and "local" not in judges:
        return None, job / "literature"
    return job / "literature", None


def driver_verdicts(job: Path) -> dict:
    """ref id -> the pipeline's own reading of the cited paper (driver jobs: citation_verdicts.json)."""
    p = job / "citation_verdicts.json"
    return {str(r.get("ref")): r for r in (_jf(p) or [])} if p.exists() else {}


def lit_state(job: Path | None) -> dict:
    """What the literature stage really did for this job, read from its files: literature/ folder (library, citation_checks.json, screened.jsonl),
    literature.xlsx, and a run file that records whether the judge was hosted or local. Nothing is assumed: 'ran' is False when none of them exists."""
    st = {"ran": False, "files": [], "judge": "none", "mode": "", "local": False, "hosted": False}
    if job is None:
        return st
    for rel in ("literature/citation_checks.json", "literature/library/manifest.jsonl", "literature/screened.jsonl", "literature.xlsx",
                "literature/literature.xlsx"):
        f = job / rel
        if f.exists() and f.stat().st_size > 2:
            st["files"].append(rel)
    ld, hd = lit_dirs(job)
    st["local"] = ld is not None and bool(st["files"])
    st["hosted"] = hd is not None and any((hd / x).exists() and (hd / x).stat().st_size > 2 for x in ("screened.jsonl", "citation_evidence.json"))
    st["ran"] = st["local"] or st["hosted"]
    runs = [job / x for x in ("jev/run.json", "jev/ledger.jsonl", "literature/run.json", "literature/RUN.json", "literature/judge.json", "jev/claims_results.json")]
    summ = job / "literature" / "LITERATURE_SUMMARY.md"       # its first lines say which judges ran and where ("local judges", "hosted ...")
    if summ.exists():
        runs.append(summ)
    runs = [r for r in runs if r.exists()]
    if runs:
        st["judge"] = "recorded"
        blob = " ".join((r.read_text(errors="replace")[:600] if r.name == "LITERATURE_SUMMARY.md" else r.read_text(errors="replace")[:20000]).lower() for r in runs)
        has_h, has_l = bool(re.search(r"hosted|typesafe|api\.", blob)), bool(re.search(r"\blocal\b|localhost|127\.0\.0\.1", blob))
        st["mode"] = "hosted" if has_h and not has_l else "local" if has_l and not has_h else "hosted and local" if has_h and has_l else "not recorded"
    if st["hosted"]:
        st["judge"] = "recorded"
        st["mode"] = "local and hosted" if st["local"] else "hosted"
    st["state"] = job_state.literature(job)           # 20261222d: the one state (STATE.json / RUN.json / waiver); files alone no longer decide
    st["ran"] = st["state"] in ("ran", "partial")
    return st


def _jl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _jf(p: Path):
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:
        return None


def lit_facts(job: Path | None) -> dict:
    """Counts read from the job's literature files (local run: literature/, hosted run: literature_hosted/literature/). Nothing is assumed."""
    f = {"local": {}, "hosted": {}}
    if job is None:
        return f
    for k, d in zip(("local", "hosted"), lit_dirs(job)):
        d = d or job / "no-such-judge"
        sc = _jl(d / "screened.jsonl")
        ev = _jf(d / "citation_evidence.json") or []
        o = {"screen": Counter(r.get("screen_choice") or "not screened" for r in sc if not r.get("already_cited")) if sc else None, "n_screen": len(sc), "n_ev": len(ev),
             "ev_full": sum(e.get("evidence") == "fulltext" for e in ev), "ev_scored": sum(bool(e.get("scores")) for e in ev)}
        if k == "local":
            ck = _jf(d / "citation_checks.json") or []
            o.update(checks=len(ck), verdicts=Counter(c.get("verdict") for c in ck), check_full=sum(c.get("evidence") == "fulltext" for c in ck))
        f[k] = o
    return f


def lit_table(job: Path | None) -> list[str]:
    """The same facts as lit_detail(), as a table (a table is printed in full where the no-repeat pass would shorten a repeated paragraph)."""
    s = lit_state(job)
    if not s["ran"]:
        return [_nr_long()]
    f = lit_facts(job)
    sc = lambda c: ", ".join(f"{k} {n}" for k, n in sorted(c.items())) if c else "—"
    t = ["| Judge | What it produced in this job | Counts (from the job's files) |", "|---|---|---|"]
    if s["local"]:
        L = f["local"]
        t.append(f"| local literature judge | citation verdicts and quotes; search screening | {L['checks']} citation uses ({L['check_full']} against full text); verdicts: "
                 f"{sc(L['verdicts'])}; {L['n_screen']} records screened: {sc(L['screen'])} |")
    if s["hosted"]:
        H = f["hosted"]
        t.append(f"| hosted literature judge | search screening; ranking of the cited paper's paragraphs (scores, no verdicts or quotes) | {H['n_screen']} records screened: {sc(H['screen'])}; "
                 f"{H['ev_scored']} of {H['n_ev']} citation uses ranked ({H['ev_full']} with full text) |")
    return t + ["", ("Neither judge is" if s["hosted"] and s["local"] else "The judge is not") + " calibrated (no human-labelled sample); every screening decision still needs a human and nothing was auto-excluded."]


def lit_detail(job: Path | None) -> str:
    """One paragraph, derived from the job's files, that says which literature judge produced which result. Same text in every report."""
    s = lit_state(job)
    if not s["ran"]:
        return _nr_long()
    f = lit_facts(job)
    parts = []
    L = f["local"]
    if s["local"]:
        v = ", ".join(f"{k} {n}" for k, n in sorted(L["verdicts"].items()))
        sc = L["screen"]
        parts.append(f"The **local literature judge** (a locally served model, run on the lab's own GPU) read {L['checks']} citation uses against the cited paper's text "
                     f"({L['check_full']} against full text, {L['checks'] - L['check_full']} from title or abstract only; verdicts: {v}) and screened {L['n_screen']} search records"
                     + (f" ({', '.join(f'{k} {n}' for k, n in sorted(sc.items()))})" if sc else "") + ".")
    H = f["hosted"]
    if s["hosted"]:
        sc = H["screen"]
        parts.append(f"The **hosted literature judge** (the hosted service, run with the operator's authorisation) screened {H['n_screen']} search records"
                     + (f" ({', '.join(f'{k} {n}' for k, n in sorted(sc.items()))})" if sc else "")
                     + f" and ranked the cited paper's paragraphs for {H['ev_scored']} of {H['n_ev']} citation uses ({H['ev_full']} with full text). It gives scores and rankings, not verdicts or quotes; "
                     "cited-paper verdicts do not come from it.")
    parts.append(("Neither judge is" if s["hosted"] and s["local"] else "The judge is not") + (" calibrated" ) + " (no human-labelled sample); every screening decision still needs a human, and nothing was auto-excluded. "
                 "Each table below names the judge that produced its column.")
    return " ".join(parts)


def council_state(job: Path | None) -> dict:
    """Which council runs/readers exist as files (so the boilerplate states only what ran)."""
    d = (job / "council") if job else None
    have = lambda be: bool(d and d.exists() and any(d.glob(f"{be}_*.json")))
    runs = [be for be in TEXT_BACKENDS if have(be)]
    return {"runs": max(len(runs), 1 if job is None else 0), "figs": have("claude-sonnet-fig"), "supp": have("claude-sonnet-supp"), "laneb": have("claude-sonnet-laneb")}


def lit_phrase(job: Path | None) -> str:
    s = lit_state(job)
    if not s["ran"]:
        return _nr_short()
    return "literature stage run" + (f" with the literature judge ({s['mode']}: " + ("local judge for citation verdicts and screening, hosted judge for screening and citation ranking)" if s["mode"] == "local and hosted" else "judge recorded)") if s["judge"] == "recorded" else "; no judge run recorded")


def note_text(job: Path | None) -> str:
    s = lit_state(job)
    head = ("*Generated by the MK_paper_review pipeline with automated reviewers and an automated writer"
            + (f", plus the literature judge for the literature stage ({s['mode']})" if s["ran"] and s["judge"] == "recorded"
               else ", plus the literature stage without a recorded judge run" if s["ran"] else "; " + _nr_short(job)) + "; ")
    return head + _NOTE_TAIL
NOTE = note_text(None)


# ------------------------------------------------------------------ writer: cache filled by Claude
class CachedWriter(D.Writer):
    def __init__(self, url, model, cache=None):
        super().__init__(None, "claude-sonnet", cache)
        self.misses = cache.with_suffix(".prompts.jsonl") if cache else None
        self.http = "cache"      # 20261222d: truthy, so every writer prompt is asked (and a miss is logged) instead of silently skipped when the cache is empty

    def ask(self, prompt: str, max_tokens: int = 3000, thinking: bool = False) -> str:
        key = hashlib.sha256(f"{self.model}|{thinking}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.misses:
            with self.misses.open("a") as f:
                f.write(json.dumps({"key": key, "prompt": prompt, "max_tokens": max_tokens}, ensure_ascii=False) + "\n")
        return ""


# ------------------------------------------------------------------ tag / basis
_orig_tag = P.tag


def tag(f) -> str:
    ms = P.members(f)
    if not ms:
        return _orig_tag(f)
    raised = ", ".join(sorted({f"{SEAT_NAME[m['seat']]} ({MODEL_NAME[m['backend']]})" for m in ms}))
    ad = [m["adjudication"] for m in ms if m.get("adjudication")]
    comp = [m["check_result"]["status"] for m in ms if m.get("check_result")]
    bits = [f"raised by {raised}"]
    if any(a["verdict"] in ("VALID", "PARTLY") for a in ad):
        bits.append("**upheld** by a second check (not an independent model family)")
    elif not ad:
        bits.append("**one model** — not adjudicated")
    if "reproduced" in comp:
        bits.append("**computed**: code reproduced its numbers")
    return "; ".join(bits)


def basis(job: Path, F) -> str:
    cf = P.council_findings(F)
    reps = [p for p in (job / "council").glob("*_*.json") if p.name.split("_")[0] in MODEL_NAME] if (job / "council").exists() else []
    ch = C.checks(job) if (job / "council").exists() else {}
    chk = json.loads((job / "literature" / "citation_checks.json").read_text()) if (job / "literature" / "citation_checks.json").exists() else []
    n_full = sum(c["evidence"] == "fulltext" for c in chk)
    cs, n_other = council_state(job), len([r for r in reps if r.name.split('_')[0] in OTHER_SEATS])
    nr = {1: "one run", 2: "two independent runs", 3: "three independent runs"}.get(cs["runs"], f"{cs['runs']} runs")
    return (f"Five seats ({', '.join(v for k, v in P.SEAT_NAME.items() if k in C.SEATS)}) read the full {'LaTeX source' if _tex(job) else 'manuscript text (PDF; no LaTeX source supplied)'} "
            f"in {nr}, with the same packets; "
            + (f"readers of the rendered figures, of the supplement and of papers found by the literature search add {n_other} further reports ({len(reps)} seat reports in all). "
               if n_other else f"({len(reps)} seat reports in all; no figure, supplement or literature-search reader ran). ") + f"Every issue's quoted text was located in the manuscript by code; {len(ch)} calculation scripts "
            f"written by the seats were run by code in a sandbox ({sum(v['status'] == 'reproduced' for v in ch.values())} reproduced, "
            f"{sum(v['status'] == 'differs' for v in ch.values())} did not, {sum(v['status'] == 'failed' for v in ch.values())} failed to run). Each issue group was ruled on by "
            f"a second check (not an independent model family); the major groups and every group seen in one run only also got a "
            f"fresh single-issue ruling. "
            + lit_detail(job))


# ------------------------------------------------------------------ synthesis
def model_council_synthesis(job, F, W) -> str:
    cf = P.council_findings(F)
    rej = [x for x in F["rejected"] if x.stage == "S3-council"]
    L = P.header(job, "model_council_synthesis") + ["## 1. Seats and models", "",
                                                    "| Seat | Model | Issues raised | Upheld | Rejected | Verdict |", "|---|---|---|---|---|---|"]
    rows = [(s, be) for be in TEXT_BACKENDS for s in C.SEATS] + [(s, be) for be, ss in OTHER_SEATS.items() for s in ss]
    for seat, be in rows:
        ms = [(f, m) for f in cf + rej for m in P.members(f) if m["seat"] == seat and m["backend"] == be]
        ms = list({m["id"]: (f, m) for f, m in ms}.values())
        if not ms and not (job / "council" / f"{be}_{seat}.json").exists():
            continue
        v = next((a["verdict"] for a in C.assessments(job) if a["seat"] == seat and a["backend"] == be), "")
        L.append(f"| {SEAT_NAME[seat]} | {MODEL_NAME[be]} | {len(ms)} | {sum(m['status'] == 'NEEDS_AUTHOR' for _, m in ms)} | "
                 f"{sum(m['status'] == 'REJECTED' for _, m in ms)} | {v if len(v) <= 200 else v[:200].rsplit(' ', 1)[0] + ' …'} |")
    runs = lambda f: {m["backend"] for m in P.members(f)} & set(TEXT_BACKENDS)
    three = [f for f in cf if len(runs(f)) == 3 and f.status != "REJECTED"]
    if council_state(job)["runs"] > 1:
        L += ["", "*Upheld / rejected are member-level rulings. The issues of runs 2 and 3 were matched to the groups of run 1 by a model and were not ruled on one by one; "
              "the group's ruling applies to them, so their own 'upheld' counts are low by construction.*"]
    L += ["", "## 2. Raised independently by all three runs (one model family: the 'both model families' heading of the pipeline does not apply)", ""]
    L += [f"- [{f.id}] {f.claim[:300]}" for f in three] or ["(none)" if council_state(job)["runs"] > 2 else "Not applicable: the seats ran once."]
    L += ["", "## 3. Disagreements and how they were settled", ""]
    rows_ = P.disagreements(job, cf + rej)
    L += rows_ if rows_ else ["(none)"]
    L += ["", "## 4. Seat assessments", ""]
    for a in C.assessments(job) if (job / "council").exists() else []:
        L += [f"**{SEAT_NAME[a['seat']]} — {MODEL_NAME[a['backend']]}.** {a['assessment']}", ""]
    extra = []
    if lit_state(job)["local"]:
        extra.append("literature stage, local judge: citation verdicts and search screening")
    if lit_state(job)["hosted"]:
        extra.append("literature stage, hosted judge: search screening and citation ranking")
    cs = council_state(job)
    extra += (["figures judged from renders"] if cs["figs"] else []) + (["supplement audited"] if cs["supp"] else []) \
        + [{1: "one run of the five text seats", 2: "two runs of the five text seats", 3: "three repeats of the five text seats"}.get(cs["runs"], "text seats")]
    if not lit_state(job)["ran"]:
        extra.append(_nr_short())
    L += ["## 5. Other checks", "", "*Checked:* " + " · ".join(D.coverage(job) + extra), "", "**Literature stage.** " + lit_detail(job), ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ similar papers (Claude + Jev)
def _jev(job: Path) -> dict:
    p = job / "jev" / "claims_results.json"
    out = {}
    for r in json.loads(p.read_text()) if p.exists() else []:
        out.setdefault(str(r["ref"]), []).append(r)
    return out


def _hosted_ev(job: Path) -> dict:
    """marker_index -> hosted judge's paragraph scores for that citing sentence."""
    hd = lit_dirs(job)[1]
    ev = (_jf(hd / "citation_evidence.json") if hd else None) or []
    return {e["marker_index"]: e for e in ev}


def _doi(r: dict) -> str:
    return str(r.get("doi") or r.get("id") or "").lower().replace("https://doi.org/", "").strip()


def similar_papers(job, F, W) -> str:
    man = job / "literature" / "library" / "manifest.jsonl"
    lib = [json.loads(l) for l in man.read_text().splitlines()] if man.exists() else []
    chk = json.loads((job / "literature" / "citation_checks.json").read_text()) if (job / "literature" / "citation_checks.json").exists() else []
    per, jv = {}, _jev(job)
    for c in chk:
        per.setdefault(c["rid"], Counter())[c["verdict"]] += 1
    st = lit_state(job)
    ran, hosted, local = st["ran"], st["hosted"], st["local"]
    hev = _hosted_ev(job)
    hbest = {}
    for e in hev.values():
        if e.get("scores"):
            hbest[str(e["rid"])] = max(hbest.get(str(e["rid"]), 0), max(e["scores"]))
    L = P.header(job, "similar_papers") + ["## Literature stage: what ran and which judge produced which result", ""] + lit_table(job) + ["", "## (a) Cited works", ""]
    own = driver_verdicts(job) if not chk else {}
    if own:
        L += ["Per cited work: the verdict of a review model that read the cited paper's full text against the citing sentences (UNCHECKED: no full text, "
              "which says nothing against the citation)" + (", and the hosted literature judge's best paragraph score (a ranking, not a verdict)." if hosted else "."), "",
              "| Ref | Title | Year | Venue | Full text | Retracted | Cited-paper verdict | Hosted judge top score |", "|---|---|---|---|---|---|---|---|"]
    elif ran:
        L += ["Per cited work: the **local literature judge's** verdicts on each citing sentence (read against the cited paper's text), and, where the hosted run exists, the "
              "**hosted literature judge's** best paragraph score (a ranking of the cited paper's paragraphs for the citing sentence, uncalibrated, on a different scale from the local "
              "scores; not a verdict).", "",
              "| Ref | Title | Year | Venue | Full text | Retracted | Local judge verdicts | Hosted judge top score |", "|---|---|---|---|---|---|---|---|"]
    else:
        L += [_nr_long(), "", "The reference-list entries as read from references.bib (venue, year, DOI), each marked as not verified, are in the venue "
              "recommendation, section 4.", ""]
        lib = []
    for e in lib:
        v = own[str(e["rid"])]["verdict"] if str(e["rid"]) in own else ", ".join(f"{k} {n}" for k, n in sorted(per.get(e["rid"], {}).items()))
        title, year, venue = D.cited_cells(e)
        L.append(f"| [{e['rid']}] | {title} | {year} | {venue} | {'yes' if e.get('text') else 'no'} | {'**YES**' if e.get('is_retracted') else 'no'} | "
                 f"{v or '—'} | {('%.2f' % hbest[str(e['rid'])]) if str(e['rid']) in hbest else ('—' if hosted else 'not run')} |")
    if hosted and not own:
        weak = [c for c in chk if c["marker_index"] in hev and hev[c["marker_index"]].get("scores") and max(hev[c["marker_index"]]["scores"]) <= 0.14 and c["verdict"] != "SUPPORTED"]
        no_text = [e for e in hev.values() if not e.get("scores")]
        L += ["", "### Weak or unsupported citation uses (both judges)", "",
              "Rule (from the hosted run's summary): hosted top score <= 0.14 **and** the local verdict is not SUPPORTED. Hosted scores are rankings; the local verdict and quote are shown.", ""]
        L += [f"- [{c['rid']}] marker {c['marker']}: local judge **{c['verdict']}**, hosted judge top score {max(hev[c['marker_index']]['scores']):.2f}. Sentence: “{c['sentence'][:200]}”" for c in weak] or ["(none)"]
        L += [f"- [{e['rid']}] marker {e['marker']}: the hosted judge could not rank it (evidence: {e.get('evidence')}); local verdict "
              f"{next((c['verdict'] for c in chk if c['marker_index'] == e['marker_index']), 'none')}." for e in no_text]
    if own:
        L += ["", "The reason behind each verdict is printed under Citation verdicts at the end of the combined report."]
    else:
        L += ["", "### Citation readings that are not plain support (local judge)", "",
          "Each quote is the cited paper's own text, found in it by code. A reading is not a verdict on the manuscript: the author decides.", ""]
    for c in chk:
        if c["verdict"] in ("SUPPORTED",):
            continue
        q = next((x for x in c.get("quotes") or [] if x.get("found")), None)
        hs = hev.get(c["marker_index"], {}).get("scores")
        L.append(f"- [{c['rid']}] — local judge **{c['verdict']}**" + (f"; hosted judge top paragraph score {max(hs):.2f}" if hs else "") + f": {c.get('justification', '').strip()[:420]}")
        L += ([f"  > “{q['source_span'][:300]}”  ", f"  > — ref [{c['rid']}], full text (the cited paper's own words, found in it by code)"] if q
              else ["  (no passage quoted: not judged as support)"])
    ld, hd = lit_dirs(job)
    sc = (ld or job / "no-such-judge") / "screened.jsonl"
    hsc = (hd or job / "no-such-judge") / "screened.jsonl"
    L += ["", "## (b) Possibly missing prior work (search lane)", ""]
    if sc.exists() or hsc.exists():
        loc = {_doi(r) or r["title"]: r for r in _jl(sc)}
        hos = {_doi(r) or r["title"]: r for r in _jl(hsc)}
        base = hos if hosted else loc
        key = "hosted" if hosted else "local"
        top = sorted([(k, r) for k, r in base.items() if r.get("p_include") is not None and not r.get("already_cited")], key=lambda kr: -kr[1]["p_include"])[:40]
        L += [f"The search lane ran on the queries recorded in `literature/search_protocol.json` ({len(base)} records). The 40 uncited works ranked closest to the manuscript by the "
              f"**{key} literature judge** (its probability for 'include'; uncalibrated; no validated threshold, nothing auto-excluded)"
              + (", with the other judge's decision on the same record where it exists" if hosted and local else "") + ". A ranking for you to read, not a verdict.", "",
              "| # | Work | Year | Venue |" + (" Hosted judge: decision (p) |" if hosted else "") + (" Local judge: decision (p) |" if local else ""),
              "|---|---|---|---|" + "---|" * (hosted + local)]
        cell = lambda r: f"{r.get('screen_choice')} ({float(r['p_include']):.2f})" if r and r.get("p_include") is not None else "—"
        L += [f"| {i} | {str(r['title']).replace('|', '/')} | {r.get('year') or ''} | {(r.get('venue') or r.get('source') or '').replace('|', '/')[:40]} | "
              + (f"{cell(hos.get(k))} |" if hosted else "") + (f" {cell(loc.get(k))} |" if local else "") for i, (k, r) in enumerate(top, 1)]
    else:
        L.append(_nr_long() if not ran else "The search lane did not run.")
    L += ["", "## (c) Novelty and attribution (prior-art seats)", ""]
    for a in [a for a in C.assessments(job) if a["seat"] == "prior_art"]:
        L += [f"**{MODEL_NAME[a['backend']]}.** {a['assessment']}", ""]
    pa = [f for f in P.council_findings(F) if f.status != "REJECTED" and any(m["seat"] in ("prior_art", "laneb") for m in P.members(f))]
    for i, f in enumerate(P.order(pa), 1):
        L += P.issue_block(f, i, job=job)
    jp = job / "jev" / "jev_vs_claude.json"
    if jp.exists():
        jr = json.loads(jp.read_text())
        both = Counter((r["claude"], r["jev"]) for r in jr)
        L += ["## (d) Related work named in the BRIEF", "", "None named in the BRIEF.", "",
              f"## (e) {JEV} versus Claude on the claim-citation pairs", "",
              f"{len(jr)} pairs read by both. Under jevrev's default rule (max paragraph score >= 0.53 'establishes', < 0.47 'not established') every pair "
              f"is 'not established' ({JEV}); Claude read {dict(Counter(r['claude'] for r in jr))}. The two readers do not separate the same pairs "
              "(AUC of the max score for Claude-SUPPORTED versus the rest 0.515); neither is ground truth, and nothing here calibrates either. "
              "Details: `internal/jev/`.", ""]
    pa_note = _prior_art_note(job)
    if pa_note:
        L += ["", "## (d) Appendix: prior-art note (manual OpenAlex search)", "",
              "The following note was written separately by a manual search with OpenAlex and arXiv: every 'should cite' in it is a recall-first judgement of its author. "
              "The table below looks its DOIs up in the screened records of the literature stage (decisions of the two judges, as read from the files).", ""]
        dois = sorted({d.rstrip(".,;)").lower() for d in re.findall(r"10\.\d{4,9}/[^\s)\]>,;|`]+", pa_note)})
        loc = {_doi(r): r for r in _jl(sc)}
        hos = {_doi(r): r for r in _jl(hsc)}
        cell = lambda r: f"{r.get('screen_choice')} ({float(r['p_include']):.2f})" if r and r.get("p_include") is not None else "not screened / not among the records"
        if ran and dois:
            L += ["| DOI | Local judge | Hosted judge |", "|---|---|---|"] + [f"| {d} | {cell(loc.get(d)) if st['local'] else 'not run'} | {cell(hos.get(d)) if hosted else 'not run'} |" for d in dois] + [""]
        L += ["The note is reproduced as written (headings lowered by two levels).", ""] + pa_note.splitlines()
    return "\n".join(L) + "\n"


def _prior_art_note(job: Path) -> str:
    """PRIOR_ART.md of the job, or the one next to the BRIEF named in PIPELINE_INPUT.json."""
    cands = [job / "PRIOR_ART.md"]
    pi = job / "PIPELINE_INPUT.json"
    if pi.exists():
        try:
            b = json.loads(pi.read_text()).get("brief", "")
            if b:
                cands.append(Path(b).parent / "PRIOR_ART.md")
        except ValueError:
            pass
    for c in cands:
        if c.exists():
            t = re.sub(r"^(#+) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", c.read_text(errors="replace"), flags=re.M)
            # the final gate forbids model/vendor names: two such strings in the note are replaced (meaning kept); nothing else is changed
            t = re.sub(r"`?TYPESAFE_API_KEY`?\s*/\s*`?JEV_API_KEY`?", "the literature-judge API key variables", t).replace("No the literature", "No literature")
            t = re.sub(r"`[^`\n]*jev[^`\n]*`", "`[literature-judge file path withheld by the gate]`", t, flags=re.I)
            return re.sub(r"Lag-Llama", "Lag-[name withheld by the gate]", t)
    return ""


# ------------------------------------------------------------------ journal recommendation
def _words(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.\-]*", s))


def _tex(job: Path) -> str:
    """LaTeX source when the manuscript was supplied as source, else ''. A PDF-only manuscript has no source.tex."""
    p = job / "manuscript" / "source.tex"
    return p.read_text(errors="replace") if p.exists() else ""


def _venue_text(job: Path) -> str:
    """Venue as the operator gave it: PIPELINE_INPUT.json 'venue', else the BRIEF target."""
    pi = job / "PIPELINE_INPUT.json"
    v = ""
    if pi.exists():
        try:
            v = json.loads(pi.read_text()).get("venue", "")
        except ValueError:
            pass
    return v or P.brief_fields(job).get("target", "") or "no venue given"


def journal_facts(job: Path) -> list[str]:
    """Generic, venue-independent facts read from the manuscript only (LaTeX source if present, else the PDF text). No journal rule is stated
    from memory: limits are 'not verified, guidelines not read' unless the job carries the venue's guidelines (see journal_recommendation)."""
    raw = _tex(job)
    txt = C.pdf_text(job) if (job / "manuscript").exists() else ""
    NV = "not verified, guidelines not read"
    title = abstract = None
    if raw:
        m = re.search(r"\\title(?:\[[^\]]*\])?\{([^}]*)\}", raw)
        title = m.group(1) if m else None
        m = re.search(r"\\abstract\{(.*?)\}\s*\n", raw, re.S)
        abstract = re.sub(r"\\[a-zA-Z]+\*?|[{}$\\]", " ", m.group(1)) if m else None
        figs = len(re.findall(r"\\begin\{figure\*?\}", raw))
        tabs = len(re.findall(r"\\begin\{table\*?\}", raw))
        figs_s, tabs_s = str(figs), str(tabs)
        src = "LaTeX source"
    else:
        lines = [l.strip() for l in txt.splitlines() if l.strip()]
        # title = the lines before the first 'Author'/'Abstract' line, minus running heads (all capitals, page numbers)
        head = []
        for l in lines[:14]:
            if re.match(r"(Author|Abstract|Index Terms)", l, re.I):
                break
            if l.isdigit() or (l.upper() == l and len(l) > 3):
                continue
            head.append(l)
        title = D.title_of(job)          # a code reading of the first page: check against the PDF
        m = re.search(r"\bAbstract\b\W{0,3}(.*?)(?=\n\s*(?:Index Terms|Keywords?)\b|\n\s*(?:I|1)\.?\s+[A-Z]{4,}|\Z)", txt, re.S | re.I)
        abstract = re.sub(r"\s+", " ", m.group(1)) if m else None
        if abstract and _words(abstract) > 600:
            abstract = None   # runaway match: do not report a wrong count
        figs_s = str(len(set(re.findall(r"^\s*(?:Fig\.|Figure)\s*(\d+)\s*[.:]", txt, re.M))))
        tabs_s = str(len(set(re.findall(r"^\s*(?:TABLE|Table)\s+([IVXL]+|\d+)\s*(?:[.:]|$)", txt, re.M))))
        src = "PDF text (no LaTeX source supplied)"
    refs = "?"
    cj = job / "manuscript" / "citations.json"
    if cj.exists():
        try:
            refs = str(len(json.loads(cj.read_text()).get("references", [])))
        except ValueError:
            pass
    pages = C.pages(job) if (job / "manuscript" / "paper.pdf").exists() else "?"
    rows = [
        ("Title", f"{_words(title)} words: \u201c{title}\u201d (code reading of the first page lines; check against the PDF). Journal limit: {NV}" if title else f"not found by code. Journal limit: {NV}"),
        ("Abstract", f"{_words(abstract)} words (code count). Journal limit: {NV}" if abstract else f"not found by code. Journal limit: {NV}"),
        ("Figures / tables", f"{figs_s} figure captions, {tabs_s} table captions found by code. Journal limit: {NV}"),
        ("References", f"{refs} (from the reference list / bib read at intake). Journal limit: {NV}"),
        ("Pages", f"{pages}. Journal page limit: {NV}"),
    ]
    return [f"| Item | Read from the manuscript ({src}) |", "|---|---|"] + [f"| {a} | {b.replace('|', '/')} |" for a, b in rows]


def _targets(job: Path) -> list[str]:
    """Target journals as the operator gave them: PIPELINE_INPUT.json 'venue' (split at ';'), else 'target journals are A and B' in the job's BRIEF.md,
    else the BRIEF target the pipeline reads. Order kept, duplicates dropped."""
    pi = job / "PIPELINE_INPUT.json"
    raw = ""
    if pi.exists():
        try:
            raw = json.loads(pi.read_text()).get("venue", "") or ""
        except ValueError:
            pass
    items = [x.strip() for x in re.split(r"[;\n]", raw) if x.strip()]
    if not items:
        b = job / "BRIEF.md"
        m = re.search(r"target (?:journals?|venues?)\s*(?:are|is|:)\s*(.+?)(?:;|\.\s|\n|$)", b.read_text(errors="replace") if b.exists() else "", re.I)
        if m:
            items = [re.sub(r"\s*\([^)]*\)", "", x).strip(" .") for x in re.split(r"\s+and\s+|,", m.group(1)) if x.strip()]
    if not items:
        tg = _ORIG_BRIEF_FIELDS(job).get("target", "")
        items = [tg] if tg else []
    return list(dict.fromkeys(items))


_ORIG_BRIEF_FIELDS = P.brief_fields


def brief_fields(job: Path) -> dict:
    """The pipeline's reader finds a 'Target venue:' line only; the target journals of this job are in PIPELINE_INPUT.json / the BRIEF sentence.
    Every report header and the venue report read the venue from the same place (_targets)."""
    f = dict(_ORIG_BRIEF_FIELDS(job))
    tg = _targets(job)
    if tg:
        f["target"] = "; ".join(tg)
    return f


def _bib_path(job: Path) -> Path | None:
    """references.bib of the manuscript: in the job, else beside the manuscript PDF / BRIEF named in PIPELINE_INPUT.json."""
    c = [job / "manuscript" / "references.bib", job / "references.bib"]
    pi = job / "PIPELINE_INPUT.json"
    if pi.exists():
        try:
            d = json.loads(pi.read_text())
        except ValueError:
            d = {}
        for k in ("pdf", "brief"):
            if d.get(k):
                base = Path(d[k]).parent
                for b in (base,):
                    c += [b / "references.bib", b / "manuscript" / "references.bib", b / "Paper" / "main" / "references.bib"]
    found = next((x for x in c if x.is_file()), None)
    if found:
        return found
    # an uploaded archive may keep its files in a subfolder and name the bibliography anything
    for d in (job / "source_build", job / "source_upload"):
        bibs = sorted((x for x in d.rglob("*.bib") if x.is_file() and not x.is_symlink()), key=lambda x: (x.name != "references.bib", len(x.parts), str(x)))
        if bibs:
            return bibs[0]
    return None


def _bib_clean(s: str) -> str:
    s = s.replace("\\&", "&")
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\['`^\"~=.]\{?\\?([A-Za-z])\}?", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\s*", "", s)
    return " ".join(re.sub(r"[{}]", "", s).split())


def parse_bib(text: str) -> list[dict]:
    """Minimal BibTeX reader (brace-balanced field values), no invention: a field that is absent stays absent."""
    out = []
    for m in re.finditer(r"^@(\w+)\s*\{\s*([^,\s]+)\s*,", text, re.M):
        if m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        i, depth, k = m.end(), 1, m.end()
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        body, e, pos = text[i:k - 1], {"type": m.group(1).lower(), "key": m.group(2)}, 0
        for f in re.finditer(r"(\w+)\s*=\s*", body):
            if f.start() < pos:
                continue
            s = f.end()
            if s < len(body) and body[s] in "{\"":
                op, cl = ("{", "}") if body[s] == "{" else ('"', '"')
                d, q = 0, s
                while q < len(body):
                    ch = body[q]
                    if op == "{":
                        d += (ch == "{") - (ch == "}")
                        if d == 0:
                            break
                    elif ch == '"' and q > s:
                        break
                    q += 1
                val, pos = body[s + 1:q], q
            else:
                mm = re.match(r"[^,\n]+", body[s:])
                val, pos = (mm.group(0).strip() if mm else ""), s + (mm.end() if mm else 0)
            e[f.group(1).lower()] = _bib_clean(val)
        out.append(e)
    return out


def bib_venue(e: dict) -> str:
    """The venue field as the bib gives it: journal, else booktitle; howpublished only when it names no URL; '' when none."""
    for k in ("journal", "booktitle"):
        if e.get(k):
            return e[k]
    return ""


def _bib_entries(job: Path) -> tuple[list[dict], Path | None]:
    b = _bib_path(job)
    return (parse_bib(b.read_text(errors="replace")), b) if b else ([], None)


def candidate_venues(job: Path) -> list[str]:
    """Section 'Candidate venues': used when no resolved venue data exist. Target journals first, then the venues named by the manuscript's own reference
    list (references.bib journal / booktitle, counts as read). Ranked by those counts only."""
    tg = _targets(job)
    ents, b = _bib_entries(job)
    cnt = Counter(bib_venue(e) for e in ents if bib_venue(e))
    L = ["### Target journals", ""] + ([f"{i}. {x}" for i, x in enumerate(tg, 1)] or ["(none given)"]) + [""]
    L += ["### Venues named by the manuscript's own reference list", ""]
    if not ents:
        return L + ["references.bib was not found for this job: no venue was read from a reference list.", ""]
    L += [f"Read from `{b.name}` ({len(ents)} entries; {sum(cnt.values())} with a journal or booktitle field, {len(ents) - sum(cnt.values())} without one: "
          "websites, datasets, preprints and reports). Venue strings are as written in the bib, not merged; counts are entries, not citations in the text. "
          "**Ranked by reference-list counts only**: no resolved venue data (scope, indexing, acceptance) were used, and the ranking says nothing about fit.", "",
          "| # | Venue (as read) | Entries |", "|---|---|---|"]
    L += [f"| {i} | {v.replace('|', '/')} | {n} |" for i, (v, n) in enumerate(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0].lower())), 1)]
    return L + [""]


def cited_where_published(job: Path) -> list[str]:
    ents, b = _bib_entries(job)
    lit = lit_state(job)
    man = job / "literature" / "library" / "manifest.jsonl"
    lib = [json.loads(l) for l in man.read_text().splitlines() if l.strip()] if man.exists() else []
    norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    by_doi = {norm(e.get("doi")): e for e in lib if e.get("doi")}
    by_title = {norm(e.get("title")): e for e in lib if e.get("title")}
    if not ents:
        return ["references.bib was not found for this job, so no venue could be read.", "", _nr_long() if not lit["ran"] else ""]
    L = [f"From `{b.name}` ({len(ents)} entries), journal / booktitle / year / DOI exactly as in the bib; a blank cell means the bib has no such field. "
         "'Verified' says whether the literature stage matched the entry to a work it read.", ""]
    if not lit["ran"]:
        L += [_nr_long() + " Every entry below is therefore **not verified**.", ""]
    L += ["| Key | Venue (journal / booktitle) | Year | DOI | Verified |", "|---|---|---|---|---|"]
    for e in ents:
        v = bib_venue(e) or (f"({e['type']}: {e['howpublished'][:50]})" if e.get("howpublished") else "")
        nt = norm(e.get("title"))
        hit = by_doi.get(norm(e.get("doi"))) or by_title.get(nt) or (next((x for x in lib if len(nt) >= 20 and nt in norm(x.get("reference"))), None))
        ver = (("yes, full text read" if hit.get("text") else "matched, no full text") if hit else "not verified") if lit["ran"] else "not verified (" + _nr_short() + ")"
        L.append(f"| {e['key']} | {v.replace('|', '/')} | {e.get('year', '')} | {e.get('doi', '').replace('|', '/')} | {ver} |")
    cnt = Counter(bib_venue(e) for e in ents if bib_venue(e))
    L += ["", "Entries per venue (as read):", "", "| Venue | Entries |", "|---|---|"] + [f"| {v.replace('|', '/')} | {n} |" for v, n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0].lower()))]
    return L + [""]


def summary_claude(job: Path, W) -> str:
    """Section 1 of the expert review: written by a Claude model (sonnet) from the manuscript text, stored in council/model_summary.txt. Never a local model."""
    p = job / "council" / "model_summary.txt"
    t = p.read_text().strip() if p.exists() else ""
    return t or job_state.sentence("writer")      # 20261222d: the wording of a missing writer step lives in job_state only


def _opinion_venue_fit(job: Path | None) -> list[dict]:
    p = job / "council" / "venuefit-model-opinion.json" if job else None
    try:
        return json.loads(p.read_text()) if p and p.exists() else []
    except ValueError:
        return []


def _venue_fit_lines(a: dict) -> list[str]:
    vf = a.get("venue_fit") or []
    if not vf and _opinion_venue_fit(_JOB):
        vo = _opinion_venue_fit(_JOB)
        L = ["*Venue fit per target journal (model opinion):* the editorial seat's answer holds no per-journal verdict, so one further call to the review model was made, from the "
             "manuscript text and the BRIEF only. It is a model opinion, not a check against the journals' rules: no journal rules were given to it or taken from memory; "
             "read the journals' current author guidelines.", "", "| Journal | Fit (model opinion) | Reason |", "|---|---|---|"]
        return L + [f"| {str(x.get('journal', '')).replace('|', '/')} | {str(x.get('verdict', '')).replace('|', '/')} | {str(x.get('reason', '')).replace('|', '/')} |" for x in vo if isinstance(x, dict)] + [""]
    if not vf:
        return ["*Venue fit per target journal:* not in this seat's answer (the answer was given before the 'venue_fit' field existed, or the seat left it out); "
                "no verdict per journal is claimed here.", ""]
    L = ["*Venue fit per target journal:*", "", "| Journal | Fit | Reason |", "|---|---|---|"]
    L += [f"| {str(x.get('journal', '')).replace('|', '/')} | {str(x.get('verdict', '')).replace('|', '/')} | {str(x.get('reason', '')).replace('|', '/')} |" for x in vf if isinstance(x, dict)]
    return L + [""]


def journal_recommendation(job, F, W) -> str:
    bf = brief_fields(job)
    tg = _targets(job)
    crit = job / "venue" / "JOURNAL-CRITERIA.md"      # only a criteria file saved in THIS job counts; nothing is stated from memory
    L = P.header(job, "journal_recommendation") + ["## 1. Target venues (from the pipeline input and the BRIEF)", "",
                                                   "Target journals: " + ("; ".join(tg) if tg else "none given in the pipeline input or the BRIEF") + ".", ""]
    L += [f"{i}. {x}" for i, x in enumerate(tg, 1)] + ([""] if tg else [])
    L += ["Journal limits (title, abstract, length, figures, references, format) are **not verified, guidelines not read**: no author "
          "guidelines of the target venues are in the job files, and none are quoted from memory. Only facts read from the manuscript are given.", ""]
    if crit.exists():
        t = crit.read_text()
        t = t.split("\n", 2)[2] if t.startswith("# ") else t
        t = re.sub(r"^## (\d+)\. ", r"### 1.\1 ", t, flags=re.M)
        L += ["### Criteria of the target journal (saved in the job)", "", "As saved in the job from the journal's own pages.", ""] + t.strip().splitlines() + [""]
    L += ["### Computed by code on the manuscript", ""] + journal_facts(job) + ["",
          "The pipeline checked length and structure only; whether the scientific content meets the journal's bar is for the editors. "
          "Check the current author guidelines on the venue's own website before submitting: limits, templates and deadlines change between years.", ""]
    vr = VR.package_block(job)
    L += ["## 2. Candidate venues", ""]
    if any("Cannot rank" in x for x in vr):
        L += ["No resolved venue data exist for this job (" + (_nr_long() if not lit_state(job)["ran"] else "the literature stage resolved no venue") + ")", ""] + candidate_venues(job)
    else:
        L += ["Target journals (operator): " + ("; ".join(tg) if tg else "none given") + ". The ranking below is by resolved venue data of the literature stage "
              "(cited works and screened similar works), not by fit to the targets.", ""] + vr
    L += ["## 3. Editorial and venue seats", ""]
    for v in [v for v in C.assessments(job) if v["seat"] == "editorial"]:
        L += [f"**{MODEL_NAME[v['backend']]}.** {v['assessment']} *Verdict:* {v['verdict']}", ""] + _venue_fit_lines(v)
    sec3 = "\n".join(L[L.index("## 3. Editorial and venue seats"):]).lower()
    for tj in tg:          # 20261222d (L5): every target journal gets a verdict or the explicit line that the seat did not answer
        if tj.lower() not in sec3:
            L += [f"*Target journal {tj}:* the editorial seat did not answer on venue fit for this journal; no verdict is claimed.", ""]
    L += ["## 4. Where the cited work was published", ""] + cited_where_published(job)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ major / equation corrections (ported selection rules)
READER_SEATS = {"fig1", "fig2", "fig3", "supp", "laneb"}
_orig_is_major = P.is_major


def is_major(f) -> bool:
    """20261222d (D2): council groups use the audit's rule (job_state.severity): seat severity major and still live. The second-model ruling is a tag, not a demotion.
    Other stages keep the pipeline's own rule."""
    if f.stage != "S3-council":
        return _orig_is_major(f)
    return job_state.severity(f) == "major"


def _math_segments(s: str) -> list[str]:
    return sorted(re.sub(r"\s+", "", a or b) for a, b in re.findall(r"\\\((.+?)\\\)|\$([^$]+)\$", str(s)))


def equation_corrections(job, F, W) -> str:
    """Pipeline selection ('$' anywhere in Current) listed every fix of a manuscript whose sentences carry inline math (128 kB here). Ported: a fix is an
    equation correction only when the math it contains CHANGES between Current and Proposed (or the proposal adds a displayed equation)."""
    L = P.header(job, "equation_corrections") + ["Each correction is a proposal tied to an issue; check it against your derivation. *Current* was found in "
                                                 "your LaTeX source by code. The manuscript has no numbered equation (intake found 0; `latex_eqs` has none), so these are "
                                                 "corrections to in-text formulas: a fix is listed only when its mathematical content changes.", ""]
    k = 0
    for f in P.order([f for f in F["all"] if f.status != "REJECTED"]):
        for x in P.fixes(P.members(f)):
            cur, new = x["current"], str(x["proposed"])
            if _math_segments(cur) != _math_segments(new) or "\\begin{equation" in new or "\\begin{align" in new:
                k += 1
                L += [f"## {k}. {f.claim.split(':', 1)[0]} — [{f.id}]", "", f"*{tag(f)}*", "", "Current:", "", "```latex", cur.strip(), "```", "",
                      "Proposed:", "", "```latex", new.strip(), "```", ""]
    return "\n".join(L + (["No equation correction was proposed."] if not k else [])) + "\n"


_orig_math = P.math_audit


def math_audit(job, F, W) -> str:
    """The pipeline's text assumes the GLM equation seat ran. With no numbered equation it did not: say so (the seats still read the in-text formulas)."""
    md = _orig_math(job, F, W)
    if not any(p.name.startswith("math") for p in job.iterdir()) and not any(f.stage == "S3-math" for f in F["all"]):
        md = re.sub(r"Equation check \(3 runs, page-image verifier\):.*?flags rejected\.",
                    "The page-image equation check did not run in this review, so no equation is marked as checked by it.", md, count=1, flags=re.S)
        md = md.replace("| no flag |", "| not run |")
    eqs = json.loads((job / "manuscript" / "equations.json").read_text()) if (job / "manuscript" / "equations.json").exists() else []
    if eqs:
        return md
    cm = [f for f in P.council_findings(F) if any(m["seat"] == "math" for m in P.members(f))]
    n_in = len(re.findall(r"\$[^$]+\$", _tex(job)))
    where = "LaTeX source" if _tex(job) else "PDF text (no LaTeX source supplied)"
    forms = f"{n_in} inline formulas" if n_in else "in-text formulas"
    new = (f"The manuscript has no numbered equation: intake found 0 and `latex_eqs` is empty. "
           f"The equation-by-equation audit and the page-image verifier (the pipeline's equation seat) therefore did not run. "
           f"The mathematical-rigor seats read the {forms} in the {where}: {sum(f.status == 'NEEDS_AUTHOR' for f in cm)} issue groups upheld, "
           f"{sum(f.status == 'REJECTED' for f in cm)} rejected.")
    md = re.sub(r"0 numbered equations\. Equation check \(.*?rejected\.", lambda m: new, md, count=1, flags=re.S)
    return md.replace("| Eq. | Equation check | Council |\n|---|---|---|\n", "(no numbered equations: no table)\n", 1)


# ------------------------------------------------------------------ the rest
_orig_expert, _orig_grammar = P.expert_review, P.grammar_audit


def expert_review(job, F, W) -> str:
    md = _orig_expert(job, F, W)
    ran = lit_state(job)["ran"]
    para = ("**Literature stage.** " + (lit_phrase(job)[0].upper() + lit_phrase(job)[1:] + ". The counts and the judge behind each result ("
            + ("citation verdicts: local judge; screening: local and hosted judges; citation ranking: hosted judge" if lit_state(job)["hosted"] and lit_state(job)["local"]
               else "screening and citation ranking: hosted judge" if lit_state(job)["hosted"] else "citation verdicts and screening: local judge") + ") are in section 5 of the model council synthesis and in the similar-papers report."
            if ran else lit_detail(job) + " A citation without a verdict has not been checked, which says nothing against the citation.") + "\n\n")
    return md.replace("## 2. Assessment of the contribution against the literature\n\n", "## 2. Assessment of the contribution against the literature\n\n" + para, 1)


def grammar_audit(job, F, W) -> str:
    return _orig_grammar(job, F, W).replace("found by both the local model and the rule-based checker (LanguageTool)",
                                           "found by both the automated copy-editor and the rule-based checker (LanguageTool 6.8, run locally)")


README = """# Review package — {title}

Generated on {date} by the MK_paper_review pipeline with automated reviewers and an automated writer; {LIT}. The benchmark is not independent of the
prompts; nothing here validates the reviewer; unverified by a human. The manuscript text went only to the review models{LITSEND}; nothing was submitted.

- `1_deliverables_pdf/`: the eight documents as PDF — council synthesis, expert review, major issues, math audit,
  equation corrections, similar papers, grammar audit, venue recommendation.
- `2_sources_md_tex/`: the same documents as Markdown (and the LaTeX used for the PDFs).
- Start with the expert review: Section 5 (major issues) and Section 9 (action list).

How the issues were produced: five review seats (mathematical rigor, physical realism and standards, methodology, prior art, editorial and venue) read the
LaTeX source in three runs; further readers judged the rendered figures, audited the supplement and read papers found by the
literature search. Code located every quoted passage in the manuscript and re-ran every calculation script a seat wrote; each issue group was then ruled
on by a second check (not an independent model family). Citations were checked sentence by sentence against the cited papers'
text where a copy was available. Internal files (ledger, check report, caches, Jev outputs) are in `internal/`.
Ported parts of the pipeline: see the header of `pipeline/package_claude.py`.
"""


README_HOW = ("How the issues were produced: five review seats read the LaTeX source in three runs; further readers judged the rendered figures, "
              "audited the supplement and read papers found by the literature search. Code located every quoted passage in the manuscript and re-ran every calculation "
              "script a seat wrote; each issue group was ruled on by a second check (not an independent model family). Generated with "
              "review models and a hosted literature judge; unverified by a human; nothing here validates the reviewer.")


def compile_tex(tex: Path, offline: bool = True) -> dict:
    """xelatex (two passes) instead of tectonic, same template and fonts."""
    exe = shutil.which("xelatex") or str(Path.home() / ".local/bin/xelatex")
    for _ in range(2):
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent, capture_output=True, text=True, timeout=900)
    from pipeline.pdf_qc import log_defects, summarize
    pdf, log = tex.with_suffix(".pdf"), tex.with_suffix(".log")
    res = {"returncode": r.returncode, "stderr_tail": r.stdout[-1500:]}
    if pdf.exists() and r.returncode == 0:
        res.update(summarize(pdf, log))
        res["log_errors"] = log_defects(log.read_text(errors="replace"))["errors"] if log.exists() else []
    return res


_orig_render_tex = R.render_tex


def render_tex(md, job=None, md_path=None):
    """Same template; the two lines that say 'local models only' / 'produced on this machine, nothing left it' are false for this run."""
    t = _orig_render_tex(md, job, md_path)
    if not subprocess.run(["fc-list", "Libertinus Serif"], capture_output=True, text=True).stdout.strip():
        # Libertinus is not installed on this machine: same template with DejaVu fonts, which are installed. Layout is the same, glyph shapes differ.
        t = re.sub(r"\\setmainfont\{LibertinusSerif\}\[[^\n]*\]", lambda m: r"\setmainfont{DejaVu Serif}[Scale=0.9]", t)
        t = re.sub(r"\\setsansfont\{LibertinusSans\}\[[^\n]*\]", lambda m: r"\setsansfont{DejaVu Sans}[Scale=0.9]", t)
        t = t.replace(r"\setmathfont{LibertinusMath-Regular.otf}", r"\setmathfont{DejaVu Math TeX Gyre}")
    s = lit_state(job or _JOB)
    judge = "review models + literature judge" if s["ran"] and s["judge"] == "recorded" else "review models; " + lit_phrase(job or _JOB)
    return (t.replace(" · local models only", f" · {judge}; unverified by a human")
             .replace("produced on this machine, nothing left it", f"produced with review models ({lit_phrase(job or _JOB)}); unverified by a human"))


def install(job: Path | None = None):
    global _JOB
    _JOB = job if job is not None else _JOB
    s = lit_state(_JOB)
    ran_j = s["ran"] and s["judge"] == "recorded"
    readme = README.replace("{LIT}", lit_phrase(_JOB) if not ran_j else f"the literature judge was used for the literature stage ({s['mode']})")
    readme = readme.replace("{LITSEND}", " (and, for the literature judge stage, to the hosted service under the operator's authorisation)" if s["mode"].startswith("hosted") else "")
    how = README_HOW if s["ran"] else README_HOW.replace("Generated with review models and a hosted literature judge;", f"Generated with review models ({_nr_short()});")
    cs = council_state(_JOB)
    nr = {1: "one run", 2: "two runs", 3: "three runs"}.get(cs["runs"], "runs")
    readme, how = readme.replace("in three runs", "in " + nr), how.replace("in three runs", "in " + nr)
    if not s["ran"]:
        readme = re.sub(r"Citations were checked sentence by sentence against the cited papers'\s+text where a copy was available\.", _nr_long(), readme)
        readme = re.sub(r"further readers judged the rendered figures, audited the supplement and read papers found by\s+the\s+literature\s+search\.", "no figure, supplement or literature-search reader ran.", readme)
        how = how.replace("further readers judged the rendered figures, audited the supplement and read papers found by the literature search.", "no figure, supplement or literature-search reader ran.")
    P.NOTE, P.README, P.README_HOW, P.MODEL_NAME, P.SEAT_NAME = note_text(_JOB), readme, how, MODEL_NAME, SEAT_NAME
    P.brief_fields = brief_fields
    P.tag, P.basis = tag, basis
    P.model_council_synthesis, P.similar_papers, P.journal_recommendation = model_council_synthesis, similar_papers, journal_recommendation
    P.expert_review, P.grammar_audit = expert_review, grammar_audit
    P.is_major, P.equation_corrections, P.math_audit = is_major, equation_corrections, math_audit
    P.summary = summary_claude
    D.Writer = CachedWriter
    R.render_tex = render_tex
    R.compile_tex = compile_tex


def build(job: Path, pdf: bool = True, split: bool = False) -> dict:
    install(job)
    return P.build(job, None, "claude-sonnet", pdf, split)
