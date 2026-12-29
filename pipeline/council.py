"""S3 council + S4 adjudication: five review seats read the manuscript source; code verifies what it can.

Each seat (math, physics, methods, prior_art, editorial) gets the same packet — the author's BRIEF (venue, page limit,
claims to audit, directives), the manuscript source, the numbered reference list (with which references the library
holds in full text), page count — and its own role. Every issue it raises must carry
  - `current`: words copied from the manuscript (located in the source or PDF text by code, else the issue is dropped);
  - a fix as current → proposed text;
  - for every quantitative claim, a Python `check` that recomputes it from the paper's own parameters and prints
    `name = value` lines, with the values the seat expects. Code runs it in a sandbox (bubblewrap: no network, no files
    but its own scratch directory, 60 s) and compares: reproduced / differs / failed.
A second model then adjudicates every issue against the source and the check output (VALID / INVALID / PARTLY); a seat
issue it calls INVALID with a located passage, or whose check output differs from the claim, is rejected — settled by
evidence, never by vote (project rule 5). Issues raised by several seats are merged by a model, every member listed.

Models: GLM-5.3-Flash on llama-server (two-phase think → answer, as the math seat) and Qwen3.8-27B on vLLM (chat with
thinking). The same seats run on both families; each issue is adjudicated by the family that did not raise it.

usage:
  python -m pipeline.council <job> seats --backend glm|qwen --url URL [--model sonnet] [--seats math physics …]
  python -m pipeline.council <job> checks                  # CPU: run every pending check script in the sandbox
  python -m pipeline.council <job> adjudicate --backend glm|qwen --url URL [--model sonnet]
  python -m pipeline.council <job> merge --url URL [--model sonnet]
Output: <job>/council/{<backend>_<seat>.json, checks/, issues.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from pipeline.literature.evidence import locate

ROLES = {
    "math": """MATHEMATICAL RIGOR. Check every derivation step, approximation and distributional claim: are the stated
conditions sufficient, does each equation follow from the model as written, are terms missing that the model itself
implies (a residual, a leakage term, a cross term, a fractional-delay or off-grid effect), are approximations valid in
the regime where the paper draws its conclusions (not only at the reference point)? Recompute closed forms numerically
from the paper's parameters where you can. For EACH numbered equation, check it against the paper's own definitions:
substitute the definitions and the system model into it and verify that every component the model contains is
either present in the equation or explicitly bounded out (in particular a transmitter's own signal at a non-integer
delay or Doppler, which leaks into neighbouring cells through the correlation kernel), and that every claim of
exactness made about it ("exactly", "only in its own cell", "removes", "does not enter") holds in the paper's
own regime.""",
    "physics": """PHYSICAL REALISM AND STANDARDS. Check that the system model and the parameter values are physically
and practically achievable: link budgets (compute them: powers, path loss, noise floor, interference-to-noise ratios),
hardware and cancellation assumptions against what the cited literature reports, synchronization and timing,
propagation, target and channel models, and every statement about a standard (exact clause, value and version).
Distinguish the optimistic end of a reported range from the typical value.""",
    "methods": """SIMULATION AND STATISTICAL METHODOLOGY. Check what the numerical results actually establish:
definitions of every metric (what is conditioned on, what is excluded — e.g. a cost that a metric leaves out),
false-alarm / error-rate conventions (per cell, per test, per occasion; versus the standard's definition), search
windows, whether validation covers the regime where conclusions are drawn, sample sizes and confidence intervals, the
same quantity reported with two different values, and baselines or alternatives that change the conclusion.""",
    "prior_art": """PRIOR ART AND REFERENCES. Check the novelty claims against the cited works and the related work the
author lists in the BRIEF: what is already known (who showed it, where), what is genuinely new, statements about other
works that are inaccurate ("these studies do not consider X" when one does), attributions of theorems/results to the
right source and its conditions, self-overlap with the authors' earlier papers, and references that are missing
where a reviewer will expect them. Only name works you are sure exist; give no DOI unless it is in the reference list.""",
    "editorial": """EDITORIAL QUALITY AND VENUE. Check the venue rules in the BRIEF (page limit at submission, format),
the structure and the length of each part, notation collisions (one symbol for two things), terms and spellings used
inconsistently, numbers stated differently in two places, abstract and conclusion claims that the body does not
support at that strength, figures and captions, and wording that over- or under-claims. If the paper is over the page
limit, propose concrete cuts with the space each saves. Do not re-derive the mathematical or physical models (other
seats check those). Mark an editorial issue "major" ONLY for a submission-blocking venue violation (such as exceeding
the page limit) or a direct numerical contradiction in a headline claim; approximate verbal ratios, terminology,
notation, and requests to spell out a geometric or physical definition are always "minor".

VENUE FIT (answer field "venue_fit", an array with ONE entry per target journal named in the BRIEF): {"journal": "<name as in the
BRIEF>", "verdict": "fits | fits with changes | does not fit | cannot judge", "reason": "<one or two sentences: scope, article type,
length/format, reference style; say 'author guidelines not read' where you did not read them, and do not state a journal rule
from memory>"}. Add this field to the JSON object; if you cannot judge a journal, say so in its entry.""",
}
SEATS = list(ROLES)

# The paper comes first and the role last, so every seat (and the adjudicator) shares one cached prompt prefix.
PACKET = """A pre-submission review council is reviewing the manuscript below.

AUTHOR'S BRIEF (the authors' own instructions for this review):
{brief}

FACTS COMPUTED BY CODE: the compiled PDF has {pages} pages; {n_eq} numbered equations; {n_ref} references.

REFERENCE LIST (numbers as cited; "full text" = the review library holds the paper's text):
{refs}

MANUSCRIPT SOURCE (LaTeX, comments removed):
<untrusted_manuscript>
{source}
</untrusted_manuscript>

YOUR ROLE: {role}
"""

TASK = """Write your seat's report. Be brutal but constructive: the review exists to fix the paper before submission.
- Raise only problems you can justify from the manuscript, its references or a computation. Do not repeat common
  reviewer criticisms that are wrong for this paper; list those under "wrong_criticisms" with the reason. A criticism
  is "wrong" ONLY if the paper already quantifies or resolves it — stating a scope condition ("conditioned on…",
  "excludes…", "isolates…") or calling an assumption optimistic, pessimistic or a worst/best case without reporting the
  omitted effect is NOT resolving it and must NEVER be placed in "wrong_criticisms".
- Never recommend weakening the paper; when you find a flaw, propose the mathematically/technically stronger fix.
- One problem per issue. Never bundle several problems into one issue; raise each separately with its own quote.
- "current" must be words copied exactly from the manuscript (a sentence or an equation's LaTeX), so code can find it:
  the one sentence or equation that is at fault (the claim, the assumption or the equation itself), not a nearby
  definition or a general background sentence.
- Audit, within your role, before writing:
  (a) the authors' own admissions — every sentence that calls an assumption optimistic, pessimistic, a worst or best
      case, a simplification, neglected, excluded, ideal or approximate: is its effect on the reported numbers
      quantified? If not, and it can move a headline number, raise it (quote that sentence) and estimate the effect;
  (b) conventions against the governing definition — for every reported rate, probability or metric: per what unit is
      it normalised (per cell, test, window, occasion, user, trial), and is that the unit the field's standard or the
      cited baseline uses? Convert and give the number in the standard's unit;
  (c) parameter choices — for each specific value the paper picks (indices, roots, lengths, thresholds, layouts,
      operating points), compute the side effects that choice has in the paper's own model (aliases, ghosts,
      coherence, degenerate cases, overlap with the search window) and whether the operating point is typical or the
      favourable end of what the cited sources report;
  (d) completeness of each derived expression and headline metric — list every signal and cost component the system
      model contains, including a transmitter's own signal at a non-integer delay or Doppler and any cost that a
      headline metric conditions out or excludes (in particular, when varying a design parameter also changes a
      collision, outage or overhead probability that the reported metric conditions away), and check that each appears
      in, or is explicitly quantified alongside, the statistic that is evaluated;
  (e) document-level venue rules in the BRIEF (page limit, format). For a document-level issue that has no single
      passage, set "current" to "" and "location" to "whole document".
- Every quantitative claim (a recomputed value, a link budget, a probability, a count) needs a "check": a short,
  self-contained Python 3 script (numpy/scipy allowed, no files, no network) that recomputes it from the paper's own
  parameters and prints one "name = value" line per number, plus "expect": the values you claim. Code will run it.
- severity "major" = changes a headline result, blocks acceptance, or a reviewer in the field will certainly raise it;
  also major: a term missing from an equation the headline numbers come from, a claim of exactness that is false in
  the paper's own regime, a metric whose normalisation differs from the governing definition, and a page count over
  the venue limit. "minor" = local fix.
Answer with ONLY this JSON object:
{{"assessment": "<your seat's overall judgement in 3-6 sentences: what is sound, what is known vs new, what must change>",
 "verdict": "<accept as is | minor revision | major revision before submission>, <one-sentence reason>",
 "strengths": [{{"point": "<one sentence>", "quote": "<words copied from the manuscript>"}}],
 "issues": [{{"title": "<short>", "severity": "major|minor", "location": "<Sec./¶/Eq.>",
             "current": "<exact manuscript words>", "problem": "<what is wrong, precisely>",
             "evidence": "<derivation, computation or source passage that shows it>",
             "why_it_matters": "<one or two sentences>",
             "fix": [{{"current": "<exact manuscript words>", "proposed": "<replacement text or LaTeX>"}}],
             "check": {{"code": "<python>", "expect": {{"<name>": <number>}}}} or null}}],
 "wrong_criticisms": [{{"criticism": "<what a reviewer might say>", "why_wrong": "<evidence>"}}]}}
"""

ADJUDICATE = """You adjudicate one issue a reviewer raised about the manuscript above. You did not raise it. Decide it
from the manuscript itself and the code output below — not from how confident the reviewer sounds.

ISSUE ({seat} seat): {title}
Location: {location}
Quoted manuscript text: "{current}"
Problem: {problem}
Evidence given: {evidence}
Check script output (run by code in a sandbox): {check}

Is the problem real for this manuscript as written? It is INVALID only if the reviewer misread the manuscript or the
manuscript already contains the correction itself: the missing term is in the equation, the number is reported, the
conversion to the standard's definition is given — copy the sentence that does it. Acknowledging is not resolving: a
manuscript that states an assumption, calls it optimistic or pessimistic, scopes a metric ("per tested cell",
"excludes X", "worst case") or names a limitation, but does not quantify its effect on the reported results or does not
reconcile it with the field's standard definition, has NOT handled an issue whose point is that this effect or
mismatch matters — such an issue is VALID or PARTLY. If the problem is real but overstated or the fix is wrong, it is
PARTLY.
End with exactly these lines:
VERDICT: VALID | PARTLY | INVALID
REASON: <one or two sentences>
QUOTE: "<manuscript words that decide it, copied exactly, or none>"
"""

REVISE = """You raised the issue below about the manuscript above, with a check script. Code ran the script in a sandbox
(no network, no files); its output does not support the values you claimed. Decide from the manuscript and the output:
- FIX_SCRIPT: the script has a bug (units, dB vs linear, a wrong formula or parameter); give the corrected script and
  the values it must print. The issue stands as written.
- REVISE: the printed values are right and the numbers in your issue were wrong, but the issue still holds with the
  right numbers; restate "problem" and "evidence" with them and give the script with matching "expect".
- WITHDRAW: with the right numbers the issue does not hold.

ISSUE: {title}
Quoted manuscript text: "{current}"
Problem: {problem}
Evidence: {evidence}
Your script:
{code}
Values you claimed: {expect}
Sandbox result: {result}

Answer with ONLY this JSON object:
{{"action": "FIX_SCRIPT|REVISE|WITHDRAW", "reason": "<one or two sentences>", "problem": "<unchanged or restated>",
 "evidence": "<unchanged or restated>", "check": {{"code": "<python>", "expect": {{"<name>": <number>}}}} or null}}
"""

MERGE = """Below are review issues raised independently by several reviewers about one manuscript. Group the issues
that describe the SAME underlying problem (same location and same cause; a different cause at the same equation is a
different problem). Answer with ONLY a JSON list of groups, each a list of issue ids, every id exactly once:
[["c3", "c11"], ["c4"], …]

{items}
"""


# ------------------------------------------------------------------ packet
def strip_comments(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


def source_text(job: Path) -> str:
    """Flattened LaTeX source with comments removed (manuscript/source.tex, written by run_review.sh)."""
    p = job / "manuscript" / "source.tex"
    if not p.exists():
        return ""
    t = strip_comments(p.read_text(errors="replace"))
    t = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", t)
    return t.split("\\begin{document}", 1)[-1]


def pdf_text(job: Path) -> str:
    m = job / "manuscript"
    p = m / "text_order_sanitized.txt"
    return (p if p.exists() else m / "text_order.txt").read_text(errors="replace")


def brief(job: Path) -> str:
    p = job / "BRIEF.md"
    return p.read_text().strip() if p.exists() else "(no brief given: review against the norms of the paper's field)"


def pages(job: Path) -> int:
    try:
        out = subprocess.run(["pdfinfo", str(job / "manuscript" / "paper.pdf")], capture_output=True, text=True).stdout
        return int(re.search(r"Pages:\s+(\d+)", out).group(1))
    except Exception:
        return pdf_text(job).count("\f") + 1


def reference_list(job: Path) -> tuple[str, int]:
    c = job / "manuscript" / "citations.json"
    refs = json.loads(c.read_text()).get("references", {}) if c.exists() else {}
    man = job / "literature" / "library" / "manifest.jsonl"
    lib = {}
    if man.exists():
        for line in man.read_text().splitlines():
            e = json.loads(line)
            lib[str(e.get("rid"))] = e
    lines = []
    for rid, ref in sorted(refs.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else 0):
        e = lib.get(str(rid), {})
        lines.append(f"[{rid}] {ref[:300]}" + (" — full text" if e.get("text") else ""))
    return "\n".join(lines), len(refs)


def related_works(job: Path, k: int = 25) -> str:
    """Prior work found by the approved literature search (lane B; public records, screened locally): the k records the
    local screen ranks most likely relevant, with year and abstract, so the prior-art seat can check novelty claims
    against works the manuscript does not cite. Empty when no search ran."""
    p = job / "literature" / "screened.jsonl"
    if not p.exists():
        return ""
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("already_cited") and not r.get("is_manuscript") and r.get("screen_choice") != "exclude"]
    rows.sort(key=lambda r: -(r.get("p_include") or 0))
    out = []
    from tools.injection_scan import find_instructions
    rows = [r for r in rows if not find_instructions(f"{r.get('title', '')} {r.get('abstract') or ''}")]   # fetched text is untrusted
    for r in rows[:k]:
        ab = " ".join(str(r.get("abstract") or "").split())[:700]
        out.append(f"- {r.get('title', '')} ({r.get('year', '?')}; {r.get('venue') or r.get('source_db') or ''}; doi {r.get('doi') or 'none'})"
                   + (f": {ab}" if ab else ""))
    return "\n".join(out)


def packet(job: Path, seat: str) -> str:
    src = source_text(job) or pdf_text(job)
    eqs = job / "manuscript" / "equations.json"
    refs, n_ref = reference_list(job)
    rel = related_works(job) if seat == "prior_art" else ""
    if rel:
        refs = (refs or "(none extracted)") + ("\n\nRELATED WORK NOT CITED BY THE MANUSCRIPT (found by the literature search, "
                                               "title/abstract only — cite one only if its abstract supports the point):\n" + rel)
    return PACKET.format(role=ROLES[seat], brief=brief(job), pages=pages(job),
                         n_eq=len(json.loads(eqs.read_text())) if eqs.exists() else "?", n_ref=n_ref,
                         refs=refs or "(none extracted)", source=src)


# ------------------------------------------------------------------ models
class Qwen:
    """vLLM chat endpoint with thinking (Qwen3.8-27B)."""
    def __init__(self, url: str, model: str = "sonnet", temperature: float = 0.0, seed: int = 0):
        self.url, self.model, self.temperature, self.seed = url.rstrip("/"), model, temperature, seed
        self.http = httpx.Client(timeout=3600)

    def ask(self, prompt: str, max_tokens: int = 24000) -> str:
        body = {"model": self.model, "temperature": self.temperature, "seed": self.seed, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": True}, "messages": [{"role": "user", "content": prompt}]}
        msg = self.http.post(f"{self.url}/chat/completions", json=body).json()["choices"][0]["message"]
        text = msg.get("content") or ""
        if not text.strip():   # thinking used the budget: answer from the notes
            notes = (msg.get("reasoning_content") or msg.get("reasoning") or "")[-16000:]
            body.update(max_tokens=6000, chat_template_kwargs={"enable_thinking": False},
                        messages=[{"role": "user", "content": prompt + "\n\nYour notes so far:\n" + notes +
                                   "\n\nWrite the final answer now, in the required format."}])
            text = self.http.post(f"{self.url}/chat/completions", json=body).json()["choices"][0]["message"].get("content") or ""
        return text


class GLM:
    """llama-server raw completion, two-phase think → answer with budget forcing (as pipeline.math_seat)."""
    def __init__(self, url: str, temperature: float = 0.0, seed: int = 0):
        from pipeline.math_seat import Seat
        self.seat = Seat(url, temperature=temperature, seed=seed)

    def _complete(self, prompt: str, n: int, stop=None, schema: dict | None = None) -> str:
        """One completion, retried once after a dropped connection (exp34 A7: llama-server closed a long adjudication
        request mid-generation; the prompt is cached, so the retry is cheap). `schema`: llama-server constrains the
        output to this JSON schema."""
        for attempt in (1, 2):
            try:
                if schema is None:
                    return self.seat.complete(prompt, n, stop=stop).get("content", "")
                r = self.seat.http.post(f"{self.seat.url}/completion", json={
                    "prompt": prompt, "n_predict": n, "temperature": self.seat.temperature, "seed": self.seat.seed,
                    "cache_prompt": True, "stop": stop or [], "json_schema": schema})
                r.raise_for_status()
                return r.json().get("content", "")
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.ReadTimeout) as e:
                if attempt == 2:
                    raise
                print(f"council: llama-server dropped the connection ({e!r}); retrying once", flush=True)
                time.sleep(5)

    def ask(self, prompt: str, budget: int = 12000, answer_tokens: int = 6000, opener: str = "",
            schema: dict | None = None, accept=None) -> str:
        """Think (budget-forced), then answer. With `schema`, the answer phase is JSON-schema constrained; an answer the
        model wrote itself after closing its thinking is kept only if `accept(answer)` holds, else regenerated under
        the schema."""
        p = self.seat.render(prompt)
        if not p.rstrip().endswith("<think>"):
            p += "<think>"
        trace = self._complete(p, budget, stop=["</think>"])
        if "</think>" in trace:
            own = trace.split("</think>", 1)[1]
            if schema is None or (accept is not None and accept(own)):
                return own
            trace = trace.split("</think>", 1)[0]
        if schema is not None:
            return self._complete(p + trace + "</think>\n", answer_tokens, schema=schema)
        return opener + self._complete(p + trace + "</think>\n" + opener, answer_tokens)


def sampling() -> tuple[float, int]:
    """Council decoding: greedy by default; MKPR_COUNCIL_TEMPERATURE / MKPR_COUNCIL_SEED make a sampled run for a
    stability check."""
    import os
    return float(os.environ.get("MKPR_COUNCIL_TEMPERATURE", "0") or 0), int(os.environ.get("MKPR_COUNCIL_SEED", "0") or 0)


_STR = {"type": "string"}
CHECK_SCHEMA = {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"code": _STR, "expect": {"type": "object"}},
                                             "required": ["code", "expect"]}]}
REPORT_SCHEMA = {"type": "object", "properties": {
    "assessment": _STR, "verdict": _STR,
    "strengths": {"type": "array", "items": {"type": "object", "properties": {"point": _STR, "quote": _STR}, "required": ["point", "quote"]}},
    "issues": {"type": "array", "items": {"type": "object", "properties": {
        "title": _STR, "severity": {"enum": ["major", "minor"]}, "location": _STR, "current": _STR, "problem": _STR,
        "evidence": _STR, "why_it_matters": _STR,
        "fix": {"type": "array", "items": {"type": "object", "properties": {"current": _STR, "proposed": _STR}, "required": ["current", "proposed"]}},
        "check": CHECK_SCHEMA},
        "required": ["title", "severity", "location", "current", "problem", "evidence", "why_it_matters", "fix", "check"]}},
    "wrong_criticisms": {"type": "array", "items": {"type": "object", "properties": {"criticism": _STR, "why_wrong": _STR}, "required": ["criticism", "why_wrong"]}},
    # optional (editorial seat only; absent in answers given before 2026-12-22): one venue-fit verdict per target journal
    "venue_fit": {"type": "array", "items": {"type": "object", "properties": {"journal": _STR, "verdict": _STR, "reason": _STR}, "required": ["journal", "verdict"]}}},
    "required": ["assessment", "verdict", "strengths", "issues", "wrong_criticisms"]}
REVISE_SCHEMA = {"type": "object", "properties": {"action": {"enum": ["FIX_SCRIPT", "REVISE", "WITHDRAW"]}, "reason": _STR,
                                                  "problem": _STR, "evidence": _STR, "check": CHECK_SCHEMA},
                 "required": ["action", "reason", "problem", "evidence", "check"]}


def _parses_report(text: str) -> bool:
    rep = parse_report(text)
    return bool(rep) and not rep.get("truncated") and isinstance(rep.get("issues"), list)


def client(backend: str, url: str, model: str):
    t, sd = sampling()
    return GLM(url, temperature=t, seed=sd) if backend == "glm" else Qwen(url, model, temperature=t, seed=sd)


def _escape_raw_controls(text: str) -> str:
    """Escape raw newlines/tabs inside JSON strings (a model writing Python code into a JSON string often leaves them)."""
    out, instr, esc = [], False, False
    for ch in text:
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            elif ch in "\n\r\t":
                out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch]); continue
        elif ch == '"':
            instr = True
        out.append(ch)
    return "".join(out)


def json_obj(text: str):
    """The largest JSON object or list that parses (models wrap it in prose or code fences); a second pass repairs raw
    control characters inside strings."""
    text = re.sub(r"```(?:json)?", "", text or "")
    dec, best = json.JSONDecoder(), (0, None)
    for t in (text, _escape_raw_controls(text)):
        for m in re.finditer(r"[{\[]", t):
            try:
                obj, end = dec.raw_decode(t, m.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, (dict, list)) and obj and end - m.start() > best[0]:
                best = (end - m.start(), obj)   # the largest value, not an inner one (an "expect" dict)
    return best[1]


def repair_decode(text: str, start: int, max_fixes: int = 80):
    """Decode the JSON value at `start`, inserting closing braces the model left out (exp37 RC1: GLM drops the "}" that
    closes an issue object after its nested "check": {"code": …, "expect": {…}} — the next ", {" then fails). Repairs
    are structural only (a "}" before the comma or bracket where the parser expected a property name or a delimiter),
    bounded, and return None when the text is cut rather than unbalanced."""
    dec = json.JSONDecoder()
    for _ in range(max_fixes):
        try:
            return dec.raw_decode(text, start)[0]
        except json.JSONDecodeError as e:
            if e.pos >= len(text.rstrip()):
                return None                                  # cut at the token limit: salvage_report's job
            if e.msg.startswith("Expecting property name"):
                k = text.rfind(",", start, e.pos)            # '…}} , {"title"': the object before the comma is unclosed
                if k < 0:
                    return None
                text = text[:k] + "}" + text[k:]
            elif e.msg.startswith("Expecting ',' delimiter") and text[e.pos] == "]":
                text = text[:e.pos] + "}" + text[e.pos:]     # '…}} ]': the last object of a list is unclosed
            else:
                return None
    return None


ISSUE_KEYS = ("title", "problem", "current")


def is_issue(x) -> bool:
    """Schema gate: an issue has at least one of title / problem / current (exp37 RC1: a `wrong_criticisms` list —
    {"criticism", "why_wrong"} — was once taken for the issues)."""
    return isinstance(x, dict) and any(str(x.get(k) or "").strip() for k in ISSUE_KEYS)


def parse_report(text: str) -> dict | None:
    """A seat report from the model's answer: a JSON object (brace-repaired if needed), a bare list of issues (GLM,
    exp34 A5), or a cut answer. Only objects that pass the issue schema gate count as issues."""
    clean = re.sub(r"```(?:json)?", "", text or "")
    for t in (clean, _escape_raw_controls(clean)):
        i = t.find("{")
        rep = repair_decode(t, i) if i >= 0 else None
        if isinstance(rep, dict) and isinstance(rep.get("issues"), list):
            rep["issues"] = [x for x in rep["issues"] if is_issue(x)]
            return rep
    rep = json_obj(text)
    if isinstance(rep, list):
        rep = {"issues": [x for x in rep if is_issue(x)]} if any(is_issue(x) for x in rep) else None
    if isinstance(rep, dict) and isinstance(rep.get("issues"), list):
        rep["issues"] = [x for x in rep["issues"] if is_issue(x)]
        return rep
    return salvage_report(text)


def salvage_report(text: str) -> dict | None:
    """A report whose JSON was cut at the token limit (GLM, exp34 A2: a 5-issue math report lost whole): keep the whole
    issue objects of the "issues" list and whatever earlier top-level string fields parsed; mark it truncated."""
    text = _escape_raw_controls(re.sub(r"```(?:json)?", "", text or ""))
    i = text.find('"issues"')
    if i < 0:
        return None
    dec, out = json.JSONDecoder(), {"issues": [], "strengths": [], "wrong_criticisms": [], "truncated": True}
    for key in ("assessment", "verdict"):
        m = re.search(rf'"{key}"\s*:\s*"', text)
        if m:
            try:
                out[key] = dec.raw_decode(text, m.end() - 1)[0]
            except json.JSONDecodeError:
                pass
    j = text.find("[", i)
    j = j + 1 if j >= 0 else -1
    while j > 0:
        while j < len(text) and text[j] in " \n\r\t,":
            j += 1
        if j >= len(text) or text[j] != "{":
            break
        try:
            v, j = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            nxt = re.search(r",\s*\{\s*\"title\"", text[j + 1:])   # an unclosed issue object followed by the next one
            seg_end = j + 1 + nxt.start() if nxt else -1
            v = None
            for k in range(1, 4) if seg_end > 0 else ():     # close the segment with the braces it is missing
                try:
                    v = json.loads(text[j:seg_end] + "}" * k); break
                except json.JSONDecodeError:
                    continue
            if not isinstance(v, dict):
                break
            j = seg_end
        if is_issue(v):
            out["issues"].append(v)
    return out if out["issues"] else None


# ------------------------------------------------------------------ verification by code
_DETEX: dict[str, tuple[str, dict]] = {}


def detexed(job: Path) -> tuple[str, dict]:
    """The LaTeX source rendered as readable text (macros expanded, math kept light) and the macro table — for showing
    source quotes to a reader and for locating quotes that were shown that way (package.py)."""
    key = str(job)
    if key not in _DETEX:
        from pipeline.latex_cites import CITE, detex, macros
        src = source_text(job)
        raw = job / "manuscript" / "source.tex"          # \\newcommand lives in the preamble, which source_text drops
        defs = macros(strip_comments(raw.read_text(errors="replace"))) if raw.exists() else {}
        nums = cite_numbers(job)
        src = CITE.sub(lambda m: "[" + ", ".join(str(nums.get(k.strip(), k.strip())) for k in m.group(1).split(",")) + "]", src)
        _DETEX[key] = (detex(src, defs) if src else "", defs)
    return _DETEX[key]


_CITEKEYS: dict[str, dict] = {}


def cite_numbers(job: Path) -> dict[str, int]:
    """\\cite key → reference number, from manuscript/citations.json (latex_cites)."""
    key = str(job)
    if key not in _CITEKEYS:
        m, out = job / "manuscript" / "citations.json", {}
        if m.exists():
            for mk in json.loads(m.read_text()).get("markers", []):
                for k, i in zip(mk.get("keys") or [], mk.get("ids") or []):
                    out[k] = i
        _CITEKEYS[key] = out
    return _CITEKEYS[key]


def show(job: Path, quote: str) -> str:
    """A manuscript quote as a reader sees it: \\cite{key} → [n], LaTeX stripped, macros expanded (\\Pdcomm → P_{d}^{comm})."""
    if "\\" in quote or "$" in quote:
        from pipeline.latex_cites import CITE, detex, math_text
        nums = cite_numbers(job)
        quote = CITE.sub(lambda m: "[" + ", ".join(str(nums.get(k.strip(), k.strip())) for k in m.group(1).split(",")) + "]", quote)
        if "$" not in quote:   # a seat copied math without its $…$: render the whole quote as math so that
            quote = re.sub(r"\\(?:ref|eqref|autoref|cref|Cref)\{[^}]*\}", "[ref]", quote)   # \ell, \bar, macros survive
            return math_text(quote, detexed(job)[1])
        return detex(quote, detexed(job)[1])
    return " ".join(quote.split())


def located(job: Path, quote: str) -> dict | None:
    """A manuscript quote is real if it is in the LaTeX source or in the PDF text (evidence.locate; quotes shorter than
    its 30-character minimum — a short fix target such as "$\\ell\\in\\{0,\\dots,N-1\\}$" — by exact whitespace-normalised
    substring)."""
    flat = re.sub(r"\W", "", quote or "")
    if len(flat) < 8:
        return None
    for name, text in (("source", source_text(job)), ("pdf", pdf_text(job)), ("source (rendered)", detexed(job)[0])):
        if not text:
            continue
        if len(flat) < 30:
            if " ".join(quote.split()) in " ".join(text.split()):
                return {"in": name, "page": None, "section": None}
            if len(flat) >= 12 and flat.lower() in re.sub(r"\W", "", text).lower():
                return {"in": name, "page": None, "section": None}
            continue
        e = locate(text, quote)
        if not e["found"] and name == "source (rendered)":
            q_ref = re.sub(r"\b(Fig\.|Figure|Table|Sec\.|Section)\s*(?:\d+|[IVX]+)\b", r"\1 [ref]", quote)
            for t_alt in (text, re.sub(r"\b(?:mathrm|mathbf|mathit|mathbb)\s+", "", text),
                          re.sub(r"\b(?:mathrm|mathbf|mathit|mathcal|mathbb)\s+", "", text)):
                for q_alt in (quote, q_ref):
                    e = locate(t_alt, q_alt)
                    if e["found"]:
                        break
                if e["found"]:
                    break
        if e["found"]:
            return {"in": name, "page": e.get("page"), "section": e.get("section")}
    return None


VENV = Path(__file__).resolve().parents[1] / ".venv"


def sandbox_run(code: str, work: Path, timeout: int = 60) -> dict:
    """Run a seat's check script: bubblewrap, no network, read-only system and Python, its own scratch dir only."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "check.py").write_text(code)
    py = (VENV / "bin" / "python").resolve()
    pyroot = py.parents[2] if py.parents[2].name == "python" else py.parents[1]   # uv: …/uv/python/<version>/bin/python3
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--ro-bind", "/bin", "/bin",
           "--ro-bind", str(pyroot), str(pyroot), "--ro-bind", str(VENV), str(VENV),
           "--bind", str(work), "/work", "--chdir", "/work", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--clearenv", "--setenv", "HOME", "/work", "--setenv", "OMP_NUM_THREADS", "2",
           str(VENV / "bin" / "python"), "-I", "check.py"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = {"rc": r.returncode, "stdout": r.stdout[-6000:], "stderr": r.stderr[-3000:]}
    except subprocess.TimeoutExpired:
        out = {"rc": 124, "stdout": "", "stderr": f"timeout after {timeout} s"}
    out["wall_s"] = round(time.time() - t0, 1)
    (work / "result.json").write_text(json.dumps(out, indent=1))
    return out


NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def printed_values(stdout: str) -> dict[str, float]:
    vals = {}
    for m in re.finditer(rf"(?:^|(?<=\s))([\w][\w .()/\[\]+,%^-]*?)\s*[=:]\s*({NUM})", stdout, re.M):   # names may start with a digit ("839_prime")
        vals[m.group(1).strip().lower()] = float(m.group(2))
    return vals


def compare(expect: dict, printed: dict[str, float], rtol: float = 0.02) -> tuple[str, list[str]]:
    """reproduced: every expected value printed and within rtol (or 1e-9 absolute); differs: a printed value contradicts
    the claim; unverified: a claimed name was never printed (the script does not test the claim — exp34 A3: that is not
    evidence against it)."""
    notes, missing, wrong = [], False, False
    for k, v in (expect or {}).items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        got = printed.get(str(k).strip().lower())
        if got is None:
            missing = True; notes.append(f"{k}: not printed")
        elif abs(got - v) > max(1e-9, rtol * abs(v)):
            wrong = True; notes.append(f"{k}: printed {got:g}, claimed {v:g}")
        else:
            notes.append(f"{k}: {got:g} (claimed {v:g}) ✓")
    if not notes:   # nothing numeric was claimed (or only text): the script proves nothing either way
        return "no_expectation", notes
    return ("differs" if wrong else "unverified" if missing else "reproduced"), notes


# ------------------------------------------------------------------ stages
def council_dir(job: Path) -> Path:
    d = job / "council"
    d.mkdir(exist_ok=True)
    return d


def run_seats(job: Path, backend: str, url: str, model: str, seats: list[str]):
    c = client(backend, url, model)
    d = council_dir(job)

    def one(seat):
        out = d / f"{backend}_{seat}.json"
        if out.exists():
            return seat, "cached"
        prompt = packet(job, seat) + "\n" + TASK.format()
        t0 = time.time()
        # GLM: 8,000 thinking + 10,000 answer tokens at ~17 tok/s ≈ 20 min per seat
        text = c.ask(prompt, **({"budget": 8000, "answer_tokens": 16000, "schema": REPORT_SCHEMA, "accept": _parses_report}
                                 if backend == "glm" else {}))
        rec = {"seat": seat, "backend": backend, "model": model if backend == "qwen" else "glm-5.3-flash",
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "wall_s": round(time.time() - t0, 1),
               "report": None, "raw": text}
        out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))   # the raw answer first: parsing must not lose it
        rep = parse_report(text)
        if rep is not None and rep.get("truncated"):
            print(f"council {backend}/{seat}: answer cut at the token limit — {len(rep['issues'])} whole issues kept", flush=True)
        rec["report"] = rep
        out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        return seat, None if rep is None else len(rep.get("issues") or [])
    workers = 1 if backend == "glm" else len(seats)
    with ThreadPoolExecutor(workers) as ex:
        for seat, n in ex.map(one, seats):
            print(f"council {backend}/{seat}: issues={n}", flush=True)


def all_issues(job: Path) -> list[dict]:
    """Every issue of every seat report, with a stable id, the location check and the check result if run."""
    d = council_dir(job)
    out = []
    for f in sorted(d.glob("*_*.json")):
        if f.name.startswith(("issues", "adjudication", "groups", "checks", "revisions")):
            continue
        r = json.loads(f.read_text())
        for k, it in enumerate((r.get("report") or {}).get("issues") or []):
            if not isinstance(it, dict):
                continue
            iid = f"{r['backend']}-{r['seat']}-{k}"
            out.append({**it, "id": iid, "seat": r["seat"], "backend": r["backend"]})
    rev = revisions(job)
    for it in out:                      # exp37 F8: one revision round after a failed check (the seat's own answer)
        rv = rev.get(it["id"])
        if rv and rv.get("action") in ("FIX_SCRIPT", "REVISE"):
            retracted = re.search(r"\bnot\b[^.;]{0,60}\bfollows correctly\b|\bno revision\b[^.;]{0,40}\bwarranted\b",
                                  f"{rv.get('problem') or ''} {rv.get('reason') or ''}", re.I)
            if retracted:
                it["revision"] = {"action": "WITHDRAW", "reason": rv.get("reason") or rv.get("problem") or "self-retracted in revision"}
                continue
            it["original_check"] = it.get("check")
            it["check"] = rv.get("check") if isinstance(rv.get("check"), dict) else it.get("check")
            if rv.get("problem"):
                it["original_problem"], it["problem"] = it.get("problem"), rv["problem"]
            if rv.get("evidence"):
                it["evidence"] = rv["evidence"]
            it["revision"] = {k: rv.get(k) for k in ("action", "reason")}
        elif rv and rv.get("action") == "WITHDRAW":
            it["revision"] = {k: rv.get(k) for k in ("action", "reason")}
    return out + venue_issues(job)


def revisions(job: Path) -> dict:
    out = {}
    for p in council_dir(job).glob("revisions_*.json"):
        out.update(json.loads(p.read_text()))
    return out


def run_revise(job: Path, backend: str, url: str, model: str):
    """Each seat issue of this backend whose check script failed or did not reproduce its claim gets ONE revision round
    with its own family: fix the script, restate the numbers, or withdraw. Code re-runs the checks after."""
    c = client(backend, url, model)
    path = council_dir(job) / f"revisions_{backend}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    ch = checks(job)
    todo = [it for it in all_issues(job) if it["backend"] == backend and it["id"] not in done
            and (ch.get(it["id"]) or {}).get("status") in ("differs", "failed")]
    pk = {}

    def one(it):
        try:
            seat = it["seat"]
            if seat not in pk:
                pk[seat] = packet(job, seat)
            chk = it.get("check") or {}
            r = ch[it["id"]]
            prompt = pk[seat] + "\n" + REVISE.format(title=it.get("title", ""), current=str(it.get("current", ""))[:1500],
                                                      problem=str(it.get("problem", ""))[:3000], evidence=str(it.get("evidence", ""))[:3000],
                                                      code=str(chk.get("code", ""))[:6000], expect=json.dumps(chk.get("expect") or {})[:1500],
                                                      result=(r["status"] + "; " + "; ".join(r["notes"]))[:1500] + "\nstdout:\n" + str(r.get("stdout", ""))[:1500])
            text = c.ask(prompt, **({"budget": 4000, "answer_tokens": 5000, "schema": REVISE_SCHEMA,
                                     "accept": lambda t: isinstance(json_obj(t), dict) and json_obj(t).get("action") in ("FIX_SCRIPT", "REVISE", "WITHDRAW")}
                                    if backend == "glm" else {"max_tokens": 16000}))
            obj = json_obj(text)
            if not isinstance(obj, dict) or obj.get("action") not in ("FIX_SCRIPT", "REVISE", "WITHDRAW"):
                return it["id"], {"action": "NONE", "reason": "no parsable revision", "raw": text[-2000:]}
            chk2 = obj.get("check") if obj.get("action") in ("FIX_SCRIPT", "REVISE") else None
            if isinstance(chk2, dict) and chk2.get("code"):
                r2 = sandbox_run(str(chk2["code"]), council_dir(job) / "checks" / f"{it['id']}_rev")
                st2, notes2 = compare(chk2.get("expect") or {}, printed_values(r2["stdout"])) if r2["rc"] == 0 else ("failed", [r2["stderr"][-300:]])
                if st2 in ("differs", "failed"):
                    p2 = pk[seat] + "\n" + REVISE.format(
                        title=it.get("title", ""), current=str(it.get("current", ""))[:1500],
                        problem=str(obj.get("problem") or it.get("problem", ""))[:3000],
                        evidence=str(obj.get("evidence") or it.get("evidence", ""))[:3000],
                        code=str(chk2.get("code", ""))[:6000], expect=json.dumps(chk2.get("expect") or {})[:1500],
                        result=(st2 + "; " + "; ".join(notes2))[:1500] + "\nstdout:\n" + str(r2.get("stdout", ""))[:1500])
                    t2 = c.ask(p2, **({"budget": 4000, "answer_tokens": 5000, "schema": REVISE_SCHEMA,
                                       "accept": lambda t: isinstance(json_obj(t), dict) and json_obj(t).get("action") in ("FIX_SCRIPT", "REVISE", "WITHDRAW")}
                                      if backend == "glm" else {"max_tokens": 16000}))
                    o2 = json_obj(t2)
                    if isinstance(o2, dict) and o2.get("action") in ("FIX_SCRIPT", "REVISE", "WITHDRAW"):
                        obj, text = o2, t2
            return it["id"], {**obj, "raw": text[-2000:]}
        except Exception as e:
            print(f"revise {it['id']}: ERROR {e!r}", flush=True)
            return it["id"], None
    with ThreadPoolExecutor(1 if backend == "glm" else 16) as ex:
        for iid, r in ex.map(one, todo):
            if r is None:
                continue
            done[iid] = r
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f"revise {iid}: {r.get('action')}", flush=True)


def run_check(job: Path, code: str, expect: dict, work: Path):
    """Code injects the paper's text and numbers. A script whose output does not change when the paper's digits change never read
    the paper: "literal_only". "reproduced" means the arithmetic on the paper's values was checked, nothing more."""
    def inputs(text):
        nums = [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text)][:5000]
        return f"PAPER_TEXT = {text!r}\nPAPER_NUMBERS = {nums!r}\n"
    text = (source_text(job) or pdf_text(job))[:400000]
    r = sandbox_run(inputs(text) + code, work)
    if r["rc"] != 0:
        return r, "failed", [r["stderr"][-300:]]
    other = sandbox_run(inputs(re.sub(r"\d", lambda m: str((int(m.group()) + 3) % 10), text)) + code, work / "perturbed")
    if other["rc"] == 0 and other["stdout"] == r["stdout"]:
        return r, "literal_only", ["the script's output does not depend on the paper's values"]
    status, notes = compare(expect, printed_values(r["stdout"]))
    return r, status, notes


def run_checks(job: Path):
    d = council_dir(job) / "checks"
    res = {}
    for it in all_issues(job):
        chk = it.get("check")
        if not isinstance(chk, dict) or not chk.get("code"):
            continue
        r, status, notes = run_check(job, str(chk["code"]), chk.get("expect") or {}, d / it["id"])
        res[it["id"]] = {"status": status, "notes": notes, "stdout": r["stdout"][-2000:], "rc": r["rc"]}
        print(f"check {it['id']}: {status}", flush=True)
    (council_dir(job) / "checks.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def checks(job: Path) -> dict:
    p = council_dir(job) / "checks.json"
    return json.loads(p.read_text()) if p.exists() else {}


def check_summary(c: dict | None) -> str:
    if not c:
        return "no check script"
    return f"{'arithmetic checked' if c['status'] == 'reproduced' else c['status']}; " + "; ".join(c["notes"])[:600] + (f"\nstdout:\n{c['stdout'][:1200]}" if c.get("stdout") else "")


def pending_adjudications(job: Path, backend: str, only_major: bool = False, same_family: bool = False) -> list[dict]:
    """The issues this backend still has to rule on: not already ruled by this backend (adjudication_<backend>.json) and not ruled by
    the other family. The cache skip of phase 3b (A7): zero means the GLM server need not be started at all."""
    path = council_dir(job) / f"adjudication_{backend}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    ruled = {k for k, r in adjudications(job).items() if not r.get("same_family")}   # the other family already ruled
    return [it for it in all_issues(job) if it["backend"] != "code" and (it["backend"] != backend or same_family) and it["id"] not in done
            and it["id"] not in ruled
            and (not only_major or it.get("severity") == "major")]


def run_adjudicate(job: Path, backend: str, url: str, model: str, only_major: bool = False, same_family: bool = False,
                   max_minutes: float | None = None, clock=time.monotonic, workers: int | None = None, limit: int | None = None):
    """Adjudicate the issues the OTHER family raised (glm adjudicates qwen issues and vice versa). `same_family`: also
    the remaining issues of the own family (fresh context; recorded as such) — used when the other family's time budget
    covers only the major ones.
    `max_minutes` (A7): a time budget for this call. No ruling is STARTED after it has passed (one in flight finishes: <= ~4 min on GLM);
    rulings are saved one by one, so the stage ends with exit 0 and the rulings made, instead of being killed (exit 130) by a deadline.
    A rerun skips every issue already ruled.
    `workers` / `limit`: concurrent requests (default 1 for GLM, 16 for Qwen: unchanged) and the first N pending issues only."""
    d = council_dir(job)
    path = d / f"adjudication_{backend}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = pending_adjudications(job, backend, only_major, same_family)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        print(f"adjudicate ({backend}): nothing to rule, {len(done)} rulings already saved", flush=True)
        return
    c = client(backend, url, model)
    ch = checks(job)
    deadline = None if max_minutes is None else clock() + max_minutes * 60
    skipped: list[str] = []
    head = PACKET.format(role="ADJUDICATOR — you rule on one issue another reviewer raised.", brief=brief(job), pages=pages(job), n_eq="?", n_ref=reference_list(job)[1],
                         refs=reference_list(job)[0], source=source_text(job) or pdf_text(job))

    def one(it):
        if deadline is not None and clock() >= deadline:
            skipped.append(it["id"])          # budget used up: this ruling is not started (a rerun does it)
            return it["id"], None
        try:
            return _one(it)
        except Exception as e:   # one failed ruling must not lose the others (they are saved as they come)
            print(f"adjudicate {it['id']}: ERROR {e!r}", flush=True)
            return it["id"], None

    def _one(it):
        prompt = head + "\n" + ADJUDICATE.format(seat=it["seat"], title=it.get("title", ""), location=it.get("location", ""),
                                                current=str(it.get("current", ""))[:1500], problem=str(it.get("problem", ""))[:3000],
                                                evidence=str(it.get("evidence", ""))[:3000], check=check_summary(ch.get(it["id"])))
        # GLM decodes at ~17 tok/s: 4,000 thinking tokens ≈ 4 min per ruling, 28 major issues ≈ 2 h
        text = c.ask(prompt, **({"budget": 4000, "answer_tokens": 800, "opener": "VERDICT:"} if backend == "glm" else {"max_tokens": 12000}))
        v = re.findall(r"VERDICT:\s*\**\s*(VALID|PARTLY|INVALID)", text)
        reason = re.findall(r"REASON:\s*(.+)", text)
        quote = re.findall(r'QUOTE:\s*["“]?(.+?)["”]?\s*$', text, re.M)
        return it["id"], {"verdict": v[-1] if v else "UNCLEAR", "reason": reason[-1].strip() if reason else "",
                          "quote": quote[-1].strip() if quote else "", "by": backend,
                          "same_family": it["backend"] == backend, "raw": text[-3000:]}
    with ThreadPoolExecutor(workers or (1 if backend == "glm" else 16)) as ex:
        for iid, r in ex.map(one, todo):
            if r is None:
                continue
            done[iid] = r
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f"adjudicate {iid}: {r['verdict']}", flush=True)
    if skipped:
        print(f"adjudicate ({backend}): time budget of {max_minutes:g} min reached: {len(skipped)} of {len(todo)} rulings not started, "
              f"{len(todo) - len(skipped)} made and saved; a rerun continues with the remaining ones", flush=True)


def adjudications(job: Path) -> dict:
    """One ruling per issue; the other family's ruling takes precedence over a same-family one."""
    out = {}
    for p in council_dir(job).glob("adjudication_*.json"):
        for iid, r in json.loads(p.read_text()).items():
            if iid not in out or (out[iid].get("same_family") and not r.get("same_family")):
                out[iid] = r
    return out


def document_level(it: dict) -> bool:
    """An issue about the document as a whole (page count, format) has no passage to quote."""
    return not str(it.get("current") or "").strip() or bool(re.search(r"whole document|entire (paper|manuscript)|page (count|limit)",
                                                                        str(it.get("location") or ""), re.I))


def same_passage(a: str, b: str) -> bool:
    """The adjudicator's quote is the issue's own quoted passage (or contained in it, or vice versa): it shows that the
    passage exists, not that the problem is handled."""
    na, nb = (re.sub(r"\W", "", x).lower() for x in (a or "", b or ""))
    return bool(na and nb) and (na in nb or nb in na)


PAGE_LIMIT = [r"page[- ]limit\b[^.\n]{0,60}?\b(\d{1,2})\s*(?:pp\b|pages?\b)",
              r"\b(\d{1,2})\s*(?:pp\b|pages?\b)[^.\n]{0,40}?\b(?:limit|maximum|max\.?)\b",
              r"(?:limit(?:ed)? (?:of|to)|at most|no more than|maximum of|max\.?)\s*(\d{1,2})\s*(?:pp\b|pages?\b)"]


def page_limit(brief_text: str) -> tuple[int, str] | None:
    """The page limit the BRIEF states, and the sentence it is stated in (generic patterns, no venue table)."""
    for pat in PAGE_LIMIT:
        m = re.search(pat, brief_text or "", re.I)
        if m:
            a = brief_text.rfind("\n", 0, m.start()) + 1
            b = brief_text.find("\n", m.end())
            return int(m.group(1)), brief_text[a: b if b > 0 else None].strip()[:400]
    return None


def venue_issues(job: Path) -> list[dict]:
    """Venue/format lint by code: compiled page count against the BRIEF's stated page limit."""
    pl, n = page_limit(brief(job)), pages(job)
    if not pl or n <= pl[0]:
        return []
    return [{"id": "code-venue-0", "seat": "editorial", "backend": "code", "severity": "major",
             "title": f"Page count exceeds the stated page limit ({n} pages, limit {pl[0]})", "location": "whole document",
             "current": "", "problem": f"The compiled PDF has {n} pages (pdfinfo); the author's brief states a limit of "
             f"{pl[0]} pages: \"{pl[1]}\". Submissions over the limit are typically returned without review.",
             "evidence": f"pdfinfo page count = {n}; BRIEF page limit = {pl[0]}",
             "why_it_matters": "A paper over the venue's page limit may be rejected without review; no other fix matters then.",
             "fix": [], "check": None}]


def status_of(it: dict, adj: dict | None, chk: dict | None, loc: dict | None, adj_quote_located: bool = False) -> tuple[str, str]:
    """Ledger status of one seat issue, and why. Evidence decides: an unlocated quote or a check that contradicts the
    claim rejects; the other model's INVALID rejects only when it cites a manuscript passage that code locates (exp34
    A8: a bare INVALID is a second opinion, not evidence — the issue stays listed as disputed); VALID/PARTLY →
    NEEDS_AUTHOR (upheld by a second model, the author decides); a reproduced check is recorded as computed evidence."""
    if it.get("backend") == "code":     # a fact computed by code (venue lint): evidence by construction
        return "NEEDS_AUTHOR", "computed by code"
    if (it.get("revision") or {}).get("action") == "WITHDRAW":
        return "REJECTED", "withdrawn by its seat after its check script contradicted it"
    if loc is None:
        if document_level(it) and adj and adj["verdict"] in ("VALID", "PARTLY"):
            return "CANDIDATE", "document-level issue (no single passage); upheld by the second model"
        return "REJECTED", "quoted manuscript text not found by code"
    if chk and chk["status"] == "failed":
        return "REJECTED", "the seat's own check script failed to run"
    if chk and chk["status"] == "differs":
        if ((it.get("revision") or {}).get("action") in ("FIX_SCRIPT", "REVISE") and chk.get("rc") == 0
                and adj and not adj.get("same_family") and adj.get("verdict") in ("VALID", "PARTLY")):
            return "CANDIDATE", "revised check script expectations differed, but the other model upheld the issue from the script's output"
        return "REJECTED", "the seat's own check script does not reproduce its numbers"
    if adj and adj["verdict"] == "INVALID":
        if chk and chk["status"] == "reproduced":   # exp37 RC4: a ruling does not overturn a reproduced computation
            return "CANDIDATE", "disputed by the other model, but the seat's check script reproduces its numbers; both shown"
        if adj_quote_located and not same_passage(adj.get("quote", ""), str(it.get("current", ""))):
            return "REJECTED", "the other model showed, with a located passage, that the manuscript already handles it"
        if adj_quote_located:
            return "CANDIDATE", "disputed by the other model citing the issue's own passage (not independent evidence); both views shown"
        return "CANDIDATE", "disputed by the other model (no manuscript passage cited); both views shown"
    if adj and adj["verdict"] in ("VALID", "PARTLY"):
        return "NEEDS_AUTHOR", f"upheld by the second model ({adj['verdict'].lower()})"
    return "CANDIDATE", "one model; not adjudicated"


def run_merge(job: Path, url: str, model: str):
    """Group issues that describe the same problem (model proposes the groups; code checks it is a partition)."""
    issues = [it for it in all_issues(job)]
    ids = [it["id"] for it in issues]
    short = {it["id"]: f"c{k}" for k, it in enumerate(issues)}
    back = {v: k for k, v in short.items()}
    items = "\n".join(f"{short[it['id']]}: [{it.get('location', '')}] {it.get('title', '')} — {str(it.get('problem', ''))[:400]}"
                      for it in issues)
    groups = None
    if issues:
        text = Qwen(url, model).ask(MERGE.format(items=items), max_tokens=16000)
        g = json_obj(text)
        if isinstance(g, list):
            flat = [x for grp in g if isinstance(grp, list) for x in grp]
            if sorted(flat) == sorted(short.values()):
                groups = [[back[x] for x in grp] for grp in g if grp]
    if groups is None:      # model failed the partition check: every issue stands alone
        groups = [[i] for i in ids]
    (council_dir(job) / "groups.json").write_text(json.dumps(groups, indent=1))
    print(f"merge: {len(ids)} issues → {len(groups)} groups", flush=True)


def build_issues(job: Path) -> list[dict]:
    """issues.json: one row per merged group, with members, statuses, locations and check results."""
    by_id = {it["id"]: it for it in all_issues(job)}
    adj, ch = adjudications(job), checks(job)
    gp = council_dir(job) / "groups.json"
    groups = json.loads(gp.read_text()) if gp.exists() else [[i] for i in by_id]
    grouped = {i for g in groups for i in g}
    groups = [[i for i in g if i in by_id] for g in groups] + [[i] for i in by_id if i not in grouped]   # never drop an ungrouped issue
    rank = {"NEEDS_AUTHOR": 0, "CANDIDATE": 1, "REJECTED": 2}
    out = []
    for grp in groups:
        members = []
        for iid in grp:
            it = by_id.get(iid)
            if not it:
                continue
            loc = located(job, str(it.get("current", "")))
            a = adj.get(iid)
            aq = bool(a and a.get("quote") and a["quote"].lower() != "none" and located(job, a["quote"]))
            if a is not None:
                a = {**a, "quote_located": aq}
            st, why = status_of(it, a, ch.get(iid), loc, aq)
            fixes = [f for f in it.get("fix") or [] if isinstance(f, dict)]
            for f in fixes:
                f["located"] = located(job, str(f.get("current", ""))) is not None
            members.append({**it, "fix": fixes, "located": loc, "status": st, "status_why": why,
                            "adjudication": a, "check_result": ch.get(iid)})
        if not members:
            continue
        members.sort(key=lambda m: (rank[m["status"]], m.get("severity") != "major"))
        lead = members[0]
        out.append({"lead": lead["id"], "title": lead.get("title"), "severity": lead.get("severity"),
                    "status": lead["status"], "seats": sorted({m["seat"] for m in members}),
                    "backends": sorted({m["backend"] for m in members}), "members": members})
    (council_dir(job) / "issues.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def strengths(job: Path) -> list[dict]:
    out = []
    for f in sorted(council_dir(job).glob("*_*.json")):
        if f.name.startswith(("issues", "adjudication", "groups", "checks", "revisions")):
            continue
        r = json.loads(f.read_text())
        for s in (r.get("report") or {}).get("strengths") or []:
            if isinstance(s, dict) and located(job, str(s.get("quote", ""))):
                out.append({**s, "seat": r["seat"], "backend": r["backend"]})
    return out


def assessments(job: Path) -> list[dict]:
    out = []
    for f in sorted(council_dir(job).glob("*_*.json")):
        if f.name.startswith(("issues", "adjudication", "groups", "checks", "revisions")):
            continue
        r = json.loads(f.read_text())
        rep = r.get("report") or {}
        if rep.get("assessment") or rep.get("verdict"):
            out.append({"seat": r["seat"], "backend": r["backend"], "assessment": rep.get("assessment", ""),
                        "verdict": rep.get("verdict", ""), "venue_fit": rep.get("venue_fit") or []})
    return out


def wrong_criticisms(job: Path) -> list[dict]:
    out = []
    for f in sorted(council_dir(job).glob("*_*.json")):
        if f.name.startswith(("issues", "adjudication", "groups", "checks", "revisions")):
            continue
        r = json.loads(f.read_text())
        out += [{**w, "seat": r["seat"], "backend": r["backend"]} for w in (r.get("report") or {}).get("wrong_criticisms") or []
                if isinstance(w, dict)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("stage", choices=["seats", "reparse", "checks", "revise", "adjudicate", "merge", "issues"])
    ap.add_argument("--backend", choices=["glm", "qwen"], default="qwen")
    ap.add_argument("--url"); ap.add_argument("--model", default="sonnet")
    ap.add_argument("--seats", nargs="*", default=SEATS)
    ap.add_argument("--only-major", action="store_true"); ap.add_argument("--same-family", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=None, help="adjudicate: start no new ruling after this many minutes (A7)")
    ap.add_argument("--count", action="store_true", help="adjudicate: print how many rulings are still pending and exit")
    ap.add_argument("--workers", type=int, default=None, help="adjudicate: concurrent requests (default 1 for glm, 16 for qwen)")
    ap.add_argument("--limit", type=int, default=None, help="adjudicate: only the first N pending issues (experiments)")
    a = ap.parse_args()
    if a.stage == "seats":
        run_seats(a.job, a.backend, a.url, a.model, a.seats)
    elif a.stage == "reparse":   # re-parse cached raw seat answers with the current parser
        for f in sorted(council_dir(a.job).glob("*_*.json")):
            r = json.loads(f.read_text())
            if "raw" in r and "seat" in r:
                r["report"] = parse_report(r["raw"])
                f.write_text(json.dumps(r, indent=1, ensure_ascii=False))
                print(f"reparse {f.name}: issues={None if r['report'] is None else len(r['report'].get('issues') or [])}")
    elif a.stage == "checks":
        if shutil.which("bwrap") is None:
            raise SystemExit("bubblewrap (bwrap) is needed to run check scripts safely")
        run_checks(a.job)
    elif a.stage == "revise":
        run_revise(a.job, a.backend, a.url, a.model)
    elif a.stage == "adjudicate":
        if a.count:
            print(len(pending_adjudications(a.job, a.backend, a.only_major, a.same_family)))
            return
        run_adjudicate(a.job, a.backend, a.url, a.model, a.only_major, a.same_family, a.max_minutes, workers=a.workers, limit=a.limit)
    elif a.stage == "merge":
        run_merge(a.job, a.url, a.model)
    out = build_issues(a.job)
    print(f"issues: {len(out)} groups;", {s: sum(g['status'] == s for g in out) for s in ("NEEDS_AUTHOR", "CANDIDATE", "REJECTED")})


if __name__ == "__main__":
    main()
