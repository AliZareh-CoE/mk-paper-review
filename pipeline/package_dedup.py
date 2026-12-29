"""One-ledger rendering of the review package, with a hard no-repeat check. THIS IS THE DEFAULT BUILD PATH: `pipeline.package.build` (CLI `python -m pipeline.package`,
run_council.sh, run_review.sh) renders every package through `render_package` below. There is no flag to switch it off.

Why: the original package printed each issue's full block in every report that touched it. Measured on the NeuroGate 1 package
(reviews/NeuroGate1_review_package_2026-11-02/DUPLICATION_MEASURE.md): 864 quote mentions for 272 distinct quotes, 162 quotes in two or more reports, 40 % of running text distinct.
Operator ruling 2026-11-03: duplication across reports is a bug, enforced by the build.

Rules (code; no model call):
  1. ONE LEDGER. Every finding (council group, citation reading, prepass fact, equation check) is one item with id, lane, severity, home report, located quote, raised-by, status.
     `internal/issue_ledger.jsonl` holds it; the synthesis carries the issue index (each issue once, with its home).
  2. DEDUP STEP. Council groups with the same located sentence and similar titles are merged ('also raised as').
  3. HOME RULE. Each issue's detail block exists in exactly ONE report:
        severity major (P.is_major)                          -> major_issues
        else lane language / typesetting                     -> grammar_audit      (language items only)
        else lane math (primary seat math, equation checks)  -> math_audit         (a fix that changes the mathematics -> equation_corrections)
        else lane literature (prior-art seat, Lane B, citations) -> similar_papers
        else (science and design, figures, supplement)       -> expert_review      (science/design items only)
     Every other report names an issue only as 'id + title -> home report #n'.
  4. QUOTE OWNERSHIP at render time. Reports are rendered in OWNER_ORDER; a manuscript passage quoted in a block, a fix's Current line or a grammar edit belongs to the first report
     that prints it; later occurrences (other reports, or later in the same report) render as a pointer, not as the quote.
  5. HARD CHECK `check_no_repeat` on the finished documents (independent of 4): the build raises DuplicateQuoteError and writes NO document if a manuscript quote (or one
     containing / contained in it, >= 8 words) is printed in more than one report, an id has two detail blocks, or a ledger id has none.
  6. LANE AUDIT. `internal/lane_audit.md` lists every issue with its lane, the reason and a flag where the lane rests on a regex or a split vote, for the operator to correct.
pipeline/council.py is not touched. The base renderers (package.py originals, or the package_claude port) still supply the prose that is not an issue block."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from pipeline import council as C
from pipeline import deliverables as D
from pipeline import package as P
from pipeline import urlsafe as U
from pipeline.report import coverage

HOME_NAME = {"major_issues": "major issues", "flow_feedback": "flow and paragraph feedback", "grammar_audit": "grammar audit", "math_audit": "math audit", "equation_corrections": "equation corrections",
             "similar_papers": "similar papers", "expert_review": "expert review"}
OWNER_ORDER = ["major_issues", "flow_feedback", "math_audit", "similar_papers", "expert_review", "grammar_audit", "equation_corrections", "model_council_synthesis", "journal_recommendation"]
DEDUP_NOTE = (" Each issue's detail block is in one report only (its home is in the issue index of the model council synthesis); the other reports name it by id and do not repeat it.")
LANG = re.compile(r"notation|symbol|spelling|abbreviat|terminolog|undefined|jargon|typo|grammar|hyphen|wording|cross-?ref|section number|reused|used for (three|two)|collision|"
                  r"legend (uses|repeats|length)|repeats? (results|statistics)|duplicat|spell|capitali[sz]|inconsistent (spelling|naming|use)|Phase 2", re.I)
norm = lambda s: re.sub(r"[\W_]+", " ", str(s).lower()).strip()      # any alphabet: Turkish must not break into fragments
toks = lambda s: set(w for w in norm(s).split() if len(w) > 3)


class DuplicateQuoteError(RuntimeError):
    """The package breaks the no-repeat rule; nothing was written to 2_sources_md_tex."""


def jac(a: str, b: str) -> float:
    x, y = toks(a), toks(b)
    return len(x & y) / max(1, len(x | y))


# ------------------------------------------------------------------ quote ownership
BQ = re.compile(r"^\s*>\s*“(.+?)”\s*$", re.M)
CUR = re.compile(r"^- Current: “(.+?)”\s*$", re.M)
EDIT = re.compile(r"^- “(.+?)” → ", re.M)
MAN = re.compile(r"^\*\*Manuscript:\*\* “(.+?)”\s*$", re.M)             # citation findings: **Manuscript:** “sentence”
MLINE = re.compile(r"^(?P<pre>\*\*Manuscript:\*\* )“(?P<q>.+?)”(?P<post>\s*)$", re.M)
QLINE = re.compile(r"^(?P<pre>\s*>\s*|- Current: )“(?P<q>.+?)”(?P<post>\s*)$", re.M)
ELINE = re.compile(r"^- “(?P<q>.+?)”(?P<post> → .*)$", re.M)


def _cited_at(t: str, end: int) -> bool:
    """A cited paper's own words are followed by '— ref [N]' (package rule): not the manuscript's."""
    return "— ref [" in t[end:end + 420]


def _same(a: str, b: str) -> bool:
    return a == b or (len(a.split()) >= 8 and len(b.split()) >= 8 and (a in b or b in a))


class Registry:
    """Which report first printed a manuscript passage. `claim` returns None for the first printer, else (report, id) of it."""
    def __init__(self):
        self.seen: list[tuple[str, str, str | None]] = []

    def claim(self, q: str, report: str, iid: str | None = None):
        nq = norm(q)
        if not nq:
            return None
        for sq, r, i in self.seen:
            if _same(nq, sq):
                return r, i
        self.seen.append((nq, report, iid))
        return None


def pointer(owner, report: str) -> str:
    r, i = owner
    where = "above in this report" if r == report else f"in the {HOME_NAME.get(r, r)} report"
    return f"(same passage as quoted {where}" + (f" under [{i}]" if i else "") + ")"


def own_text(L: "Ledger", text: str, report: str) -> str:
    """Quote ownership for prose that comes from a base renderer (strengths, grammar edits, fix lines): a repeated passage becomes a pointer."""
    def sub_q(m):
        if _cited_at(text, m.end()):
            return m.group(0)
        o = L.reg.claim(m.group("q"), report)
        return m.group(0) if o is None else f"{m.group('pre')}{pointer(o, report)}{m.group('post')}"

    def sub_e(m):
        o = L.reg.claim(m.group("q"), report)
        return m.group(0) if o is None else f"- {pointer(o, report)}{m.group('post')}"
    return ELINE.sub(sub_e, MLINE.sub(sub_q, QLINE.sub(sub_q, text)))


# ------------------------------------------------------------------ ledger
def lane_of(f) -> tuple[str, str, bool]:
    """(lane, reason, flagged): flagged = the lane rests on the title regex or on a split vote between seats (listed first in the lane audit)."""
    if f.stage == "S0-prepass":
        return "typesetting", "prepass fact computed by code (fonts, layout)", False
    if f.stage == "S1-citation":
        return "literature", "citation reading", False
    if f.stage == "S3-math":
        return "math", "equation check (page-image verifier)", False
    ms = P.members(f)
    if f.stage != "S3-council" or not ms:
        return "science", f"stage {f.stage}", False
    seats = collections.Counter(m["seat"] for m in ms)
    primary, n = seats.most_common(1)[0]
    if primary == "flow":                                   # sweep-mk12: flow issues have their own home section, whatever their severity
        return "flow", f"primary seat flow ({n} of {len(ms)} seat issues)", False
    seat_lane = lambda s: {"math": "math", "prior_art": "literature", "laneb": "literature"}.get(s, "science")
    # split vote: a seat that would file the issue in a different lane has at least 80 % of the winner's seat issues (ties are arbitrary, so they are flagged)
    split = any(c >= 0.8 * n and seat_lane(s) != seat_lane(primary) for s, c in seats.items() if s != primary)
    title = f.claim.split(":", 1)[0]
    why = f"primary seat {primary} ({n} of {len(ms)} seat issues; seats {dict(seats)})"
    if primary in ("prior_art", "laneb"):
        return "literature", why, split
    if primary == "math":
        return "math", why, split
    if primary == "editorial" and LANG.search(title):
        return "language", why + f"; title matches /{LANG.search(title).group(0)}/", True
    if "editorial" in seats and LANG.search(title):
        return "science", why + f"; title matches /{LANG.search(title).group(0)}/ but the primary seat is not editorial", True
    return "science", why, split


def raised_by(ms: list[dict]) -> str:
    by = collections.defaultdict(set)
    for m in ms:
        by[m["seat"]].add(m["backend"])
    return "; ".join(f"{P.SEAT_NAME.get(s, s)} ({P.MODEL_NAME.get(next(iter(b)), next(iter(b))) if len(b) == 1 else f'{len(b)} runs/models'})" for s, b in sorted(by.items()))


def _math_segments(s: str) -> list[str]:
    return sorted(re.sub(r"\s+", "", a or b) for a, b in re.findall(r"\\\((.+?)\\\)|\$([^$]+)\$", str(s)))


def _math_changes(x: dict) -> bool:
    new = str(x["proposed"])
    return _math_segments(x["current"]) != _math_segments(new) or "\\begin{equation" in new or "\\begin{align" in new


class Ledger:
    """The single list of issues the eight reports are views of."""
    def __init__(self, job: Path, F: dict, base: dict):
        self.job, self.F, self.base, self.reg = job, F, base, Registry()
        iss = job / "council" / "issues.json"
        self.lines = {g.get("lead"): g.get("line") for g in json.loads(iss.read_text())} if iss.exists() else {}
        allf = F.get("all", [])
        self.items: list[dict] = []
        council = [f for f in allf if f.stage == "S3-council" and f.status != "REJECTED"]
        council.sort(key=lambda f: (not P.is_major(f), -len(P.members(f))))
        by_quote: dict[str, list[dict]] = collections.defaultdict(list)
        self.merges = 0
        for f in council:
            ms = P.members(f)
            q = norm(next((m["current"] for m in ms if m.get("located")), ""))
            title = f.claim.split(":", 1)[0]
            tgt = next((it for it in by_quote.get(q, []) if jac(it["title"], title) >= 0.4), None) if q else None
            if tgt:                                              # dedup step: same located sentence, similar title
                tgt["also"].append(f.id); tgt["members"] += ms; self.merges += 1
                continue
            it = {"f": f, "id": f.id, "title": title, "members": list(ms), "also": [], "line": self.lines.get(ms[0]["id"] if ms else None)}
            self.items.append(it); by_quote[q].append(it)
        for f in allf:
            if f.stage != "S3-council" and f.status != "REJECTED":
                self.items.append({"f": f, "id": f.id, "title": D.heading(f), "members": [], "also": [], "line": None})
        for it in self.items:
            f = it["f"]
            it["lane"], it["lane_reason"], it["lane_flag"] = lane_of(f)
            it["major"] = bool(P.is_major(f))
            it["severity"] = "major" if it["major"] else "minor"
            it["home"] = ("flow_feedback" if it["lane"] == "flow" else "major_issues" if it["major"] else {"language": "grammar_audit", "typesetting": "grammar_audit", "math": "math_audit",
                                                            "literature": "similar_papers"}.get(it["lane"], "expert_review"))
            it["math_fix"] = any(_math_changes(x) for x in P.fixes(it["members"]))
        cnt = collections.Counter()
        for it in sorted(self.items, key=lambda x: (not x["major"], -len(x["members"]), x["id"])):
            cnt[it["home"]] += 1
            it["no"] = cnt[it["home"]]
        self.by_id = {it["id"]: it for it in self.items}

    def home_items(self, home: str) -> list[dict]:
        return sorted([it for it in self.items if it["home"] == home], key=lambda x: x["no"])

    def write(self, path: Path):
        path.write_text("".join(json.dumps({"id": it["id"], "also_raised_as": it["also"], "title": it["title"], "lane": it["lane"], "severity": it["severity"], "home": it["home"],
                                            "home_no": it["no"], "status": it["f"].status, "line": it["line"], "raised_by": raised_by(it["members"]) if it["members"] else it["f"].stage,
                                            "quote_located": any(m.get("located") for m in it["members"]), "n_seat_issues": len(it["members"])}, ensure_ascii=False) + "\n"
                               for it in self.items))

    def lane_audit(self) -> str:
        rows = sorted(self.items, key=lambda x: (not x["lane_flag"], x["home"], x["no"]))
        out = ["# Lane audit — for the operator", "",
               "Every issue is filed in one home report by its lane. The lane is the primary seat (the seat with most seat issues in the group) plus a title regex for language items; "
               "stages other than the council have a fixed lane. ⚠ = the lane rests on the regex or on a split vote between seats: check these first. To move an issue, change the lane "
               "rule in `pipeline/package_dedup.py` (`lane_of`) or tell the pipeline owner the id; the build keeps the one-home rule either way.", "",
               f"{len(self.items)} issues; flagged: {sum(it['lane_flag'] for it in self.items)}.", "",
               "| ⚠ | Id | Title | Lane | Home | Why |", "|---|---|---|---|---|---|"]
        for it in rows:
            out.append(f"| {'⚠' if it['lane_flag'] else ''} | {it['id']} | {it['title'].replace('|', '/')[:90]} | {it['lane']} | {HOME_NAME[it['home']]} #{it['no']} | {it['lane_reason'].replace('|', '/')} |")
        return "\n".join(out) + "\n"


# ------------------------------------------------------------------ one detail block
def block(L: Ledger, it: dict, k: int, level: str, job: Path, report: str) -> list[str]:
    f, ms = it["f"], it["members"]
    if not ms:                                              # citation / prepass / equation-check facts: the pipeline's own renderer
        lines = [f"{level} Issue {k} — {it['title']}", "", f"*{P.tag(f)}* · [{f.id}]", ""] + D._finding(f)[2:]
        return own_text(L, "\n".join(lines), report).split("\n")
    out = [f"{level} Issue {k} — {it['title']}", "", f"*{P.tag(f)}* · [{f.id}]" + (f" · also raised as {', '.join('[' + x + ']' for x in it['also'])}" if it["also"] else ""), "",
           f"*Raised by:* {raised_by(ms)}.", "", f"**Location.** {f.location.get('where') or P.best(ms, 'location')}" + (f" (l.{it['line']} of the LaTeX source)" if it["line"] else ""), ""]
    cur = next((m for m in ms if m.get("located")), None)
    if cur:
        shown = C.show(job, str(cur["current"]))
        o = L.reg.claim(shown, report, it["id"])
        out += [f"> “{shown}”" if o is None else f"> {pointer(o, report)}", ""]
    prob, ev = P.txt(job, P.best(ms, "problem")), P.txt(job, P.best(ms, "evidence"))
    out += ["**Evidence.**", "", prob[:1400], ""]
    if ev and jac(prob, ev) < 0.5:
        out += [ev[:900], ""]
    codes = [m for m in ms if m.get("check_result")]
    if codes:
        m = codes[0]; c = m["check_result"]
        out.append(f"- {'✔' if c['status'] == 'reproduced' else '✘'} code ({P.MODEL_NAME.get(m['backend'], m['backend'])}, {P.SEAT_NAME.get(m['seat'], m['seat'])} seat's script, sandbox): "
                   f"{c['status']} — " + "; ".join(c.get("notes") or [])[:300]
                   + (f" ({len(codes) - 1} further scripts of other runs: " + ", ".join(sorted({m2['check_result']['status'] for m2 in codes[1:]})) + ")" if len(codes) > 1 else ""))
    lead = ms[0].get("adjudication") or next((m["adjudication"] for m in ms if m.get("adjudication")), None)
    if lead:
        out.append(f"- Ruling by {P.MODEL_NAME.get(lead['by'], lead['by'])}: **{lead['verdict']}** — {P.txt(job, lead.get('reason', ''))[:600]}")
    why = P.best(ms, "why_it_matters")
    if why:
        out += ["", f"**Why it matters.** {P.txt(job, why)[:500]}"]
    fx = P.fixes(ms)
    if it["math_fix"]:
        out += ["", "**Fix.** The corrections that change the mathematics are in the equation corrections report, under the same id."]
        fx = [x for x in fx if not _math_changes(x)]
    if fx:
        out += ["", "**Fix.**", ""]
        for x in fx[:2]:
            shown = C.show(job, x["current"])
            o = L.reg.claim(shown, report, it["id"])
            out += [f"- Current: “{shown}”" if o is None else f"- Current: {pointer(o, report)}", f"  Proposed: “{C.show(job, str(x['proposed']))}”"]
    return out + [""]


def xref(it: dict) -> str:
    return f"- [{it['id']}] {it['title']} → {HOME_NAME[it['home']]} #{it['no']}"


def _note(text: str) -> str:
    """The base header carries P.NOTE; add the one-home sentence to it (one line per document, no more)."""
    n = P.NOTE
    return text.replace(n, n[:-1] + DEDUP_NOTE + "*", 1) if n.endswith("*") else text.replace(n, n + DEDUP_NOTE, 1)


def head(job: Path, name: str) -> list[str]:
    return _note("\n".join(P.header(job, name))).split("\n")


def _between(text: str, a: str, b: str) -> str:
    return text.split(a, 1)[1].split(b, 1)[0] if a in text and b in text.split(a, 1)[1] else ""


def disagreements_compact(job: Path, L: "Ledger", fs: list) -> list[str]:
    """One line per contested group (sweep-mk12): who objected and how it ended. A kept issue points to its home block, where the
    evidence and the ruling are printed; only a rejected issue (printed nowhere else) carries the objection's reason."""
    owner = {}
    for it in L.items:
        for i in [it["id"]] + it["also"]:
            owner[i] = it
    rows, k = [], 0
    for f in fs:
        hits = [m for m in P.members(f) if (m.get("adjudication") or {}).get("verdict") == "INVALID" or (m.get("check_result") or {}).get("status") == "differs"]
        if not hits:
            continue
        k += 1
        how = sorted({f"{P.MODEL_NAME.get(m['adjudication']['by'], m['adjudication']['by'])} ruled INVALID" for m in hits if (m.get("adjudication") or {}).get("verdict") == "INVALID"}
                     | {"the seat's script did not reproduce its numbers" for m in hits if (m.get("check_result") or {}).get("status") == "differs"})
        seats = sorted({f"{P.MODEL_NAME.get(m['backend'], m['backend'])} {P.SEAT_NAME.get(m['seat'], m['seat'])}" for m in hits})
        it = owner.get(f.id)
        title = P.txt(job, f.claim.split(":", 1)[0])
        if it is not None:
            end = f"kept ({it['f'].status}); evidence and ruling in {HOME_NAME[it['home']]} #{it['no']}"
        else:
            a = next((m["adjudication"] for m in hits if (m.get("adjudication") or {}).get("verdict") == "INVALID"), None)
            end = "rejected" + (f". Reason: {P.txt(job, a.get('reason', ''))[:400]}" if a else "")
        rows.append(f"- **R{k}** [{f.id}] {title} — raised by {', '.join(seats)}; {'; '.join(how)} → {end}.")
    return rows


# ------------------------------------------------------------------ print-once pass
EMPTY_Q = re.compile(r"“\s*”|\"\s*\"")


def _sentence_rx(s: str, table: bool) -> re.Pattern:
    sep = r"[\s*]+" if table else r"[\s*|]+"
    return re.compile(r"\**" + sep.join(re.escape(w) for w in s.split()) + r"\**")


def print_once(text: str, seen: set | None = None, note: str = "(as above)") -> str:
    """Sweep-mk12: every prose sentence longer than 60 characters is printed once. A later copy is removed from its line (the line keeps
    its other sentences); a line left without content says `note`. Mirrors `sentences_of` (the check) line by line, so the check holds."""
    seen = set() if seen is None else seen
    ok = _boilerplate()
    lines = text.split("\n")
    out, code = [], False
    for i, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            code = not code; out.append(ln); continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if code or not ln.strip() or re.match(r"^\s*\|[\s:|-]+\|\s*$", ln) or (ln.lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", nxt)):
            out.append(ln); continue
        drop = []
        for s in sentences_of(ln):
            k = norm(s)
            if k in ok:
                continue
            if k in seen:
                drop.append(s)
            else:
                seen.add(k)
        if not drop:
            out.append(ln); continue
        table = ln.lstrip().startswith("|")
        if table:                                            # a repeated sentence may span cells: every cell that is part of it says "as above"
            cells = ln.split("|")
            for s in drop:
                ns = norm(s)
                for j in range(1, len(cells) - 1):
                    nc = norm(" ".join(cells[j].replace("*", "").split()))
                    if len(nc) >= 3 and nc in ns:
                        cells[j] = " as above "
            out.append("|".join(cells)); continue
        new = ln
        for s in drop:
            new2 = _sentence_rx(s, table).sub("", new, count=1)
            if new2 == new:                                  # not matched in the raw line: the whole line goes
                new = None; break
            new = new2
        lead = re.match(r"^[\s>#\-]*(\d+\.\s+)?", ln).group(0)
        if new is None:
            out.append(f"{lead}{note}" if not table else re.sub(r"\|[^|]+\|\s*$", f"| {note} |", ln)); continue
        new = EMPTY_Q.sub("", new).rstrip()
        rest = re.sub(r"[\W_]+", "", new.replace("**", ""))
        if len(rest) < 40 and not table:
            new = (new + " " + note) if len(rest) >= 3 else f"{lead}{note}"
        out.append(new)
    return "\n".join(out)


# ------------------------------------------------------------------ documents
def model_council_synthesis(job, L: Ledger, W) -> str:
    F = L.F
    base = L.base["model_council_synthesis"](job, F, W)
    out = [_note(base.split("\n## 2.")[0]).rstrip(), "",
           "## 2. Issue index (every issue once; the detail block is in its home report)", "",
           f"{len(L.items)} issues after the dedup step ({L.merges} duplicate groups merged: same located sentence and similar title). Lanes: language/typesetting → grammar audit; "
           "math (formulas, tests, numbers, equation checks) → math audit; literature → similar papers; flow and paragraph structure → flow and paragraph feedback; science and design → expert review; severity major → major issues.", "",
           "| Home | # | Id | Lane | Severity | Title |", "|---|---|---|---|---|---|"]
    for it in sorted(L.items, key=lambda x: (x["home"], x["no"])):
        out.append(f"| {HOME_NAME[it['home']]} | {it['no']} | {it['id']} | {it['lane']} | {it['severity']} | {it['title'].replace('|', '/')} |")
    cf = [f for f in P.council_findings(F)]
    multi = [it for it in L.items if it["members"] and len({m["backend"] for m in it["members"]}) > 1]
    out += ["", "## 3. Raised independently by more than one model or run", "", f"{len(multi)} of the issues above: " + (", ".join(f"[{it['id']}]" for it in multi) or "none"), "",
            "## 4. Disagreements and how they were settled", ""]
    rows = disagreements_compact(job, L, cf + [x for x in F.get("rejected", []) if x.stage == "S3-council"])
    out += (rows if rows else ["(none)"]) + ["", "## 5. Seat assessments (one per seat; later runs listed only where their verdict differs)", ""]
    ass = C.assessments(job) if (job / "council").exists() else []
    for seat in C.SEATS:
        a = [x for x in ass if x["seat"] == seat]
        if not a:
            continue
        out += [f"**{P.SEAT_NAME.get(seat, seat)} — {P.MODEL_NAME.get(a[0]['backend'], a[0]['backend'])}.** {a[0]['assessment']}", ""]
        diff = [x for x in a[1:] if norm(x.get("verdict", ""))[:60] != norm(a[0].get("verdict", ""))[:60]]
        out += [f"*Verdict, first run:* {a[0].get('verdict', '')}"] + [f"*Verdict, {P.MODEL_NAME.get(x['backend'], x['backend'])}:* {x.get('verdict', '')}" for x in diff] + [""]
    m = re.search(r"^## \d+\. Other checks.*", base, re.M | re.S)
    out += [re.sub(r"^## \d+\.", "## 6.", m.group(0), count=1)] if m else ["## 6. Other checks", "", "*Checked:* " + " · ".join(coverage(job)), ""]
    return "\n".join(out) + "\n"


def expert_review(job, L: Ledger, W) -> str:
    F = L.F
    majors = L.home_items("major_issues")
    prose = L.base["expert_review"](job, F, W)     # sections 1 and 3 and the literature paragraph come from the base renderer; issue blocks do not
    s1 = _between(prose, "## 1. Summary of the paper", "## 2.")
    s3 = _between(prose, "## 3. Strengths", "## 4.")
    jev = re.search(r"\*\*Literature stage\.\*\*.*?\n\n", prose, re.S)      # 20261222c: the literature paragraph of package_claude.expert_review (derived from the job's files)
    pa = [a for a in C.assessments(job) if a["seat"] == "prior_art"] if (job / "council").exists() else []
    out = head(job, "expert_review") + [f"**Basis of this review.** {P.basis(job, F)}", "",
                                        "**Council seats.** " + "; ".join(f"{k} = {v}" for k, v in P.SEAT_NAME.items() if k in C.SEATS) + ".", "",
                                        "## 1. Summary of the paper", "", s1.strip(), "", "## 2. Assessment of the contribution against the literature", ""]
    out += [jev.group(0).strip(), ""] if jev else []
    out += ["The prior-art seat's assessment is printed once, in section 5 of the model council synthesis report.", ""] if pa else ["The prior-art seat did not run.", ""]
    out += ["The literature issues, the citation readings and the search for uncited related work are in the similar-papers report; they are not repeated here.", "",
            "## 3. Strengths", "", own_text(L, s3.strip(), "expert_review"), "", "## 4. Resolution of council disagreements (settled by evidence)", "",
            "Each disagreement between a seat and a ruling or a script is listed once, with its resolution, in section 4 of the model council synthesis.", "",
            "## 5. Major issues (most supported first)", "", f"{len(majors)} issues; the full block of each (location, evidence, checks, ruling, fix) is in the major-issues report under the same number.", "",
            "| # | Id | Lane | Issue | Status |", "|---|---|---|---|---|"]
    for it in majors:
        out.append(f"| {it['no']} | {', '.join([it['id']] + it['also'])} | {it['lane']} | {it['title'].replace('|', '/')} | {P.tag(it['f']).replace('|', '/')[:90]} |")
    out += ["", "## 6. Minor issues (science and design)", ""]
    for k, it in enumerate(L.home_items("expert_review"), 1):
        out += block(L, it, k, "###", job, "expert_review")
    for name, label in (("grammar_audit", "language and typesetting"), ("math_audit", "mathematical and statistical"), ("similar_papers", "literature and citation")):
        out += [f"*{len(L.home_items(name))} further minor {label} issues are in the {HOME_NAME[name]} report.*", ""]
    out += [f"*{len(L.home_items('flow_feedback'))} flow and paragraph issues (any severity) are in the flow and paragraph feedback report.*", ""]
    refs = [x for x in P.references_section(job, F) if x.startswith(("Not checked against full text", "Retracted references"))]
    out += ["## 7. Missing and wrong references", "", "The prior-art issues and each citation reading (with the cited paper's own words) are in the similar-papers report, listed there once: " +
            (", ".join(f"[{it['id']}]" for it in L.items if it["lane"] == "literature") or "none") + ".", ""] + refs + [""]
    wc = C.wrong_criticisms(job) if (job / "council").exists() else []
    out += ["## 8. Anticipated reviewer criticisms that would be wrong, and the stronger answer", ""]
    kept: list[dict] = []
    for w in wc:
        for k0 in kept:
            if jac(w.get("criticism", ""), k0["criticism"]) >= 0.5:
                k0["n"] += 1; break
        else:
            kept.append({**w, "n": 1})
    for i, w in enumerate(kept, 1):
        out.append(f"{i}. **“{w.get('criticism', '')}”** {w.get('why_wrong', '')} ({P.SEAT_NAME.get(w['seat'], w['seat'])}; raised in {w['n']} seat report{'s' * (w['n'] > 1)}; model judgement)")
    out += ([] if kept else ["(none raised)"]) + ["", "## 9. Prioritized action list", "",
                                                   "Built from the issue ledger (3_checks/ledger.json), nothing added: ranked by severity (major first), then by the number of seats that raised the issue, then by id. "
                                                   "The action is the issue's own title; where a seat proposed replacement text, the row points to the report that prints it.", "",
                                                   "| # | Severity | Seats | Action | Issue |", "|---|---|---|---|---|"]
    ranked = sorted(L.items, key=lambda x: (not x["major"], -len({m["seat"] for m in x["members"]}), x["id"]))
    for k, it in enumerate(ranked, 1):
        fx = P.fixes(it["members"])
        act = "Resolve: " + it["title"].replace("|", "/")[:220] + (f" (proposed text: {HOME_NAME[it['home']]} #{it['no']})" if fx else f" (details: {HOME_NAME[it['home']]} #{it['no']})")
        out.append(f"| {k} | {it['severity']} | {len({m['seat'] for m in it['members']}) or 'code'} | {act} | {', '.join([it['id']] + it['also'])} |")
    out += P.page_plan(job, F) + ["", "## 10. Comparison with the previous round", "", P.previous_round(job), "", "## 11. Verdict", ""] + P.verdict(job, [it["f"] for it in majors])
    return "\n".join(out) + "\n"


def major_issues(job, L: Ledger, W) -> str:
    out = head(job, "major_issues")
    for it in L.home_items("major_issues"):
        out += block(L, it, it["no"], "##", job, "major_issues")
    return "\n".join(out + (["No major issue was upheld."] if not L.home_items("major_issues") else [])) + "\n"


def math_audit(job, L: Ledger, W) -> str:
    F = L.F
    base = L.base["math_audit"](job, F, W)
    m2, m3, m4 = "## 2. Issues from the mathematical-rigor seats", "## 3. Equation-check findings", "## 4. Rejected flags"
    top = _note(base.split(m2)[0].rstrip()) if m2 in base else _note(base.rstrip())
    rej = base[base.index(m4):].rstrip() if m4 in base else f"{m4} (kept for the record)\n\n(none)"
    mine = [it for it in L.home_items("math_audit") if it["members"]]
    facts = [it for it in L.home_items("math_audit") if not it["members"]]
    xr = [it for it in L.items if it["lane"] == "math" and it["home"] == "major_issues"]
    out = [top, "", m2, "", "### 2.1 Major math-lane issues (detail in the major-issues report)", ""] + ([xref(it) for it in xr] or ["(none)"]) + ["", "### 2.2 Minor math-lane issues", ""]
    for k, it in enumerate(mine, 1):
        out += block(L, it, k, "####", job, "math_audit")
    out += [m3, ""]
    for k, it in enumerate(facts, 1):
        out += block(L, it, k, "###", job, "math_audit")
    out += ([] if facts else ["(none that are not listed as major issues)", ""]) + [rej]
    return "\n".join(out) + "\n"


def equation_corrections(job, L: Ledger, W) -> str:
    out = head(job, "equation_corrections") + ["Corrections to formulas and statistics whose proposed text changes the mathematics (a fix whose math is unchanged stays with its issue). Each is tied to an issue by id; the "
                                               "analysis, evidence and ruling are in the report the issue index names for that id. *Current* was found in your LaTeX source by code.", ""]
    k = 0
    for it in sorted([i for i in L.items if i["math_fix"]], key=lambda x: x["id"]):
        lead_q = norm(next((m["current"] for m in it["members"] if m.get("located")), ""))
        for x in P.fixes(it["members"]):
            if not _math_changes(x):
                continue
            k += 1
            cur = x["current"].strip()
            same = norm(cur) == lead_q or norm(C.show(job, cur)) == lead_q
            out += [f"## {k}. {it['title']} — [{it['id']}]", "", f"*Analysis: {HOME_NAME[it['home']]} #{it['no']}.*", "",
                    "Current: the sentence quoted under this issue." if same else "Current:", ""]
            if not same:
                out += ["```latex", cur, "```", ""]
            out += ["Proposed:", "", "```latex", str(x["proposed"]).strip(), "```", ""]
    for it in L.items:                                       # confirmed equation-check findings: the problem text lives in the home report
        if it["f"].stage == "S3-math" and it["f"].status == "CONFIRMED":
            k += 1
            out += [f"## {k}. Eq. ({it['f'].location.get('equation', '?')}) — [{it['id']}]", "", f"*Problem and page-image crop: {HOME_NAME[it['home']]} #{it['no']}.*", ""]
    return "\n".join(out + (["No equation correction was proposed."] if not k else [])) + "\n"


def similar_papers(job, L: Ledger, W) -> str:
    F = L.F
    base = L.base["similar_papers"](job, F, W)
    c_head = "## (c) Novelty and attribution (prior-art seats)"
    cut = base.split(c_head)[0]
    c_part = re.split(r"^#{2,4} Issue \d+|^## \(d\)", base.split(c_head, 1)[1], maxsplit=1, flags=re.M)[0] if c_head in base else ""
    tail = base[base.index("## (d) "):] if "## (d) " in base else ""
    mine = L.home_items("similar_papers")
    xr = [it for it in L.items if it["lane"] == "literature" and it["home"] == "major_issues"]
    c_part = "The prior-art seats' assessments are printed once, in section 5 of the model council synthesis report." if c_part.strip() else ""
    out = [own_text(L, _note(cut.rstrip()), "similar_papers"), "", c_head, "", c_part, "", "### Major literature issues (detail in the major-issues report)", ""]
    out += [xref(it) for it in xr] or ["(none)"]
    out += ["", "### Other literature and citation issues", ""]
    for k, it in enumerate(mine, 1):
        out += block(L, it, k, "####", job, "similar_papers")
    out += [own_text(L, tail.strip(), "similar_papers")]
    return "\n".join(out) + "\n"


def grammar_audit(job, L: Ledger, W) -> str:
    F = L.F
    old = L.base["grammar_audit"](job, F, W)
    edits = re.findall(r"^- “(.+?)” → “(.*?)” — (.*)$", old, re.M)
    mine = L.home_items("grammar_audit")
    lang = [it for it in mine if it["lane"] == "language"]
    typ = [it for it in mine if it["lane"] == "typesetting"]
    out = head(job, "grammar_audit") + ["## 1. Summary of systematic issues", ""]
    out += [f"- [{it['id']}] {it['title']} → section 3, issue {i}" for i, it in enumerate(lang, 1)] or ["(no systematic language issue raised by the editorial seats)"]
    note = re.search(r"Each edit quotes the page text.*?\.\s*(?:✔[^\n]*)?", old, re.S)
    out += ["", "## 2. Line-level edits by section", "", (note.group(0).strip() if note else "Each edit quotes the page text (found on the page by code)."), ""]
    by: dict[str, list] = {}
    for q, fx, why in edits:
        by.setdefault(P.section_of(job, q), []).append((q, fx, why))
    for sec, items in by.items():
        out += [f"### {sec}", ""] + [own_text(L, f"- “{q}” → “{fx}” — {w}", "grammar_audit") for q, fx, w in items] + [""]
    out += ["(no line-level edits)", ""] if not edits else []
    out += ["## 3. Notation, wording and consistency (editorial seats)", ""]
    for k, it in enumerate(lang, 1):
        out += block(L, it, k, "###", job, "grammar_audit")
    out += ["## 4. Typesetting (computed by code)", ""]
    for k, it in enumerate(typ, 1):
        out += block(L, it, k, "###", job, "grammar_audit")
    out += [] if typ else ["(nothing found)"]
    return "\n".join(out) + "\n"


def journal_recommendation(job, L: Ledger, W) -> str:
    t = _note(L.base["journal_recommendation"](job, L.F, W))
    s3, s4 = "## 3. Editorial and venue seats", "## 4. "
    if s3 in t and s4 in t.split(s3, 1)[1]:                  # the editorial seats' assessments live in the synthesis (section 5)
        a, b = t.split(s3, 1)
        mark = "*Venue fit per target journal"      # the seat's per-journal venue-fit verdicts belong to this report; only the prose is printed once (synthesis). 20261222c: matches '...:*' and '... (model opinion):*'
        vf = "".join(mark + x.split("\n**")[0].rstrip("\n") + "\n\n" for x in b.split(s4, 1)[0].split(mark)[1:])
        t = a + s3 + "\n\nThe editorial seats' assessments and verdicts are printed once, in section 5 of the model council synthesis report.\n\n" + vf + s4 + b.split(s4, 1)[1]
    return t


def flow_report(job: Path) -> dict:
    """The flow reviewer's report (council/qwen_flow.json, else flow/flow_qwen.json) or {}."""
    for rel in ("council/qwen_flow.json", "flow/flow_qwen.json"):
        p = job / rel
        if p.is_file():
            try:
                return json.loads(p.read_text()).get("report") or {}
            except ValueError:
                return {}
    return {}


LOC = re.compile(r"Sec(?:tion|\.)?\s*([^,¶]+?)\s*,\s*¶\s*(\d+)", re.I)


def flow_feedback(job, L: Ledger, W) -> str:
    """Home section of the flow issues: paper-level verdict first, then the items by section and paragraph (Current -> Proposed in each block)."""
    rep = flow_report(job)
    items = L.home_items("flow_feedback")
    out = head(job, "flow_feedback") + ["## 1. Paper-level verdict", ""]
    verdict = str(rep.get("flow_verdict") or rep.get("assessment") or "").strip()
    out += [P.txt(job, verdict)] if verdict else ["The flow reviewer did not return a paper-level verdict (it runs only when the BRIEF says `flow stage: ON`, and its answer must parse)."]
    code = job / "flow" / "flow_code.json"
    order: list[str] = []
    if code.is_file():
        try:
            sm = json.loads(code.read_text()).get("summary") or {}
            order = [str(x) for x in sm.get("section_order") or []]
            out += ["", f"*Computed by code:* {sm.get('sections', '?')} sections, {sm.get('paragraphs', '?')} paragraphs, mean sentence length {sm.get('mean_sentence_words', '?')} words, "
                        f"mean Flesch reading ease {sm.get('mean_flesch', '?')}."]
        except ValueError:
            pass
    out += ["", "## 2. Feedback by section and paragraph", ""]
    if not items:
        return "\n".join(out + ["No flow or paragraph issue was upheld."]) + "\n"

    def where(it):
        loc = str(it["f"].location.get("where") or P.best(it["members"], "location") or "")
        m = LOC.search(loc)
        return (m.group(1).strip(), int(m.group(2))) if m else (None, 0)

    def rank(it):
        sec, para = where(it)
        idx = next((i for i, t in enumerate(order) if sec and (norm(sec) == norm(t) or norm(sec) in norm(t))), len(order))
        return (sec is not None, idx, norm(sec or ""), para, it["no"])
    cur = "\0"
    for it in sorted(items, key=rank):
        sec, _ = where(it)
        label = f"Section {sec}" if sec else "Paper level"
        if label != cur:
            out += [f"### {label}", ""]; cur = label
        out += block(L, it, it["no"], "####", job, "flow_feedback")
    return "\n".join(out) + "\n"


RENDERERS = {"model_council_synthesis": model_council_synthesis, "expert_review": expert_review, "major_issues": major_issues, "flow_feedback": flow_feedback, "math_audit": math_audit,
             "equation_corrections": equation_corrections, "similar_papers": similar_papers, "grammar_audit": grammar_audit, "journal_recommendation": journal_recommendation}


# ------------------------------------------------------------------ hard check
HEAD_ID = re.compile(r"^#{2,4} Issue \d+ — [^\n]*\n\n\*[^\n]*\* · \[(F-[0-9a-f]{8})\]", re.M)


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
POINTER = re.compile(r"^(\(?same passage as quoted|Raised by:|[✔✘] code \()")   # cross-references by id and per-issue metadata lines (who raised it, which script ran) may repeat


def _boilerplate() -> set[str]:
    return {norm(x) for t in (P.NOTE, DEDUP_NOTE, SINGLE_NOTE) for x in SENT_SPLIT.split(t.strip("* ")) if len(x) > 60}


def sentences_of(text: str) -> list[str]:
    """Prose sentences longer than 60 characters, as printed (markup stripped): fenced code, table headers/separators and pointers excluded."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    lines = text.split("\n")
    out = []
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if re.match(r"^\s*\|[\s:|-]+\|\s*$", ln) or (ln.lstrip().startswith("|") and re.match(r"^\s*\|[\s:|-]+\|\s*$", nxt)):
            continue                                                   # table separator and table header row
        ln = re.sub(r"^[\s>#*\-]*(\d+\.\s+)?", "", ln.replace("|", " ")).replace("**", "").replace("*", "").strip()
        for x in SENT_SPLIT.split(ln):
            x = " ".join(x.split())
            if len(x) > 60 and not POINTER.match(x):
                out.append(x)
    return out


def check_sentences(docs: dict[str, str], cross: bool = True) -> list[str]:
    """Rule (sweep-mk12): no sentence longer than 60 characters appears twice in one document (self-repeat) nor in two documents (cross, when `cross`).
    Package boilerplate (the note under each title) is exempt. Independent of the renderers: reads the finished text only."""
    ok = _boilerplate()
    bad, seen = [], collections.defaultdict(set)
    for n, t in docs.items():
        cnt = collections.Counter(norm(x) for x in sentences_of(t))
        for k, c in cnt.items():
            if k in ok:
                continue
            if c > 1:
                bad.append(f"self-repeat in {n} ({c}x): “{k[:80]}”")
            seen[k].add(n)
    if cross:
        bad += [f"sentence in {len(ns)} documents ({', '.join(sorted(ns))}): “{k[:80]}”" for k, ns in seen.items() if len(ns) > 1]
    return bad


SINGLE_NOTE = " Each issue is printed in full once, in its own part; elsewhere it is named by its id."
PART_WORDS = re.compile(r"\b(major[- ]issues|equation corrections|similar[- ]papers|grammar audit|math audit|expert review|flow and paragraph feedback|"
                        r"model council synthesis|venue recommendation) report\b")


def combine_single(job: Path, docs: dict[str, str], order: list[str], titles: dict[str, str]) -> str:
    """The documents as parts of ONE document: one title, one note, parts A, B, ... in `order`; per-document headers are dropped (they repeat the same facts and note)."""
    try:
        hdr = P.header(job, "model_council_synthesis")
    except Exception:  # noqa: BLE001  (no manuscript facts available: the title and the note still stand)
        hdr = []
    n = P.NOTE
    note = n[:-1] + SINGLE_NOTE + "*" if n.endswith("*") else n + SINGLE_NOTE
    names = [x for x in order if x in docs] + [x for x in docs if x not in order]
    out = [f"# Review — {D.title_of(job)}", ""] + [x for x in hdr if x.startswith(("**Target.**", "**Facts computed by code.**"))] + ["", note, "", "**Parts.** " +
           " · ".join(f"{chr(65 + i)} {titles.get(x, x)}" for i, x in enumerate(names)), ""]
    for i, name in enumerate(names):
        body = []
        skipped_title = False
        for ln in docs[name].split("\n"):
            if not skipped_title and ln.startswith("# "):
                skipped_title = True
                continue
            if ln.startswith(("**Target.**", "**Facts computed by code.**")) or ln.startswith(n[:60]):
                continue
            body.append(ln)
        out += [f"# Part {chr(65 + i)} — {titles.get(name, name)}", ""] + body + [""]
    text = PART_WORDS.sub(lambda m: m.group(1) + " part", "\n".join(out)).replace("in this report", "in this part")
    for _ in range(3):                                       # a removal can expose a new sentence boundary: repeat until stable
        text = print_once(text, note="(printed earlier in this review)")
        if not check_sentences({"review": text}, cross=False):
            break
    return re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"


def check_single(text: str, internal: Path | None = None):
    bad = check_sentences({"review": text}, cross=False)
    if bad and internal is not None:
        internal.mkdir(parents=True, exist_ok=True)
        (internal / "CHECK_NO_REPEAT.md").write_text("# No-repeat check\n\n" + "\n".join(f"- ✘ {b}" for b in bad) + "\n")
    if bad:
        raise DuplicateQuoteError(f"{len(bad)} self-repeat failures in review.md, e.g. {bad[:3]}; see deliverables/internal/CHECK_NO_REPEAT.md")


def check_no_repeat(docs: dict[str, str], ledger_ids: set[str]) -> list[str]:
    """Failures: a manuscript quote (block quote, Current:, grammar edit) printed in more than one report, or one containing/contained in another (>= 8 words);
    two detail blocks for one id; a ledger id with no detail block. Independent of the renderers: it reads the finished text only."""
    bad = []
    where = collections.defaultdict(set)
    for n, t in docs.items():
        for rx in (BQ, CUR, EDIT, MAN):
            for m in rx.finditer(t):
                if not _cited_at(t, m.end()):
                    where[norm(m.group(1))].add(n)
    for q, ns in where.items():
        if q and len(ns) > 1:
            bad.append(f"quote in {len(ns)} reports ({', '.join(sorted(ns))}): “{q[:80]}”")
    qs = [(q, ns) for q, ns in where.items() if len(q.split()) >= 8]
    for i, (q1, n1) in enumerate(qs):
        for q2, n2 in qs[i + 1:]:
            if (q1 in q2 or q2 in q1) and len(n1 | n2) > 1:
                bad.append(f"overlapping quotes in different reports ({', '.join(sorted(n1 | n2))}): “{min(q1, q2, key=len)[:80]}”")
    blocks = collections.Counter(i for t in docs.values() for i in HEAD_ID.findall(t))
    bad += [f"id {i} has {c} detail blocks" for i, c in blocks.items() if c > 1]
    bad += [f"id {i} has no detail block" for i in sorted(ledger_ids - set(blocks))]
    return bad


# ------------------------------------------------------------------ entry point used by package.build
def render_package(job: Path, F: dict, W, base: dict, internal: Path | None = None) -> dict[str, str]:
    """All documents of the package, in package.DOCS order. Raises DuplicateQuoteError (and writes only internal/ files) when the no-repeat check fails.
    `base` maps document name -> the base renderer (job, F, W) -> str; names without a dedup renderer are rendered by their base renderer unchanged."""
    L = Ledger(job, F, base)
    docs: dict[str, str] = {}
    for name in [n for n in OWNER_ORDER if n in P.DOCS] + [n for n in P.DOCS if n not in OWNER_ORDER]:
        render = RENDERERS.get(name)
        text = render(job, L, W) if render else base[name](job, F, W)
        docs[name] = U.redact_text(text)                      # no credential ever reaches a deliverable
    docs = {n: docs[n] for n in P.DOCS}
    ids = {it["id"] for it in L.items}
    bad = check_no_repeat({n: t for n, t in docs.items() if n in RENDERERS}, ids)
    if internal is not None:
        internal.mkdir(parents=True, exist_ok=True)
        L.write(internal / "issue_ledger.jsonl")
        (internal / "lane_audit.md").write_text(L.lane_audit())
        (internal / "CHECK_NO_REPEAT.md").write_text("# No-repeat check\n\n" + ("\n".join(f"- ✘ {b}" for b in bad) if bad else
                                                     f"All checks pass: no manuscript quote is printed in more than one report; each of the {len(ids)} issues has exactly one detail block.") + "\n")
        if bad:
            (internal / "failed_dedup").mkdir(exist_ok=True)
            for n, t in docs.items():
                (internal / "failed_dedup" / f"{n}.md").write_text(t)
    if bad:
        raise DuplicateQuoteError(f"{len(bad)} duplicate-quote failures, e.g. {bad[:3]}; see deliverables/internal/CHECK_NO_REPEAT.md")
    return docs
