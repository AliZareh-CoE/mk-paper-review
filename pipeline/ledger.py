"""S4 findings ledger: every stage's output becomes one append-only list of findings with typed evidence.

One finding = where (page / equation / reference / sentence) + what is claimed + evidence items + status.
Evidence items say who checked them (`by`: code | model | human) and whether the check passed (`verified`).

Status (K-31–K-36; project rule 5 — settled by evidence, never by vote):
  CONFIRMED     independent evidence supports the finding (vision verifier on the page crop; a deterministic fact such
                as "ref [31] is never cited"). Citation verdicts are never CONFIRMED yet: the located quote proves what the
                cited paper says, not that the citation is wrong — that judgement has no independent verifier
  CANDIDATE     detected, not yet verified (lint patterns, citation verdicts without a located quote)
  NEEDS_AUTHOR  checks disagree or cannot decide (UNSTABLE runs, verifier "unsure") — the author reads the evidence
  REJECTED      a verifier or the evidence contradicts it; kept here, never reported

usage: python -m pipeline.ledger <job_dir> [--math verify_out.json ...] [--lints flags.json]
       → <job_dir>/ledger/findings.jsonl (rebuilt from the stage outputs; each finding keeps its provenance)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

STATUSES = ("CONFIRMED", "CANDIDATE", "NEEDS_AUTHOR", "REJECTED")


@dataclass
class Evidence:
    type: str                 # quote | crop | lint | fact | verdict
    by: str                   # code | model | human
    verified: bool
    text: str = ""
    where: str = ""           # "ref [12], p. 4" · "eq. (23) crop" · "manuscript sentence 449"
    source: str = ""          # file it came from


@dataclass
class Finding:
    stage: str                # S0-prepass | S1-citation | S3-math | S3-numbers | S3-council
    kind: str
    claim: str
    location: dict
    status: str
    evidence: list = field(default_factory=list)
    provenance: str = ""
    id: str = ""

    def __post_init__(self):
        assert self.status in STATUSES, self.status
        if not self.id:
            key = json.dumps([self.stage, self.kind, self.location, self.claim[:200]], sort_keys=True, ensure_ascii=False)
            self.id = "F-" + hashlib.sha256(key.encode()).hexdigest()[:8]


# ------------------------------------------------------------------ adapters (one per stage output)
def from_prepass(items: list[dict], src: str) -> list[Finding]:
    out = []
    for i, it in enumerate(items):
        if it.get("check") == "reference_never_cited":
            for rid in it.get("ids", []):
                out.append(Finding("S0-prepass", "reference_never_cited", f"Reference [{rid}] is in the list but never cited in the text.",
                                   {"ref": str(rid)}, "CONFIRMED",
                                   [asdict(Evidence("fact", "code", True, "no citation marker resolves to this id", f"ref [{rid}]", src))],
                                   f"{src}#{i}"))
        elif it.get("check") == "type3_or_unembedded_fonts":
            names = sorted({f.split()[0] for f in it.get("fonts", []) if f.strip()})
            out.append(Finding("S0-prepass", "unembedded_fonts",
                               f"{len(names)} font(s) are not embedded or are Type 3: {', '.join(names[:8])}"
                               f"{' …' if len(names) > 8 else ''}. Publisher PDF checks (e.g. IEEE PDF eXpress) reject these.",
                               {}, "CONFIRMED", [asdict(Evidence("fact", "code", True, "pdffonts: emb = no / Type 3", "manuscript PDF", src))],
                               f"{src}#{i}"))
        else:
            out.append(Finding("S0-prepass", it.get("check", "prepass"), json.dumps(it, ensure_ascii=False)[:300], {},
                               "CANDIDATE", [asdict(Evidence("lint", "code", True, json.dumps(it, ensure_ascii=False)[:300], "", src))],
                               f"{src}#{i}"))
    return out


def from_number_lints(items: list[dict], src: str) -> list[Finding]:
    """Lints prove the pattern is in the text, not that it is an error → CANDIDATE."""
    out = []
    for i, it in enumerate(items):
        text, where = it.get("sentence") or "", f"manuscript sentence {it.get('sentence_index')}"
        ev = [asdict(Evidence("lint", "code", True, text, where, src))]
        if text.strip():          # the lint ran on the manuscript's own text: that sentence is the passage to quote
            ev.append(asdict(Evidence("quote", "code", True, text, where, src)))
        out.append(Finding("S3-numbers", it["lint"], it["detail"], {"sentence_index": it.get("sentence_index"), "span": it.get("span")},
                           "CANDIDATE", ev, f"{src}#{i}"))
    return out


def from_math(flags: list[dict], src: str) -> list[Finding]:
    """Math-seat flags after the vision verifier (verify_flags.py), which reads the page crop, never the OCR (K-14)."""
    # "split": runs flagged the same problem but the verifier confirmed some and rejected others → the author decides
    st = {"confirmed": "CONFIRMED", "rejected": "REJECTED", "unsure": "NEEDS_AUTHOR", "split": "NEEDS_AUTHOR"}
    out = []
    for i, f in enumerate(flags):
        v = f.get("verifier") or {}
        eq = str(f["equation"])
        ev = [asdict(Evidence("verdict", "model", False, f.get("evidence", ""), f"cited by the seat for eq. ({eq})", src))]
        if v:
            ev.append(asdict(Evidence("crop", "model", v.get("verdict") == "confirmed",
                                      f"printed as: {v.get('reads_as', '?')} — {v.get('reason', '')}", f"eq. ({eq}) page crop", src)))
        for m in f.get("members") or []:          # merged runs (merge_math.py): every run's own wording stays visible
            if m["issue"] != f["issue"]:
                ev.append(asdict(Evidence("verdict", "model", False, f"run {m['run']}: {m['issue']} (verifier: {m['verdict']})",
                                          f"eq. ({eq}), run {m['run']}", src)))
        loc = {"equation": eq, "ocr_sensitive": f.get("ocr_sensitive")}
        if f.get("runs"):
            loc.update(runs=f["runs"], n_runs=f.get("n_runs"))
        out.append(Finding("S3-math", "equation_error", f["issue"], loc, st.get(v.get("verdict"), "CANDIDATE"), ev, f"{src}#{i}"))
    return out


NAME = re.compile(r"[A-Za-z][A-Za-z0-9.-]*")


def _named_artifact(tok: str) -> bool:
    """NeMo, VoxPopuli, wav2vec, TED-LIUM3, GPT-2 — not plain acronyms (MIMO, ISAC) or generations (5G, B5G)."""
    if re.fullmatch(r"B?\d+G", tok) or len(tok) < 3:
        return False
    inner_cap = any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok)
    return inner_cap or (any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok))


def pointer_name(sentence: str, rid: str, title: str | None) -> str | None:
    """A named artifact written just before the citation marker that the cited work's title also names
    ("Conformer-CTC model from the NeMo toolkit [36]" → [36] "NeMo: a toolkit …"): a pointer citation. Such flags are
    shown as minor, never hidden."""
    if not title:
        return None
    m = re.search(rf"\[(?:\d+,\s*)*{re.escape(rid)}(?:,\s*\d+)*\]", sentence)
    if not m:
        return None
    before = sentence[max(0, m.start() - 80):m.start()].split()[-6:]
    flat = re.sub(r"[^a-z0-9]", "", title.lower())
    for tok in reversed(before):
        tok = tok.strip("()[],.;:\u201c\u201d\"'")
        if _named_artifact(tok) and re.sub(r"[^a-z0-9]", "", tok.lower()) in flat:
            return tok
    return None


CITE_KIND = {
    "CONTRADICTED": ("citation_contradicted", "Ref [{rid}] states something different from what the sentence attributes to it."),
    "NOT_SUPPORTED": ("citation_not_supported", "Ref [{rid}] does not appear to support what the sentence attributes to it."),
    "NOT_FOUND": ("citation_not_found", "No passage of ref [{rid}] that supports the sentence was found among the passages checked "
                  "(a search of the cited text, not proof of absence)."),
    "CLEARLY_WRONG": ("citation_clearly_wrong", "Ref [{rid}] appears to be on a different topic than what the sentence attributes to it."),
}
CITE_FLAGS = tuple(CITE_KIND)


def from_citations(checks: list[dict], src: str, titles: dict | None = None) -> list[Finding]:
    """S1 lane A. A flag with a located, sentence-like quote from the cited paper → NEEDS_AUTHOR (evidence ready to read);
    without one → CANDIDATE; UNSTABLE → NEEDS_AUTHOR with every run's quotes; self-citation flags are code checks."""
    from pipeline.literature.citations import _usable
    out = []
    for i, c in enumerate(checks):
        loc = {"page": c["page"], "ref": c["rid"], "marker": c["marker"], "marker_index": c["marker_index"],
               "sentence": c["sentence"][:400], "evidence_basis": c["evidence"]}
        rv = c.get("run_verdicts") or []
        if len(rv) > 1:   # seeded independent runs: how many flagged it
            loc.update(runs=[k + 1 for k, v in enumerate(rv) if v in CITE_FLAGS], n_runs=len(rv))
        quotes = [asdict(Evidence("quote", "code", _usable(e),
                                  e["source_span"] if e["found"] else e["quote"],
                                  f"ref [{c['rid']}], " + ("abstract" if e["location"] == "abstract" else
                                                           ", ".join(x for x in (f"p. {e['page']}" if e.get("page") else "",
                                                                                 f"§ {e['section']}" if e.get("section") else "") if x) or "full text"),
                                  src)) for e in c.get("quotes") or []]
        verdict = asdict(Evidence("verdict", "model", False,
                                  f"{c['verdict']}" + (f" (runs: {' / '.join(c['run_verdicts'])})" if c.get("run_verdicts") else ""),
                                  f"judge on {c['evidence']}", src))
        pn = pointer_name(c["sentence"], c["rid"], (titles or {}).get(c["rid"]))
        if pn:
            loc["pointer_name"] = pn
        if c["verdict"] in CITE_FLAGS:
            ok = any(q["verified"] for q in quotes)
            kind, claim = CITE_KIND[c["verdict"]]
            claim = claim.format(rid=c["rid"])
            # A located quote proves what the cited paper SAYS, not that the citation is wrong: the judgement is still one
            # model's. No independent
            # citation verifier yet → the author decides, with the paper's own sentences in front of them.
            out.append(Finding("S1-citation", kind, claim, loc, "NEEDS_AUTHOR" if ok else "CANDIDATE", [verdict] + quotes, f"{src}#{i}"))
        elif c["verdict"] == "UNSTABLE" and any(v in CITE_FLAGS for v in c.get("run_verdicts") or []):
            out.append(Finding("S1-citation", "citation_unstable", f"Judges disagreed on whether ref [{c['rid']}] supports the sentence.",
                               loc, "NEEDS_AUTHOR", [verdict] + quotes, f"{src}#{i}"))
        if c.get("self_citation_flag"):
            out.append(Finding("S1-citation", "self_citation_claim",
                               f"The sentence calls ref [{c['rid']}] the authors' own work, but no manuscript author is on it.", loc, "CANDIDATE",
                               [asdict(Evidence("fact", "code", True, "author-list check (cite_check.self_cite_flags)", f"ref [{c['rid']}]", src))],
                               f"{src}#{i}"))
    return out


def from_council(groups: list[dict], src: str) -> list[Finding]:
    """S3 council issues (pipeline.council issues.json): one finding per merged group. Status comes from the evidence
    (council.status_of): located quote, the seat's own check run by code, the other model family's adjudication."""
    out = []
    for i, g in enumerate(groups):
        lead = g["members"][0]
        ev = []
        for m in g["members"]:
            ev.append(asdict(Evidence("verdict", "model", False, f"{m['seat']} seat ({m['backend']}): {str(m.get('problem', ''))[:600]}",
                                      str(m.get("location", "")), src)))
            if m.get("located"):
                ev.append(asdict(Evidence("quote", "code", True, str(m.get("current", ""))[:600],
                                          f"manuscript {m['located']['in']}", src)))
            c = m.get("check_result")
            if c:
                ev.append(asdict(Evidence("computation", "code", c["status"] == "reproduced",
                                          f"{c['status']}: " + "; ".join(c.get("notes") or [])[:500], "sandboxed check script", src)))
            a = m.get("adjudication")
            if a:
                ev.append(asdict(Evidence("verdict", "model", a["verdict"] in ("VALID", "PARTLY"),
                                          f"{a['verdict']} ({a['by']}{', same family' if a.get('same_family') else ''}): {a.get('reason', '')}",
                                          "adjudication", src)))
        loc = {"where": str(lead.get("location", "")), "severity": g.get("severity") or "minor", "seats": g["seats"],
               "backends": g["backends"], "council": g["members"]}
        claim = f"{g.get('title') or lead.get('title')}: {str(lead.get('problem', ''))[:300]}"
        out.append(Finding("S3-council", f"council_{lead['seat']}", claim, loc, g["status"], ev, f"{src}#{i}"))
    return out


# ------------------------------------------------------------------ build / load
def build(job: Path, math: list[Path] = (), lints: Path | None = None) -> list[Finding]:
    m = job / "manuscript"
    found: list[Finding] = []
    if (m / "prepass.json").exists():
        pre = json.loads((m / "prepass.json").read_text())
        if lints:   # the full lint run supersedes the pre-pass copies of the same lints
            pre = [it for it in pre if not re.match(r"L\d+_", str(it.get("check", "")))]
        found += from_prepass(pre, str(m / "prepass.json"))
    cc = job / "literature" / "citation_checks.json"
    if cc.exists():
        man = job / "literature" / "library" / "manifest.jsonl"
        titles = {json.loads(l)["rid"]: json.loads(l).get("title") for l in man.read_text().splitlines()} if man.exists() else {}
        found += from_citations(json.loads(cc.read_text()), str(cc), titles)
    for p in math:
        found += from_math(json.loads(Path(p).read_text())["flags"], str(p))
    ci = job / "council" / "issues.json"
    if ci.exists():
        found += from_council(json.loads(ci.read_text()), str(ci))
    if lints:
        found += from_number_lints(json.loads(Path(lints).read_text()), str(lints))
    merged: dict[str, Finding] = {}
    for f in found:                    # the same finding reported twice (e.g. two seat runs): one row, both provenances
        if f.id in merged:
            g = merged[f.id]
            g.evidence += [e for e in f.evidence if e not in g.evidence]
            g.provenance += " ; " + f.provenance
        else:
            merged[f.id] = f
    return list(merged.values())


def quotes_of(f: Finding) -> list[dict]:
    """The manuscript or cited passages the report prints for a finding; the package's final gate requires one."""
    ev = [e if isinstance(e, dict) else e.__dict__ for e in (f.evidence or [])]
    out = [{"text": e.get("text", ""), "where": e.get("where", "")} for e in ev if e.get("type") == "quote" and str(e.get("text") or "").strip()]
    cur = (f.location or {}).get("sentence")
    if cur:
        out.append({"text": cur, "where": "citing sentence"})
    return out


def quote_exempt(f: Finding, quotes: list[dict]) -> str:
    """Why a finding may be published without a quote, or ""."""
    if f.stage == "S0-prepass":
        return "code-computed document fact (fonts, uncited reference): no manuscript passage to quote"
    if f.stage == "S3-council" and not (f.location or {}).get("current") and not quotes:
        return "document-level council issue (no passage to quote: format, length or venue of the whole manuscript); same rule as the audit (council.document_level)"
    return ""


def write(found: list[Finding], job: Path) -> list[Finding]:
    """Save the ledger. A finding with nothing to quote cannot be published: it goes to ledger/unquoted.jsonl instead."""
    kept, left = [], []
    for f in found:
        q = quotes_of(f)
        (kept if f.status == "REJECTED" or q or quote_exempt(f, q) else left).append(f)
    save(kept, job)
    (job / "ledger" / "unquoted.jsonl").write_text("".join(json.dumps(asdict(f), ensure_ascii=False) + "\n" for f in left))
    return kept


def save(found: list[Finding], job: Path) -> Path:
    d = job / "ledger"
    d.mkdir(exist_ok=True)
    p = d / "findings.jsonl"
    p.write_text("".join(json.dumps(asdict(f), ensure_ascii=False) + "\n" for f in found))
    return p


def load(job: Path) -> list[Finding]:
    return [Finding(**json.loads(l)) for l in (job / "ledger" / "findings.jsonl").read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--math", type=Path, nargs="*", default=[])
    ap.add_argument("--lints", type=Path, default=None)
    ap.add_argument("--auto", action="store_true", help="use the newest runs/*/math_merged.json and number_lints.json")
    a = ap.parse_args()
    if a.auto:
        runs = sorted(a.job.glob("runs/*/math_merged.json"))
        a.math = a.math or runs[-1:]
        a.lints = a.lints or (a.job / "number_lints.json" if (a.job / "number_lints.json").exists() else None)
    found = build(a.job, a.math, a.lints)
    found = write(found, a.job)
    p = a.job / "ledger" / "findings.jsonl"
    print(p, {s: sum(f.status == s for f in found) for s in STATUSES})


if __name__ == "__main__":
    main()
