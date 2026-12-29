"""exp55 (2026-11-03): duplication across reports is a bug, enforced by the build. Regression tests for pipeline/package_dedup.py through the DEFAULT build path
(package.build): a clean synthetic job passes; a planted repeated quote fails the build and leaves no document; each report holds only its own lane.
Synthetic job, no model, no GPU, no network."""
import re

import pytest

from pipeline import council as C
from pipeline import deliverables as D
from pipeline import package as P
from pipeline import package_dedup as X
from pipeline.ledger import Finding

QA = "The measured gap shows that the proposed model generalises to every unseen subject in the cohort"
QB = "We use the symbol k for the cluster count and for the kernel width in the second experiment"
QC = "No label permutation control was run so the reported accuracy may reflect leakage between folds"
QD = "The percentage is computed by dividing the improvement by the final value instead of the baseline"
QE = "To our knowledge no earlier method recovers the waveform and not only the envelope of the signal"


def member(i, seat, quote, problem, fix=None, backend="qwen"):
    return {"id": i, "seat": seat, "backend": backend, "located": True, "current": quote, "problem": problem, "evidence": "", "why_it_matters": "", "location": "Results",
            "fix": fix or [], "check_result": None, "adjudication": None}


def group(title, seat, quote, severity, fix=None, extra=None):
    ms = [member(f"{seat}-{title[:6]}", seat, quote, f"{title} problem text", fix)] + (extra or [])
    return Finding("S3-council", "issue", f"{title}: details", {"where": "Results", "severity": severity, "council": ms}, "NEEDS_AUTHOR")


FIX_MATH = [{"current": "gain $=(y-x)/y$", "proposed": "gain $=(y-x)/x$", "located": True}]


FS: list = []                                                    # the findings of the current test job (a Path cannot carry attributes)


def findings():
    return [group("Overclaimed generalisation", "math", QA, "major"),
            group("Symbol k reused for two quantities", "editorial", QB, "minor"),
            group("Permutation control is missing", "methods", QC, "minor"),
            group("Wrong denominator in the percentage", "math", QD, "minor", FIX_MATH),
            group("Novelty claim without citations", "prior_art", QE, "minor")]


@pytest.fixture
def job(tmp_path, monkeypatch):
    j = tmp_path / "job"; j.mkdir()
    FS[:] = findings()
    F = {"all": FS, "rejected": [], "major": [], "minor": []}
    monkeypatch.setattr(D, "findings", lambda job: F)
    monkeypatch.setattr(D, "title_of", lambda job: "T")
    monkeypatch.setattr(D, "Writer", lambda *a, **k: None)
    for name, val in {"assessments": lambda job: [], "strengths": lambda job: [], "wrong_criticisms": lambda job: [], "show": lambda job, q: q}.items():
        monkeypatch.setattr(C, name, val)
    monkeypatch.setattr(P, "header", lambda job, name: [f"# {name}", "", P.NOTE, ""])
    monkeypatch.setattr(P, "basis", lambda job, F: "basis")
    monkeypatch.setattr(P, "previous_round", lambda job: "none")
    monkeypatch.setattr(P, "verdict", lambda job, major: ["verdict"])
    monkeypatch.setattr(P, "page_plan", lambda job, F: [])
    monkeypatch.setattr(P, "references_section", lambda job, F: [])
    monkeypatch.setattr(P, "disagreements", lambda job, fs: [])
    monkeypatch.setattr(P, "section_of", lambda job, q: "Results")
    base = {"model_council_synthesis": "# s\n\n## 1. Seats and models\n\n| seat |\n\n## 5. Other checks\n\n*Checked:* x\n",
            "expert_review": "## 1. Summary of the paper\n\nThe paper does X.\n\n## 2. a\n\n## 3. Strengths\n\n(none)\n\n## 4. b\n",
            "math_audit": "## 0. Verdict\n\nv\n\n## 1. Equation-by-equation audit\n\n(t)\n\n## 2. Issues from the mathematical-rigor seats\n\n## 3. Equation-check findings\n\n"
                          "## 4. Rejected flags (kept for the record)\n\n(none)\n",
            "similar_papers": "## (a) Cited works\n\ntable\n\n## (c) Novelty and attribution (prior-art seats)\n\nassessment\n\n## (d) Related work named in the BRIEF\n\nNone.\n",
            "grammar_audit": "## 2. Line-level edits\n\n- “colour” → “color” — spelling\n",
            "journal_recommendation": "# v\n\ntext\n", "major_issues": "", "equation_corrections": ""}
    for n, t in base.items():
        monkeypatch.setattr(P, n, (lambda t: lambda job, F, W: t)(t))
    return j


def src(job):
    return job / "deliverables" / "2_sources_md_tex"


def doc(job, name):
    return (src(job) / f"{name}.md").read_text()


def home_ids(job, name):
    return set(X.HEAD_ID.findall(doc(job, name)))


# ------------------------------------------------------------------ the default build path
def test_clean_synthetic_job_builds_and_every_issue_has_one_home(job):
    P.build(job, pdf=False, split=True)
    ids = {f.id for f in FS}
    homes = [home_ids(job, n) for n in P.DOCS]
    assert set().union(*homes) == ids and sum(len(h) for h in homes) == len(ids)          # each id in exactly one report body as a detail block
    assert "All checks pass" in (job / "deliverables/internal/CHECK_NO_REPEAT.md").read_text()
    assert (job / "deliverables/internal/lane_audit.md").is_file() and (job / "deliverables/internal/issue_ledger.jsonl").is_file()


def test_reports_hold_only_their_own_lane(job):
    P.build(job, pdf=False, split=True)
    by_title = {f.claim.split(":")[0]: f.id for f in FS}
    assert home_ids(job, "major_issues") == {by_title["Overclaimed generalisation"]}
    assert home_ids(job, "grammar_audit") == {by_title["Symbol k reused for two quantities"]}            # language items only
    assert home_ids(job, "expert_review") == {by_title["Permutation control is missing"]}                # science/design only
    assert home_ids(job, "math_audit") == {by_title["Wrong denominator in the percentage"]}
    assert home_ids(job, "similar_papers") == {by_title["Novelty claim without citations"]}
    gram, exp = doc(job, "grammar_audit"), doc(job, "expert_review")
    assert QC not in gram and QD not in gram and QA not in gram and QE not in gram                  # no science, math or literature quote in the grammar report
    assert QB not in exp and QD not in exp and QA not in exp and QE not in exp                      # no language, math, literature or major quote in the expert report


def test_other_reports_name_an_issue_only_by_id_and_home(job):
    P.build(job, pdf=False, split=True)
    lang = next(f for f in FS if f.claim.startswith("Symbol k"))
    syn = doc(job, "model_council_synthesis")
    assert re.search(rf"\| grammar audit \| 1 \| {lang.id} \| language \| minor \|", syn)           # the issue index lists it once, with its home
    assert QB not in syn and QB not in doc(job, "equation_corrections")


def test_math_fix_lives_in_equation_corrections_not_in_the_math_block(job):
    P.build(job, pdf=False, split=True)
    ec, ma = doc(job, "equation_corrections"), doc(job, "math_audit")
    assert "(y-x)/x" in ec and "(y-x)/x" not in ma and "equation corrections report" in ma


def test_same_sentence_in_two_issues_is_quoted_once_and_pointed_at(job, monkeypatch):
    FS.append(group("Another view of the permutation control", "methods", QA, "minor"))        # QA is already the major issue's sentence
    P.build(job, pdf=False, split=True)
    all_text = "\n".join(doc(job, n) for n in P.DOCS)
    assert len(re.findall(re.escape(QA), all_text)) == 1
    assert "same passage as quoted in the major issues report" in doc(job, "expert_review")


def test_build_is_deterministic(job):
    P.build(job, pdf=False, split=True)
    a = {n: doc(job, n) for n in P.DOCS}
    P.build(job, pdf=False, split=True)
    assert a == {n: doc(job, n) for n in P.DOCS}


# ------------------------------------------------------------------ the net: a repeated quote FAILS the build
def test_planted_repeated_quote_fails_the_build_and_leaves_no_document(job, monkeypatch):
    P.build(job, pdf=False, split=True)                                                                       # a good earlier build whose files must not survive a failing one
    assert (src(job) / "expert_review.md").exists()
    real = X.RENDERERS["expert_review"]
    monkeypatch.setitem(X.RENDERERS, "expert_review", lambda job_, L, W: real(job_, L, W) + f"\n> “{QA}”\n")   # a renderer that forgets the ownership rule
    with pytest.raises(X.DuplicateQuoteError):
        P.build(job, pdf=False, split=True)
    assert not any((src(job) / f"{n}.md").exists() for n in P.DOCS)
    assert "quote in 2 reports" in (job / "deliverables/internal/CHECK_NO_REPEAT.md").read_text()
    assert (job / "deliverables/internal/failed_dedup/expert_review.md").exists()               # kept for diagnosis, outside the deliverable folder


def test_planted_quote_in_a_grammar_edit_also_fails_the_build(job, monkeypatch):
    real = X.RENDERERS["grammar_audit"]
    monkeypatch.setitem(X.RENDERERS, "grammar_audit", lambda job_, L, W: real(job_, L, W) + f"\n- “{QC}” → “fixed” — wording\n")
    with pytest.raises(X.DuplicateQuoteError):
        P.build(job, pdf=False, split=True)


def test_missing_detail_block_fails_the_build(job, monkeypatch):
    real = X.RENDERERS["major_issues"]
    monkeypatch.setitem(X.RENDERERS, "major_issues", lambda job_, L, W: re.sub(r"## Issue 1 — .*?\n\n\*[^\n]*\* · \[F-[0-9a-f]{8}\]", "## dropped", real(job_, L, W), flags=re.S))
    with pytest.raises(X.DuplicateQuoteError):
        P.build(job, pdf=False, split=True)


# ------------------------------------------------------------------ units
def doc_block(qtext, iid):
    return f"## Issue 1 — t\n\n*one model* · [{iid}]\n\n> “{qtext}”\n\n"


def test_check_flags_same_quote_in_two_reports():
    docs = {"expert_review": doc_block(QA, "F-00000001"), "major_issues": doc_block(QA, "F-00000002")}
    assert any("2 reports" in b for b in X.check_no_repeat(docs, {"F-00000001", "F-00000002"}))


def test_check_flags_contained_quote_in_other_report():
    docs = {"expert_review": doc_block(QA, "F-00000001"), "major_issues": doc_block(QA + " in every fold we ran", "F-00000002")}
    assert any("overlapping" in b for b in X.check_no_repeat(docs, {"F-00000001", "F-00000002"}))


def test_check_flags_two_blocks_and_missing_block():
    d = doc_block(QB, "F-00000001")
    assert any("2 detail blocks" in b for b in X.check_no_repeat({"expert_review": d, "math_audit": d.replace("symbol k", "sign k")}, {"F-00000001"}))
    assert any("no detail block" in b for b in X.check_no_repeat({"expert_review": d}, {"F-00000001", "F-00000009"}))


def test_check_negative_control_clean_docs_and_cited_paper_words_pass():
    cited = f"> “{QA}”\n> — ref [3]\n"
    docs = {"expert_review": doc_block(QA, "F-00000001"), "similar_papers": cited, "math_audit": doc_block(QB, "F-00000002")}
    assert X.check_no_repeat(docs, {"F-00000001", "F-00000002"}) == []


def test_registry_gives_the_first_printer_and_points_the_rest():
    r = X.Registry()
    assert r.claim(QA, "major_issues", "F-1") is None
    assert r.claim(QA + " today", "expert_review") == ("major_issues", "F-1")                      # containment of a long quote counts
    assert r.claim(QB, "expert_review") is None and r.claim(QB, "expert_review") == ("expert_review", None)


def test_dedup_step_merges_same_sentence_similar_title(job, monkeypatch):
    FS.append(group("Permutation control is absent", "methods", QC, "minor"))
    P.build(job, pdf=False, split=True)
    lines = [l for l in (job / "deliverables/internal/issue_ledger.jsonl").read_text().splitlines() if '"also_raised_as": ["F-' in l]
    assert len(lines) == 1
