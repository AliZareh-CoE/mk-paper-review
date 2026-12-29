"""sweep-mk12 (2026-11-12, EXPLORATORY): single review.pdf/review.md by default, --split for the old layout, the flow home section, the within-document
self-repeat rule and the cross-document rule (also for --split output), the code manifest and the script wiring. Synthetic job: no model, no GPU, no network."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import check_package as K
from pipeline import package as P
from pipeline import package_dedup as X
from pipeline.ledger import Finding
from test_package_dedup import FS, QA, QB, QC, QD, QE, job, member  # noqa: F401  (the synthetic-job fixture)

ROOT = Path(__file__).resolve().parents[2]
QF1 = "In the results section the figure for the detection curves is introduced before any detection metric has been defined"
QF2 = "The discussion jumps to the energy argument without saying how it follows from the simulation results above"
VERDICT = "The paper is easy to follow until the results section, where the order of the questions is lost for a reader."
LONG = "This sentence is deliberately longer than sixty characters so that the repeat rule applies to it"


def flow_group(title, quote, loc, severity="minor", proposed="Define the metric first."):
    m = member(f"flow-{title[:5]}", "flow", quote, f"{title} problem text", [{"current": quote, "proposed": proposed, "located": True}])
    m["location"] = loc
    return Finding("S3-council", "issue", f"{title}: details", {"where": loc, "severity": severity, "council": [m]}, "NEEDS_AUTHOR")


@pytest.fixture
def fjob(job):
    FS.append(flow_group("Figure before the metric", QF1, "Sec. Results, ¶4", "major"))
    FS.append(flow_group("Jump to the energy argument", QF2, "Sec. Discussion, ¶1"))
    FS.append(flow_group("Abbreviation used before its definition", QE + " twice", "Sec. Introduction, ¶2"))
    (job / "council").mkdir()
    (job / "council" / "qwen_flow.json").write_text(json.dumps({"seat": "flow", "backend": "qwen", "report": {"flow_verdict": VERDICT, "issues": []}}))
    (job / "flow").mkdir()
    (job / "flow" / "flow_code.json").write_text(json.dumps({"summary": {"sections": 3, "paragraphs": 9, "mean_sentence_words": 21.0, "mean_flesch": 30.5,
                                                                      "section_order": ["Introduction", "Results", "Discussion"]}}))
    return job


def d(job):
    return job / "deliverables"


# ------------------------------------------------------------------ one document by default
def test_default_build_is_one_review_md_and_no_split_folders(fjob):
    P.build(fjob, pdf=False)
    assert (d(fjob) / "review.md").is_file()
    assert not (d(fjob) / "2_sources_md_tex").exists() and not (d(fjob) / "1_deliverables_pdf").exists()
    assert not list(d(fjob).glob("*.pdf"))


def test_each_issue_in_full_once_and_each_quote_once(fjob):
    P.build(fjob, pdf=False)
    t = (d(fjob) / "review.md").read_text()
    ids = [f.id for f in FS]
    heads = X.HEAD_ID.findall(t)
    assert sorted(heads) == sorted(ids)                                  # exactly one detail block per ledger id
    for q in (QA, QB, QC, QD, QE, QF1, QF2):
        assert len(re.findall(re.escape(q), t)) == 1
    assert X.check_sentences({"review": t}, cross=False) == []


def test_part_order_synthesis_major_flow_math_citations_grammar_venue(fjob):
    P.build(fjob, pdf=False)
    t = (d(fjob) / "review.md").read_text()
    parts = re.findall(r"^# Part [A-Z] — (.+)$", t, re.M)
    want = ["Model council synthesis", "Expert peer review", "Major issues", "Flow and paragraph feedback", "Mathematical audit", "Equation corrections",
            "Similar papers and prior art", "Grammar, style and typesetting audit", "Venue recommendation"]
    assert parts == want
    assert t.count(P.NOTE[:60]) == 1                                     # the note under the title is printed once, not once per part


def test_cross_references_by_id_only_elsewhere(fjob):
    P.build(fjob, pdf=False)
    t = (d(fjob) / "review.md").read_text()
    flow_id = next(f.id for f in FS if f.claim.startswith("Figure before the metric"))
    assert re.search(rf"\| flow and paragraph feedback \| \d+ \| {flow_id} \| flow \| major \|", t)       # the index names it, with its home
    assert "this report" not in t
    assert not re.search(r"(?:major issues|similar papers|grammar audit|math audit|equation corrections|flow and paragraph feedback) report\b", t)   # "part", not "report"


def test_readme_names_only_delivered_files(fjob):
    P.build(fjob, pdf=False)
    r = (d(fjob) / "README.md").read_text()
    assert "review.md" in r and "review.pdf" not in r and "1_deliverables_pdf" not in r and "2_sources_md_tex" not in r and "../ledger" not in r


def test_split_builds_the_documents_separately_and_parks_the_single_one(fjob):
    P.build(fjob, pdf=False)
    P.build(fjob, pdf=False, split=True)
    src = d(fjob) / "2_sources_md_tex"
    assert sorted(p.stem for p in src.glob("*.md")) == sorted(P.DOCS)
    assert not (d(fjob) / "review.md").exists() and (d(fjob) / "internal/previous_single/review.md").exists()
    r = (d(fjob) / "README.md").read_text()
    assert "2_sources_md_tex" in r and "1_deliverables_pdf" not in r        # no PDF folder was delivered, so none is promised
    P.build(fjob, pdf=False)                                              # back to the default: the split folder is parked, not delivered
    assert not (d(fjob) / "2_sources_md_tex").exists() and (d(fjob) / "review.md").exists()


def test_build_fails_on_a_self_repeat_and_leaves_no_review(fjob, monkeypatch):
    monkeypatch.setattr(X, "print_once", lambda text, seen=None, note="": text)   # the check is the backstop behind the print-once pass
    P.build(fjob, pdf=False)
    real = X.RENDERERS["major_issues"]
    monkeypatch.setitem(X.RENDERERS, "major_issues", lambda job_, L, W: real(job_, L, W) + f"\n{LONG}.\n\n{LONG}.\n")
    with pytest.raises(X.DuplicateQuoteError):
        P.build(fjob, pdf=False)
    assert not (d(fjob) / "review.md").exists()
    assert "self-repeat in review" in (d(fjob) / "internal/CHECK_NO_REPEAT.md").read_text()


def test_split_build_fails_on_a_sentence_in_two_documents(fjob, monkeypatch):
    monkeypatch.setattr(X, "print_once", lambda text, seen=None, note="": text)   # the check is the backstop behind the print-once pass
    real = X.RENDERERS["major_issues"]
    monkeypatch.setitem(X.RENDERERS, "major_issues", lambda job_, L, W: real(job_, L, W) + f"\n{LONG}.\n")
    monkeypatch.setitem(X.RENDERERS, "grammar_audit", (lambda r: lambda job_, L, W: r(job_, L, W) + f"\n{LONG}.\n")(X.RENDERERS["grammar_audit"]))
    with pytest.raises(X.DuplicateQuoteError):
        P.build(fjob, pdf=False, split=True)


# ------------------------------------------------------------------ flow home section
def test_seat_name_has_flow_in_both_packagers():
    from pipeline import package_claude as PC
    assert "flow" in P.SEAT_NAME and "flow" in PC.SEAT_NAME
    assert "flow" not in P.basis.__code__.co_consts                       # the basis sentence counts the five council seats only
    assert P.tag(Finding("S3-council", "issue", "t: d", {"council": [member("a", "flow", QF1, "p")]}, "NEEDS_AUTHOR"))   # no KeyError for a flow seat


def test_flow_issues_have_their_own_home_even_when_major(fjob):
    P.build(fjob, pdf=False, split=True)
    by = {f.claim.split(":")[0]: f.id for f in FS}
    flow = (d(fjob) / "2_sources_md_tex/flow_feedback.md").read_text()
    assert set(X.HEAD_ID.findall(flow)) == {by["Figure before the metric"], by["Jump to the energy argument"], by["Abbreviation used before its definition"]}
    assert by["Figure before the metric"] not in set(X.HEAD_ID.findall((d(fjob) / "2_sources_md_tex/major_issues.md").read_text()))
    assert by["Figure before the metric"] not in set(X.HEAD_ID.findall((d(fjob) / "2_sources_md_tex/expert_review.md").read_text()))


def test_flow_section_verdict_first_then_by_section_with_current_and_proposed(fjob):
    P.build(fjob, pdf=False, split=True)
    t = (d(fjob) / "2_sources_md_tex/flow_feedback.md").read_text()
    assert t.index("## 1. Paper-level verdict") < t.index(VERDICT) < t.index("## 2. Feedback by section and paragraph")
    i, r, dd = t.index("### Section Introduction"), t.index("### Section Results"), t.index("### Section Discussion")
    assert i < r < dd                                                     # manuscript order from flow_code.json
    assert t.index(QF1) > r and t.index(QF2) > dd
    assert "Current: " in t and "Proposed: “Define the metric first.”" in t
    assert "3 sections, 9 paragraphs" in t


def test_flow_section_without_a_flow_run_says_so(job):
    P.build(job, pdf=False, split=True)
    t = (d(job) / "2_sources_md_tex/flow_feedback.md").read_text()
    assert "did not return a paper-level verdict" in t and "No flow or paragraph issue was upheld." in t


# ------------------------------------------------------------------ check_package: self-repeat and cross-document rules
def mkjob(tmp_path, single, docs):
    job = tmp_path / "job"
    (job / "manuscript").mkdir(parents=True); (job / "ledger").mkdir(); (job / "ledger" / "findings.jsonl").write_text("")
    (job / "manuscript" / "source.tex").write_text("\\begin{document}\nx\n"); (job / "manuscript" / "text_order.txt").write_text("page")
    dd = job / "deliverables"
    if single:
        dd.mkdir(parents=True); (dd / "review.md").write_text(docs["review"]); (dd / "review.pdf").write_text("%PDF")
    else:
        (dd / "2_sources_md_tex").mkdir(parents=True); (dd / "1_deliverables_pdf").mkdir()
        for n in P.DOCS:
            (dd / "2_sources_md_tex" / f"{n}.md").write_text(docs.get(n, f"# {n}\n")); (dd / "1_deliverables_pdf" / f"{n}.pdf").write_text("%PDF")
    return job


def test_check_package_single_passes_clean_and_fails_a_self_repeat(tmp_path):
    ok, _ = K.check(mkjob(tmp_path, True, {"review": f"# R\n\n{LONG}.\n\nShort one.\n"}))
    assert ok == []
    (tmp_path / "x").mkdir()
    bad, _ = K.check(mkjob(tmp_path / "x", True, {"review": f"# R\n\n{LONG}.\n\nOther text.\n\n{LONG}.\n"}))
    assert any("self-repeat in review" in b for b in bad)


def test_check_package_split_fails_the_same_sentence_in_two_documents_but_not_the_shared_note(tmp_path):
    note = P.NOTE
    ok, _ = K.check(mkjob(tmp_path, False, {n: f"# {n}\n\n{note}\n" for n in P.DOCS}))
    assert ok == []                                                       # the note under every title is exempt
    (tmp_path / "x").mkdir()
    bad, _ = K.check(mkjob(tmp_path / "x", False, {"math_audit": f"# m\n\n{LONG}.\n", "grammar_audit": f"# g\n\n{LONG}.\n"}))
    assert any("sentence in 2 documents" in b and "grammar_audit" in b and "math_audit" in b for b in bad)


def test_sentence_rule_units():
    assert X.check_sentences({"a": f"{LONG}. {LONG}."}, cross=False)                   # self
    assert not X.check_sentences({"a": "Short sentence. Short sentence."}, cross=False)    # <= 60 chars is ignored
    assert X.check_sentences({"a": LONG + ".", "b": LONG + "."}, cross=True) and not X.check_sentences({"a": LONG + ".", "b": LONG + "."}, cross=False)
    assert not X.check_sentences({"a": "```\n" + LONG + "\n" + LONG + "\n```"})          # fenced code is not prose
    ptr = "> (same passage as quoted above in this report under [F-00000001]) and more words to be long"
    assert not X.check_sentences({"a": ptr + "\n" + ptr}, cross=False)               # a pointer by id may repeat


# ------------------------------------------------------------------ code manifest


