"""Tests for the truthful literature boilerplate, the venue reading and the bib venue list of pipeline/package_claude.py (2026-12-22b). No model, no network."""
import json
from pathlib import Path

from pipeline import council as C
from pipeline import package_claude as PC


def _job(tmp_path: Path, lit=False, venue="Alpha Journal; Beta Letters", bib=True) -> Path:
    j = tmp_path / "job"
    (j / "manuscript").mkdir(parents=True)
    (j / "PIPELINE_INPUT.json").write_text(json.dumps({"venue": venue}))
    (j / "BRIEF.md").write_text("target journals are Gamma and Delta (X)\n")
    if bib:
        (j / "manuscript" / "references.bib").write_text(
            "@article{a1,\n author={X},\n title={{One}},\n journal={Alpha Journal},\n year={2020},\n doi={10.1/x}\n}\n"
            "@article{a2,\n title={Two},\n journal={Alpha Journal},\n year={2021}\n}\n"
            "@inproceedings{p1,\n title={Three},\n booktitle={Proc. of Q \\& R},\n year={2019}\n}\n"
            "@misc{w1,\n title={Web},\n howpublished={\\url{https://e.org}}\n}\n")
    if lit:
        (j / "literature").mkdir()
        (j / "literature" / "citation_checks.json").write_text("[]" + " " * 5)
        (j / "literature" / "LITERATURE_SUMMARY.md").write_text("# S (local judges)\n")
    return j


def test_lit_state_not_run(tmp_path):
    j = _job(tmp_path)
    assert PC.lit_state(j)["ran"] is False
    assert "literature stage not run" in PC.note_text(j)
    assert "plus the" not in PC.note_text(j)


def test_lit_state_run_local(tmp_path):
    j = _job(tmp_path, lit=True)
    s = PC.lit_state(j)
    assert s["ran"] and s["mode"] == "local"
    assert "literature judge" in PC.note_text(j) and "(local)" in PC.note_text(j)


def test_targets_from_pipeline_input_then_brief(tmp_path):
    j = _job(tmp_path)
    assert PC._targets(j) == ["Alpha Journal", "Beta Letters"]
    (j / "PIPELINE_INPUT.json").write_text("{}")
    assert PC._targets(j) == ["Gamma", "Delta"]
    assert "Gamma; Delta" in PC.brief_fields(j)["target"]


def test_candidate_venues_counts_from_bib(tmp_path):
    j = _job(tmp_path)
    md = "\n".join(PC.candidate_venues(j))
    assert "| 1 | Alpha Journal | 2 |" in md and "Q & R" in md and "reference-list counts only" in md
    assert "1. Alpha Journal" in md and "2. Beta Letters" in md


def test_cited_where_published_marks_unverified(tmp_path):
    j = _job(tmp_path)
    md = "\n".join(PC.cited_where_published(j))
    assert "| a1 | Alpha Journal | 2020 | 10.1/x | not verified (literature stage not run) |" in md
    assert "w1" in md and "4 entries" in md


def test_editorial_venue_fit_optional_and_printed():
    rep = {"assessment": "a", "verdict": "v", "strengths": [], "issues": [], "wrong_criticisms": []}
    assert "venue_fit" in C.REPORT_SCHEMA["properties"] and "venue_fit" not in C.REPORT_SCHEMA["required"]
    assert "VENUE FIT" in C.ROLES["editorial"]
    assert "not in this seat's answer" in "\n".join(PC._venue_fit_lines({"venue_fit": []}))
    out = "\n".join(PC._venue_fit_lines({"venue_fit": [{"journal": "A", "verdict": "fits", "reason": "r"}]}))
    assert "| A | fits | r |" in out
