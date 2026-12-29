"""Tests for 20261222c: hosted+local literature state, the literature table, the Claude summary file and the model-opinion venue fit. No model, no network."""
import json
from pathlib import Path

from pipeline import package_claude as PC


def _job(tmp_path: Path, local=True, hosted=True) -> Path:
    j = tmp_path / "job"
    (j / "manuscript").mkdir(parents=True)
    if local:
        (j / "literature").mkdir()
        (j / "literature" / "citation_checks.json").write_text(json.dumps([{"rid": "1", "verdict": "SUPPORTED", "evidence": "fulltext", "marker_index": 0}]))
        (j / "literature" / "screened.jsonl").write_text(json.dumps({"screen_choice": "include", "p_include": 0.9, "title": "A"}) + "\n")
    if hosted:
        h = j / "literature_hosted" / "literature"
        h.mkdir(parents=True)
        (h / "screened.jsonl").write_text(json.dumps({"screen_choice": "exclude", "p_include": 0.1, "title": "A"}) + "\n")
        (h / "citation_evidence.json").write_text(json.dumps([{"marker_index": 0, "rid": "1", "evidence": "fulltext", "scores": [0.2]}]))
    return j


def test_state_local_and_hosted(tmp_path):
    s = PC.lit_state(_job(tmp_path))
    assert s["local"] and s["hosted"] and s["mode"] == "local and hosted"


def test_state_hosted_only_and_none(tmp_path):
    assert PC.lit_state(_job(tmp_path, local=False))["mode"] == "hosted"
    assert PC.lit_state(_job(tmp_path / "x", local=False, hosted=False))["ran"] is False


def test_table_names_both_judges(tmp_path):
    t = "\n".join(PC.lit_table(_job(tmp_path)))
    assert "local literature judge" in t and "hosted literature judge" in t and "1 of 1 citation uses ranked" in t


def test_summary_from_file_never_local_writer(tmp_path):
    j = _job(tmp_path)
    assert "local writer" not in PC.summary_claude(j, None)
    (j / "council").mkdir()
    (j / "council" / "model_summary.txt").write_text("The paper does X.\n")
    assert PC.summary_claude(j, None) == "The paper does X."


def test_venue_fit_model_opinion_labelled(tmp_path):
    j = _job(tmp_path)
    (j / "council").mkdir()
    (j / "council" / "venuefit-model-opinion.json").write_text(json.dumps([{"journal": "J1", "verdict": "ok", "reason": "r"}]))
    PC._JOB = j
    try:
        md = "\n".join(PC._venue_fit_lines({}))
    finally:
        PC._JOB = None
    assert "model opinion" in md and "| J1 | ok | r |" in md
