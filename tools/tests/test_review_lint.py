import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import mk_review_lint as L          # noqa: E402

FX = Path(__file__).resolve().parents[2] / "pipeline/tests/fixtures/gnss_20261222"
JOB = FX / "job"


def rules(pkg, job=JOB):
    return {p["rule"] for p in L.lint(pkg, job)}


def mini(tmp_path, readme="1 issues: 1 major", action="| 1 | major | 1 | Fix | F-1 |", extra=""):
    pkg = tmp_path / "PACKAGE_x_2026-12-22"
    (pkg / "2_sources_md_tex").mkdir(parents=True)
    (pkg / "3_checks").mkdir()
    (pkg / "README.md").write_text(f"# r\n{readme}. Literature stage waived.\n")
    (pkg / "3_checks/ledger.json").write_text(json.dumps([{"id": "F-1", "severity": "major", "stage": "S3-council"}]))
    d = pkg / "2_sources_md_tex"
    for n in L.DOCS:
        (d / f"{n}.md").write_text(f"# {n}\n\ntext\n")
    (d / "expert_review.md").write_text("# e\n\n## 2. Literature\n\ntext\n\n## 9. Prioritized action list\n\n| # | Severity | Seats | Action | Issue |\n|---|---|---|---|---|\n" + action + "\n\n## 11. Verdict\n\nok\n" + extra)
    (d / "major_issues.md").write_text("# m\n\n## Issue 1 — x\n\ntext\n")
    (d / "review.md").write_text("# review\n")
    job = tmp_path
    (job / "council").mkdir()
    (job / "council/model_summary.txt").write_text("A summary.\n")
    (job / "council/issues.json").write_text(json.dumps([{"lead": "a", "severity": "major", "status": "NEEDS_AUTHOR", "members": []}]))
    (job / "PIPELINE_INPUT.json").write_text(json.dumps({"seats": "claude", "literature": "waive"}))
    return pkg, job


def test_consistent_mini_package_passes_except_waiver_page(tmp_path):
    pkg, job = mini(tmp_path)
    assert rules(pkg, job) == {"L8"}            # the waiver sentence is not on the first page of review.md


@pytest.mark.parametrize("rule,kw", [
    ("L1", {"extra": "\n(summary not generated: no local writer model)\n"}),
    ("L2", {"action": ""}),
    ("L3", {"readme": "1 issues: 0 major"}),
    ("L6", {"extra": "\nA note on NeuroGate here.\n"}),
])
def test_mutation_fires_rule(tmp_path, rule, kw):
    pkg, job = mini(tmp_path, **kw)
    assert rule in rules(pkg, job)


def test_l7_missing_section(tmp_path):
    pkg, job = mini(tmp_path)
    p = pkg / "2_sources_md_tex/expert_review.md"
    p.write_text(p.read_text().replace("## 11. Verdict", "## 11. Other"))
    assert "L7" in rules(pkg, job)


def test_l9_not_newest(tmp_path):
    pkg, job = mini(tmp_path)
    (job / "PACKAGE_x_2026-12-22-2").mkdir()
    assert "L9" in rules(pkg, job)


def test_l4_count_mismatch_and_l5_venue(tmp_path):
    pkg, job = mini(tmp_path)
    (pkg / "2_sources_md_tex/review.md").write_text("# review\n\n7 issues: 3 major\n")
    (job / "PIPELINE_INPUT.json").write_text(json.dumps({"seats": "claude", "literature": "waive", "venue": "Journal Q"}))
    r = rules(pkg, job)
    assert {"L4", "L5"} <= r


def test_l8_waiver_sentence_required(tmp_path):
    pkg, job = mini(tmp_path)
    from pipeline import job_state as S
    (pkg / "README.md").write_text("# r\n1 issues: 1 major. " + S.LIT_SENTENCE["waived"] + "\n")
    (pkg / "2_sources_md_tex/review.md").write_text("# review\n\n" + S.LIT_SENTENCE["waived"] + "\n")
    assert rules(pkg, job) == set()


def test_writer_missing_fires(tmp_path):
    pkg, job = mini(tmp_path)
    d = job / "deliverables/internal"
    d.mkdir(parents=True)
    (d / ".writer_cache.prompts.jsonl").write_text(json.dumps({"key": "k", "prompt": "p"}) + "\n")
    assert "WRITER" in rules(pkg, job)
