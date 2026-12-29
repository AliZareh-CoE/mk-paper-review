"""What the report of a driver job says about the judges, the cited papers, the title and long reasons (live test 2026-12-25)."""
import json

from pipeline import driver
from pipeline import package_claude as PC
from pipeline.literature.related import manuscript_head


def lit_job(tmp_path, judges):
    d = tmp_path / "literature"
    d.mkdir()
    (d / "screened.jsonl").write_text(json.dumps({"title": "A work", "screen_choice": "include"}) + "\n")
    (d / "RUN.json").write_text(json.dumps([{"stage": "screen", "judge": j} for j in judges]))
    return tmp_path


def test_hosted_stage_is_not_called_a_local_judge(tmp_path):
    job = lit_job(tmp_path, ["none", "hosted"])
    assert PC.lit_dirs(job) == (None, job / "literature")
    st = PC.lit_state(job)
    assert st["hosted"] and not st["local"]
    assert PC.lit_facts(job)["hosted"]["n_screen"] == 1


def test_local_and_hand_run_hosted_layouts_are_unchanged(tmp_path):
    job = lit_job(tmp_path, ["local"])
    assert PC.lit_dirs(job) == (job / "literature", None)
    (job / "literature_hosted" / "literature").mkdir(parents=True)
    assert PC.lit_dirs(job) == (job / "literature", job / "literature_hosted" / "literature")


def test_running_head_is_not_the_title(tmp_path):
    (tmp_path / "text_order.txt").write_text("JOURNAL OF LATEX RIVA VALO, VOL. 18, NO. 9, RILOKIVA 2020\n\n1\n\n"
                                             "Kivaze-Zemu Lokisobaki Bapeki\nAda Lovelace and Alan Turing\nAbstract - x\n")
    assert manuscript_head(tmp_path)[0] == "Kivaze-Zemu Lokisobaki Bapeki"


def test_a_long_reason_is_cut_at_a_sentence_on_one_line():
    out = driver.shorten("First sentence is here.\n\n" + "A second sentence of some length. " * 40)
    assert "\n" not in out and out.endswith(". […]") and len(out) < 710
    assert driver.shorten("short\ntext") == "short text"


def test_combined_report_keeps_its_title_and_shows_part_headings():
    from pipeline import pdf_render as R
    title, sub, body = R.body_tex("# Review — My Paper\n\ntext\n\n# Part A — Council\n\n## One\n\n# Part B — Expert\n", {})
    assert (title, sub) == ("Review", "My Paper")
    assert "Part A" in body and "Part B" in body


def test_venues_are_ranked_after_the_literature_search(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver.subprocess, "run", lambda cmd, **kw: calls.append(cmd[2]) or type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})())
    run = driver.Run({"literature": "search", "jobs_root": str(tmp_path / "jobs"), "slug": "v", "pdf": "x.pdf"}, None)
    monkeypatch.setattr(run, "tool", lambda args, timeout=0: calls.append(args[1]) or None)
    run.evidence()
    assert calls.index("lit-claude") < calls.index("pipeline.venue_recommend")
