"""Literature stage: route choice, stage order, waiver and judge failure. No network."""
import json

from pipeline import lit_stage


def test_route(monkeypatch):
    for k in ("TYPESAFE_API_KEY", "JEV_API_KEY", "JEVREV_ENV_FILE", "MKPR_JUDGE_URL"):
        monkeypatch.delenv(k, raising=False)
    assert lit_stage.judge_route() == "none"
    monkeypatch.setenv("MKPR_JUDGE_URL", "http://127.0.0.1:1/v1")
    assert lit_stage.judge_route() == "local"
    monkeypatch.setenv("TYPESAFE_API_KEY", "x")
    assert lit_stage.judge_route() == "hosted"


def test_stages_run_and_hosted_failure_falls_back(tmp_path):
    def boom(stage):
        raise RuntimeError("down")

    rc = lit_stage.run_lit(tmp_path, {}, "hosted", lambda s: (0, 1), {"hosted": boom, "local": lambda s: (0, 1)})
    log = json.loads((tmp_path / "literature" / "RUN.json").read_text())
    assert rc == 0 and [r["stage"] for r in log if r["judge"] == "local"] == lit_stage.JEV_STAGES


def test_waived_and_no_route(tmp_path):
    assert lit_stage.run_lit(tmp_path / "a", {}, "waived", None, {}) == 0
    assert lit_stage.run_lit(tmp_path / "b", {}, "none", None, {}) == 1
