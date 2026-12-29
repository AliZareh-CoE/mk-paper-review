import json
import shutil

import pytest

from pipeline import council as C


def test_json_obj_finds_object_in_prose():
    t = 'Here is my report:\n```json\n{"issues": [{"title": "a {b}", "x": "q\\"uote"}], "strengths": []}\n```\nDone.'
    assert C.json_obj(t)["issues"][0]["title"] == "a {b}"
    assert C.json_obj("no json here") is None
    assert C.json_obj('[["c1", "c2"], ["c3"]]') == [["c1", "c2"], ["c3"]]


def test_printed_values_and_compare():
    out = "INR_dB = 76.1\nPd: 0.9699\nnote text\nkappa range = -56\n"
    v = C.printed_values(out)
    assert v == {"inr_db": 76.1, "pd": 0.9699, "kappa range": -56.0}
    assert C.compare({"INR_dB": 76.0, "Pd": 0.97}, v)[0] == "reproduced"         # within 2 %
    st, notes = C.compare({"INR_dB": 66.0}, v)
    assert st == "differs" and "claimed 66" in notes[0]                           # wrong-sign / wrong-value claims fail
    assert C.compare({"missing": 1.0}, v)[0] == "unverified"                     # not tested ≠ contradicted (A3)
    assert C.compare({"missing": 1.0, "Pd": 0.5}, v)[0] == "differs"
    assert C.compare({}, v)[0] == "no_expectation"
    assert C.compare({"x": -1.0}, {"x": 1.0})[0] == "differs"                      # sign matters (positive/negative control)


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_sandbox_runs_numpy_without_network_or_home(tmp_path):
    code = ("import numpy as np, socket, os\nprint('val =', float(np.sqrt(4.0)))\n"
            "s = socket.socket()\ntry:\n    s.connect(('1.1.1.1', 80)); print('net = 1')\nexcept OSError:\n    print('net = 0')\n"
            "print('home =', int(os.path.exists(os.path.expanduser('~/.ssh'))))\n")
    r = C.sandbox_run(code, tmp_path / "w")
    v = C.printed_values(r["stdout"])
    assert r["rc"] == 0 and v["val"] == 2.0 and v["net"] == 0 and v["home"] == 0
    r = C.sandbox_run("while True: pass\n", tmp_path / "w2", timeout=2)
    assert r["rc"] == 124


def _job(tmp_path):
    j = tmp_path / "job"
    (j / "manuscript").mkdir(parents=True)
    (j / "manuscript" / "source.tex").write_text(
        "\\begin{document}\nThe first valve of the pump $b$ is closed, so that it delivers only to its own tank. "
        "We set the threshold per tested cell for every detector in the bank.\n")
    (j / "manuscript" / "text_order.txt").write_text("page one text")
    return j


def _report(j, backend, seat, issues):
    d = C.council_dir(j)
    (d / f"{backend}_{seat}.json").write_text(json.dumps({"seat": seat, "backend": backend, "report": {"issues": issues}}))


def test_status_rules_and_build(tmp_path):
    j = _job(tmp_path)
    real = {"title": "own path leaks", "severity": "major", "location": "Sec. III-C",
            "current": "The first valve of the pump $b$ is closed, so that it delivers only to its own tank",
            "problem": "fractional delay", "fix": [{"current": "delivers only to its own tank", "proposed": "leaks"}]}
    fake = {"title": "invented", "severity": "major", "current": "a sentence the paper never contains at all", "problem": "x"}
    wrongnum = {"title": "bad number", "severity": "minor", "current": "We set the threshold per tested cell for every detector",
                "problem": "y", "check": {"code": "print('x = 1')", "expect": {"x": 2}}}
    _report(j, "qwen", "math", [real, fake])
    _report(j, "glm", "methods", [wrongnum])
    (C.council_dir(j) / "checks.json").write_text(json.dumps(
        {"glm-methods-0": {"status": "differs", "notes": ["x: printed 1, claimed 2"], "stdout": "x = 1", "rc": 0}}))
    (C.council_dir(j) / "adjudication_glm.json").write_text(json.dumps(
        {"qwen-math-0": {"verdict": "VALID", "reason": "r", "quote": "", "by": "glm", "same_family": False}}))
    out = {g["lead"]: g for g in C.build_issues(j)}
    assert out["qwen-math-0"]["status"] == "NEEDS_AUTHOR"                         # located + upheld by the other family
    assert out["qwen-math-0"]["members"][0]["fix"][0]["located"]
    assert out["qwen-math-1"]["status"] == "REJECTED"                             # quote not in the manuscript
    assert out["glm-methods-0"]["status"] == "REJECTED"                           # its own check contradicts it


def test_invalid_needs_a_located_quote(tmp_path):
    j = _job(tmp_path)
    q = "The first valve of the pump $b$ is closed, so that it delivers only to its own tank"
    _report(j, "qwen", "math", [{"title": "a", "severity": "major", "current": q}, {"title": "b", "severity": "major", "current": q}])
    (C.council_dir(j) / "adjudication_glm.json").write_text(json.dumps({
        "qwen-math-0": {"verdict": "INVALID", "reason": "r", "quote": "none", "by": "glm", "same_family": False},
        "qwen-math-1": {"verdict": "INVALID", "reason": "r", "by": "glm", "same_family": False,
                        "quote": "We set the threshold per tested cell for every detector in the bank."}}))
    out = {g["lead"]: g for g in C.build_issues(j)}
    assert out["qwen-math-0"]["status"] == "CANDIDATE" and "disputed" in out["qwen-math-0"]["members"][0]["status_why"]
    assert out["qwen-math-1"]["status"] == "REJECTED"


def test_adjudication_precedence(tmp_path):
    j = _job(tmp_path)
    d = C.council_dir(j)
    (d / "adjudication_qwen.json").write_text(json.dumps({"qwen-x-0": {"verdict": "VALID", "same_family": True}}))
    (d / "adjudication_glm.json").write_text(json.dumps({"qwen-x-0": {"verdict": "INVALID", "same_family": False}}))
    assert C.adjudications(j)["qwen-x-0"]["verdict"] == "INVALID"


def test_merge_falls_back_on_bad_partition(tmp_path, monkeypatch):
    j = _job(tmp_path)
    q = "The first valve of the pump $b$ is closed, so that it delivers only to its own tank"
    _report(j, "qwen", "math", [{"title": "a", "current": q}, {"title": "b", "current": q}])
    monkeypatch.setattr(C.Qwen, "ask", lambda self, p, max_tokens=0: '[["c0"]]')    # c1 missing → not a partition
    C.run_merge(j, "http://x", "m")
    assert json.loads((C.council_dir(j) / "groups.json").read_text()) == [["qwen-math-0"], ["qwen-math-1"]]
    monkeypatch.setattr(C.Qwen, "ask", lambda self, p, max_tokens=0: '[["c0", "c1"]]')
    C.run_merge(j, "http://x", "m")
    g = C.build_issues(j)
    assert len(g) == 1 and len(g[0]["members"]) == 2


def test_json_obj_repairs_raw_newlines_in_code():
    t = '{"issues": [{"title": "t", "check": {"code": "import math\nprint(\'x =\', math.pi)", "expect": {"x": 3.14159}}}]}'
    r = C.json_obj(t)
    assert r["issues"][0]["check"]["code"].splitlines()[1].startswith("print")


def test_salvage_truncated_report():
    t = ('{"assessment": "sound but", "verdict": "major revision, x", "strengths": [], "issues": [{"title": "a", "severity": "major"}, '
         '{"title": "b", "severity": "minor"}, {"title": "c", "sever')
    r = C.salvage_report(t)
    assert [i["title"] for i in r["issues"]] == ["a", "b"] and r["truncated"] and r["assessment"] == "sound but"
    assert C.salvage_report("no report") is None


def test_parse_report_accepts_bare_list_and_prose():
    r = C.parse_report('Here you go:\n[{"title": "a", "severity": "major"}, "junk", {"title": "b"}]')
    assert [i["title"] for i in r["issues"]] == ["a", "b"]
    assert C.parse_report('{"issues": [{"title": "x"}], "verdict": "ok"}')["verdict"] == "ok"
    assert C.parse_report("nothing") is None
