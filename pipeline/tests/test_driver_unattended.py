"""Four causes of unattended-run failures: a finding with no quote, a source in a sub-folder,
an author-year reference list, and an interpreter that lacks a package. Synthetic inputs only."""
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from pipeline import driver, ledger, preflight, safetex
from pipeline.tests.fake_model import Fake
from tools import mk_review_gate as G

needs_tex = pytest.mark.skipif(not shutil.which("xelatex") or not shutil.which("bwrap"), reason="needs xelatex and bwrap")

SENTENCE = "The model reaches a precision of 58% at the smallest budget."


def test_number_lint_is_published_with_its_sentence_as_the_quote_or_left_out(tmp_path):
    lints = [{"lint": "L6_abstract_vs_body", "detail": "1% vs 50%", "sentence_index": 3, "span": "1%|50%", "sentence": SENTENCE},
             {"lint": "L6_abstract_vs_body", "detail": "no sentence recorded", "sentence_index": 9, "span": "2|3"}]
    (tmp_path / "manuscript").mkdir()
    (tmp_path / "number_lints.json").write_text(json.dumps(lints))
    kept = ledger.write(ledger.build(tmp_path, lints=tmp_path / "number_lints.json"), tmp_path)
    assert [f.claim for f in kept] == ["1% vs 50%"]
    rows = G.ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["quotes"][0]["text"] == SENTENCE and not rows[0].get("quote_exempt")
    left = [json.loads(x) for x in (tmp_path / "ledger" / "unquoted.jsonl").read_text().splitlines()]
    assert [f["claim"] for f in left] == ["no sentence recorded"]


def test_driver_records_a_finding_left_out_for_lack_of_a_quote(tmp_path, monkeypatch):
    run = driver.Run({"jobs_root": str(tmp_path), "slug": "u", "pdf": "x.pdf"}, None)
    (run.cd / "merge").mkdir(parents=True)
    monkeypatch.setattr(run, "assemble", lambda step: None)
    monkeypatch.setattr(driver.C, "all_issues", lambda job: [])

    def tool(args, timeout=0):
        (run.job / "ledger").mkdir()
        (run.job / "ledger" / "unquoted.jsonl").write_text('{"id": "F-00000000"}\n')

    monkeypatch.setattr(run, "tool", tool)
    run.merge()
    assert any("1 finding" in w and "quoted" in w for w in run.state["degraded"]["merge"])


BIB = """@article{menze2012, author={Menze, Bjoern and Ur, Jason}, title={Ritutu tubamuso of bape-nalo zesorivava in Nanabalo Bapebazeze},
journal={PNAS}, year={2012}}
@article{breiman2001, author={Breiman, Leo}, title={Random forests}, journal={Machine Learning}, year={2001}}
"""


def author_year_upload(tmp_path) -> Path:
    """A zip with everything in a sub-folder, natbib author-year, a .bib and no .bbl (the failed job's layout)."""
    body = " ".join(f"Sentence {i} describes the survey window number {i} and the landscape that was mapped in detail." for i in range(30))
    tex = ("\\documentclass{article}\\usepackage[round,authoryear]{natbib}\\begin{document}\n"
           "Nalosovana mounds were mapped across the plain \\citep{menze2012}. A random forest is used \\citep{breiman2001}.\n\n"
           + body + "\n\\bibliographystyle{plainnat}\\bibliography{references}\n\\end{document}\n")
    z = tmp_path / "upload.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("paper/main.tex", tex)
        f.writestr("paper/references.bib", BIB)
    return z


@needs_tex
def test_source_in_a_subfolder_is_checked_and_gives_the_references(tmp_path):
    z = author_year_upload(tmp_path)
    root = safetex.extract(z, tmp_path / "x") / "paper"
    given = shutil.copy(safetex.compile_sandboxed(root, "main.tex", tmp_path / "b"), tmp_path / "given.pdf")
    run = driver.Run({"jobs_root": str(tmp_path / "jobs"), "slug": "s", "pdf": str(given), "latex": str(z), "local_only": "off"}, Fake())
    run.source()
    run.intake()
    assert not run.state["degraded"]
    cit = json.loads((run.m / "citations.json").read_text())
    assert len(cit["references"]) == 2 and len(cit["markers"]) == 2
    assert any("Random forests" in r for r in cit["references"].values())
    summary = json.loads((run.m / "intake.json").read_text())
    assert summary["references"] == 2 and summary["postconditions"]["reference_list_found"] == "pass"


def test_missing_package_stops_at_preflight(tmp_path, monkeypatch):
    real = preflight.importlib.import_module

    def lacking(name, *a):
        if name == "openpyxl":
            raise ModuleNotFoundError("No module named 'openpyxl'", name="openpyxl")
        return real(name, *a)

    monkeypatch.setattr(preflight.importlib, "import_module", lacking)
    fake = Fake()
    out = driver.run_job({"jobs_root": str(tmp_path), "slug": "p", "pdf": "x.pdf", "local_only": "off"}, fake)
    assert out["state"] == "FAILED" and "preflight" in out["reason"] and "openpyxl" in out["reason"]
    assert not fake.calls and not (tmp_path / "p" / "RUN_STATE.json").exists()
