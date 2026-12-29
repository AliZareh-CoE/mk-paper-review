"""Attacks on the LaTeX upload (council 2026-12-25, table 4.1 row 1). Synthetic files only."""
import os
import pytest
from pipeline import latex_cites

SECRET = "OTHERJOBSECRET4711"


def _job(tmp_path, body):
    other = tmp_path / "otherjob"; other.mkdir()
    (other / "secret.tex").write_text(SECRET)
    src = tmp_path / "mine"; src.mkdir()
    (src / "main.tex").write_text("\\documentclass{article}\\begin{document}Hello. " + body + "\\end{document}\n")
    return src, other


@pytest.mark.parametrize("kind", ["absolute", "dotdot", "symlink", "nobrace", "subfile"])
def test_include_cannot_leave_job_root(tmp_path, kind):
    src, other = _job(tmp_path, "")
    ref = {"absolute": f"\\input{{{other}/secret}}", "dotdot": "\\include{../otherjob/secret}", "symlink": "\\input{link}",
           "nobrace": f"\\input {other}/secret.tex ", "subfile": "\\subfile{../otherjob/secret}"}[kind]
    if kind == "symlink":
        os.symlink(other / "secret.tex", src / "link.tex")
    (src / "main.tex").write_text("\\documentclass{article}\\begin{document}Hello. " + ref + "\\end{document}\n")
    try:
        out = latex_cites._expand_inputs(src, "main.tex")
    except ValueError:
        return
    assert SECRET not in out
