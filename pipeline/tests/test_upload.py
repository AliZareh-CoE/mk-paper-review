"""A source-only upload as a browser leaves it: no PDF, " (n)" names, Figures.zip with __MACOSX, names that differ in case."""
import hashlib
import shutil
import subprocess
import zipfile

import pytest

from pipeline import driver
from pipeline import upload as U

TEX = r"""\documentclass{article}
\usepackage{graphicx}
\input{acronyms.tex}
\begin{document}
%s
\includegraphics[width=2cm]{figures/plot.pdf}
As shown before~\cite{a}.
\bibliographystyle{plain}
\bibliography{references}
\end{document}
"""
BIB = "@article{a, author={A. Writer}, title={Clipping of signals}, journal={J}, year={2020}}\n"


def make(tmp_path, tex=TEX):
    up = tmp_path / "up"
    up.mkdir()
    words = " ".join(f"The measured power ratio of the transmitted waveform number {i} stays bounded." for i in range(40))
    (up / "main (4).tex").write_text(tex % words)
    (up / "references (1).bib").write_text(BIB)
    (up / "acronyms.tex").write_text("% none\n")
    with zipfile.ZipFile(up / "Figures.zip", "w") as z:
        z.writestr("Figures/plot.pdf", b"%PDF-1.4\n")
        z.writestr("__MACOSX/Figures/._plot.pdf", b"junk")
        z.writestr("Figures/.DS_Store", b"junk")
        z.writestr("acronyms.tex", "REPLACED BY THE ARCHIVE")
    return up


def digest(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}


def test_names_are_resolved_in_a_copy_and_the_upload_is_untouched(tmp_path):
    up = make(tmp_path)
    before = digest(up)
    root, main, aliases = U.prepare(up, tmp_path / "job" / "source_upload")
    assert main == "main.tex"
    assert aliases == {"main.tex": "main (4).tex", "references.bib": "references (1).bib", "figures/plot.pdf": "Figures/plot.pdf"}
    assert (root / "main.tex").read_bytes() == (up / "main (4).tex").read_bytes()
    assert not (root / "__MACOSX").exists() and not (root / "Figures" / ".DS_Store").exists()
    assert (root / "acronyms.tex").read_text() == "% none\n"        # an archive never replaces an uploaded file
    assert digest(up) == before


def test_ambiguous_name_is_not_guessed(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "plot.pdf").write_text(d)
    assert U.match(tmp_path, "figures/plot.pdf", (".pdf",)) is None


def test_hostile_archive_inside_the_upload(tmp_path):
    from pipeline import safetex
    up = tmp_path / "up"
    up.mkdir()
    with zipfile.ZipFile(up / "f.zip", "w") as z:
        z.writestr("../evil.tex", "x")
    with pytest.raises(safetex.UnsafeInput):
        U.prepare(up, tmp_path / "job" / "source_upload")
    assert not (tmp_path / "evil.tex").exists()


def test_no_main_file_is_rejected(tmp_path):
    (tmp_path / "up").mkdir()
    r = driver.run_job({"latex": str(tmp_path / "up"), "local_only": "off", "jobs_root": str(tmp_path / "jobs"), "slug": "n"}, None)
    assert r["state"] == "REJECTED" and "documentclass" in r["reason"]


needs_tex = pytest.mark.skipif(not (shutil.which("bwrap") and shutil.which("pdflatex")), reason="no TeX sandbox here")


@needs_tex
def test_driver_builds_the_pdf_with_its_bibliography_and_resumes(tmp_path):
    spec = {"latex": str(make(tmp_path, TEX.replace(r"\includegraphics[width=2cm]{figures/plot.pdf}", ""))), "local_only": "off",
            "jobs_root": str(tmp_path / "jobs"), "slug": "s"}
    r = driver.Run(spec, None)
    r.validate()
    text = subprocess.run(["pdftotext", r.spec["pdf"], "-"], capture_output=True, text=True).stdout
    assert "Clipping of signals" in text and "[1]" in text
    assert driver.Run(spec, None).spec["pdf"] == r.spec["pdf"]      # a restarted process finds the built PDF


@needs_tex
def test_missing_tex_package_is_the_machines_fault(tmp_path):
    up = tmp_path / "up"
    up.mkdir()
    (up / "main.tex").write_text("\\documentclass{article}\\usepackage{nosuchpackagehere}\\begin{document}x\\end{document}")
    r = driver.run_job({"latex": str(up), "local_only": "off", "jobs_root": str(tmp_path / "jobs"), "slug": "m"}, None)
    assert r["state"] == "FAILED" and "nosuchpackagehere.sty is not installed" in r["reason"]
