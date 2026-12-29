"""No deliverable names an AI model or provider; the manuscript's and cited works' own words stay."""
import json
import shutil
import zipfile

import pytest

from pipeline import neutral as N

CORPUS = N.make_corpus("We compare GPT-4 with our detector. Data: Google Earth Engine. C. E. Shannon.",
                       "A study of Claude Sonnet tells in student essays.")


@pytest.mark.parametrize("text", [
    "raised by mathematical rigor (Claude Sonnet, run 1)", "upheld by Claude Opus", "Claude Opus (fresh context, one issue)",
    '"claude-sonnet-prior_art-9": {}', '{"by": "claude-opus"}', "Reviewed with models of Anthropic: claude-opus-5-6.",
    "Qwen3.8-27B and GLM-5.3-Flash", "gpt-oss-120b", "DeepSeek-V4.1", "Jev (Typesafe API)", "jev_vs_claude.json", "Gemini 2.5", "raw/sonnet_math.json",
    "Claude models in the seats", "OpenAI"])
def test_names_are_rewritten_to_neutral_labels(text):
    assert N.hits(text, CORPUS), text
    assert not N.hits(N.neutral(text, CORPUS), CORPUS), N.neutral(text, CORPUS)


def test_labels():
    assert N.neutral("(Claude Sonnet, run 2); claude-sonnet-editorial-1") == "(Reviewer 2); reviewer-editorial-1"


@pytest.mark.parametrize("text", ["the GPT-4 baseline", "“Google Earth Engine: planetary-scale analysis”", "[3] Claude E. Shannon, 1948.",
                                  "a GLM with a log link", "a magnum opus", "tells of Claude Sonnet in essays", "Google Scholar"])
def test_manuscript_and_cited_words_stay(text):
    assert N.neutral(text, CORPUS) == text
    assert not N.hits(text, CORPUS)


def test_pipeline_attribution_is_not_excused_by_the_manuscript():
    for t in ("raised by methods (Claude Sonnet, run 1)", "claude-sonnet-math-1"):
        assert N.hits(t, CORPUS)
        assert "claude" not in N.neutral(t, CORPUS).lower()


def test_scan_reads_names_text_zip_members_and_tex_breaks(tmp_path):
    (tmp_path / "ok.md").write_text("Reviewer 1; the GPT-4 baseline")
    assert N.scan_package(tmp_path, CORPUS) == []
    (tmp_path / "claude_notes.md").write_text("x")
    (tmp_path / "a.tex").write_text(r"claude-\allowbreak{}sonnet-5")
    (tmp_path / "l.json").write_text(json.dumps([{"by": "claude-opus"}]))
    with zipfile.ZipFile(tmp_path / "w.xlsx", "w") as z:
        z.writestr("docProps/app.xml", "<a>Qwen3</a>")
    bad = "\n".join(N.scan_package(tmp_path, CORPUS))
    for n in ("claude_notes.md", "a.tex", "l.json", "w.xlsx!docProps/app.xml"):
        assert n in bad, bad


@pytest.mark.skipif(not (shutil.which("xelatex") and shutil.which("pdfinfo")), reason="no TeX or poppler")
def test_scan_reads_pdf_metadata(tmp_path):
    import fitz
    d = fitz.open()
    d.new_page().insert_text((72, 72), "clean page")
    d.set_metadata({"author": "Claude Opus"})
    d.save(tmp_path / "r.pdf")
    assert any("metadata" in x for x in N.scan_package(tmp_path))


def test_final_gate_fails_a_package_that_names_a_model(tmp_path):
    from tools import mk_review_gate as G
    pkg = tmp_path / "PACKAGE_x_2026-12-26"
    pkg.mkdir()
    (pkg / "README.md").write_text("Reviewed with models of Anthropic.")
    with pytest.raises(SystemExit):
        G.final(None, pkg)
    gate = json.loads((tmp_path / "FINAL_GATE.json").read_text())
    assert not gate["pass"] and "model or provider name" in gate["problems"][0]
