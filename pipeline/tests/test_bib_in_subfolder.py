from pipeline.package_claude import _bib_path


def test_bib_found_in_an_archive_subfolder(tmp_path):
    d = tmp_path / "source_upload" / "paper_top_folder"
    d.mkdir(parents=True)
    (d / "refs.bib").write_text("@article{a, title={T}}")
    assert _bib_path(tmp_path) == d / "refs.bib"
    (d / "references.bib").write_text("@article{b, title={U}}")
    assert _bib_path(tmp_path) == d / "references.bib"


def test_no_bib_stays_none(tmp_path):
    assert _bib_path(tmp_path) is None
