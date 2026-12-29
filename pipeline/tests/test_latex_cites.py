from pipeline import latex_cites as LC


def test_author_year_source(tmp_path):
    (tmp_path / "p.bbl").write_text("\\begin{thebibliography}{2}\n\\bibitem[Baevski et~al.(2020)]{baevski2020}\nBaevski, A.\n"
                                    "\\newblock wav2vec 2.0: self-supervised speech.\n\\bibitem[Radford(2021)]{radford2021}\n"
                                    "Radford, A.\n\\newblock CLIP.\n\\end{thebibliography}\n")
    (tmp_path / "p.tex").write_text("Intro text. Progress was energized by Wav2Vec 2.0 \\citep{baevski2020}. "
                                    "% \\cite{ghost}\nAlso \\citet{radford2021, baevski2020} showed transfer.\n\n\\bibliography{p}\n")
    m = tmp_path / "m"; m.mkdir()
    (m / "text_order.txt").write_text("progress was energized by wav2vec\f also radford showed transfer learning\f")
    o = LC.build(tmp_path, "p.tex", m)
    assert o["references"] == {"1": "Baevski, A. wav2vec 2.0: self-supervised speech.", "2": "Radford, A. CLIP."}
    s1 = [x for x in o["markers"] if x["ids"] == [1] and "Wav2Vec" in x["sentence"]]
    assert s1 and s1[0]["sentence"].endswith("Wav2Vec 2.0 [1].") and s1[0]["page"] == 1
    multi = [x for x in o["markers"] if x["ids"] == [2, 1]]
    assert multi and "[2, 1] showed transfer" in multi[0]["sentence"] and multi[0]["page"] == 2
    assert o["unresolved_keys"] == []                                  # the commented-out \cite{ghost} is ignored


def test_bib_reference_string(tmp_path):
    (tmp_path / "p.bib").write_text("@inproceedings{a1,\n  title={Strike (with) a {Pose}: Neural nets},\n  author={Alcorn, Michael A and Li, Qi},\n"
                                    "  booktitle={Proc. CVPR},\n  year={2019},\n  doi={10.1109/x.1}\n}\n@misc{b2, title = \"Deep speech\", year = 2015}\n")
    b = LC.bib_entries(tmp_path)
    assert LC.reference_string(b["a1"], "") == "Alcorn, Michael A, Li, Qi, “Strike (with) a Pose: Neural nets,” Proc. CVPR, 2019. doi:10.1109/x.1"
    assert "“Deep speech,”" in LC.reference_string(b["b2"], "")
    assert LC.reference_string({}, "fallback text") == "fallback text"


def test_inline_thebibliography(tmp_path):
    (tmp_path / "p.tex").write_text("Text \\cite{a}.\n\n\\begin{thebibliography}{9}\n\\bibitem{a} A. Author, ``T,'' 2020.\n\\end{thebibliography}\n")
    m = tmp_path / "m"; m.mkdir(); (m / "text_order.txt").write_text("text\f")
    o = LC.build(tmp_path, "p.tex", m)
    assert o["references"] == {"1": "A. Author, \u201cT,\u201d 2020."} and o["markers"][0]["ids"] == [1]


def test_footnote_and_group_citations(tmp_path):
    (tmp_path / "p.bbl").write_text("\\begin{thebibliography}{3}\n\\bibitem{a} A, ``Alpha.''\n\\bibitem{b} B, ``Beta.''\n"
                                    "\\bibitem{c} C, ``Gamma.''\n\\end{thebibliography}\n")
    (tmp_path / "p.tex").write_text("\\title{My {Robust} Paper}\nEncoders need fine-tuning\\footnote{\\citet{a} is an "
                                    "exception with {nested} braces}. Shown by \\cite{b}, \\cite{c}, and others.\n")
    m = tmp_path / "m"; m.mkdir(); (m / "text_order.txt").write_text("x\f")
    o = LC.build(tmp_path, "p.tex", m)
    fa = [x for x in o["markers"] if x["ids"] == [1]][0]
    assert "exception with nested braces" in fa["sentence"] and "fine-tuning" not in fa["sentence"]   # footnote = own context
    grp = [x for x in o["markers"] if x["ids"] in ([2], [3])]
    assert len(grp) == 2 and all(x["n_group"] == 2 for x in grp)
    assert (m / "source_title.txt").read_text() == "My Robust Paper"
