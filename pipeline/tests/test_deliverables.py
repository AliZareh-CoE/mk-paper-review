from pipeline import deliverables as D


def test_md_to_tex_escapes_and_tables():
    tex = D.md_to_tex("# T_1 & 50% $x$\n\n| Ref | Title |\n|---|---|\n| [2] | A_b |\n| [3] | C |\n\n- ✔ ok\n")
    assert "T\\_1 \\& 50\\%" in tex
    assert "{}[2] & A\\_b \\\\" in tex and "{}[3] & C \\\\" in tex        # row never starts with "[" after \\
    assert "{\\symfont ✔}" in tex


def test_writer_quotes_must_be_located(tmp_path, monkeypatch):
    body = "We train on 680,000 muri of tubamupelo and tutulode depevadeba collected from the internet."
    assert D.located(body, "We train on 680,000 muri of tubamupelo and tutulode depevadeba")
    assert D.located(body, "We train on one million muri of audio collected from the web") is None


def test_writer_without_model_is_silent():
    w = D.Writer(None, None)
    assert w.ask("x") == "" and w.ask_json("x") is None


def test_control_characters_stripped():
    assert "nalotu turivaso" in D.md_to_tex("we can use the nalotu\x08 turivaso\x0c here")
    assert "\x08" not in D.md_to_tex("a\x08b")


def test_language_filter_and_cache(tmp_path):
    assert D.OFF_LANE.search("Citation error: Sennrich is the method") and not D.OFF_LANE.search("missing article 'the'")
    w = D.Writer(None, "m", tmp_path / "c.json")
    import hashlib, json
    key = hashlib.sha256("m|False|hello".encode()).hexdigest()
    (tmp_path / "c.json").write_text(json.dumps({key: "cached answer"}))
    w2 = D.Writer(None, "m", tmp_path / "c.json")
    assert w2.ask("hello") == "cached answer" and w2.ask("other") == ""      # cache works without any model


def test_package_checker_catches_violations(tmp_path):
    from pipeline import check_package as K
    from pipeline.package import DOCS
    job = tmp_path / "job"
    (job / "manuscript").mkdir(parents=True); (job / "ledger").mkdir()
    (job / "ledger" / "findings.jsonl").write_text("")
    (job / "manuscript" / "source.tex").write_text("\\begin{document}\nWe derive lovaze-ritu kidezeze barizenari for a "
                                                   "non-losoloso debakiriki muso under non-coherent combining.\n")
    (job / "manuscript" / "text_order.txt").write_text("page")
    src, pdf = job / "deliverables" / "2_sources_md_tex", job / "deliverables" / "1_deliverables_pdf"
    src.mkdir(parents=True); pdf.mkdir(parents=True)
    for n in DOCS:
        (src / f"{n}.md").write_text(f"# {n}\n"); (pdf / f"{n}.pdf").write_text("%PDF")
    good = ("## 3. Strengths\n\n1. **x**  \n   > “We derive lovaze-ritu kidezeze barizenari for a non-losoloso "
            "debakiriki muso”\n\n- Current: “lovaze-ritu kidezeze barizenari for a non-losoloso debakiriki muso”\n")
    (src / "expert_review.md").write_text(good)
    ok, stats = K.check(job)
    assert ok == [] and stats["quotes_checked"] == 1 and stats["fixes_checked"] == 1
    (src / "expert_review.md").write_text(good + "   > “This sentence was invented by a writer model and is not in the paper.”\n"
                                          "- Current: “an invented fix target that the manuscript lacks”\n- cites [F-deadbeef]\n")
    (pdf / "grammar_audit.pdf").unlink()
    bad, _ = K.check(job)
    assert len(bad) == 4 and any("F-deadbeef" in b for b in bad) and any("missing PDF" in b for b in bad)
    assert sum("not in the manuscript" in b for b in bad) == 2


def test_rerender_from_cache_keeps_language_audit(tmp_path):
    import hashlib, json
    from pathlib import Path
    job = tmp_path / "j"; (job / "manuscript").mkdir(parents=True); (job / "deliverables").mkdir()
    page = "We babaze this lorilosoki mulokide mumu at a soki of nalozelori. " * 4
    (job / "manuscript" / "text_order_sanitized.txt").write_text(page + "\f")
    w = D.Writer(None, "m", job / "deliverables" / ".writer_cache.json")
    prompt_start = "Copy-edit this page"
    # simulate a cached answer for the page prompt by running once with a fake model
    calls = []
    class FakeHTTP:
        def post(self, url, json):
            calls.append(json)
            class R:
                def json(self_inner):
                    return {"choices": [{"message": {"content": '[{"quote": "We babaze this lorilosoki mulokide", "problem": "missing that", "fix": "We babaze that this lorilosoki mulokide"}]'}}]}
            return R()
    w.http, w.url = FakeHTTP(), "u"
    md1 = D.language_audit(job, {"all": []}, w)
    w2 = D.Writer(None, "m", job / "deliverables" / ".writer_cache.json")    # no model: cache only
    md2 = D.language_audit(job, {"all": []}, w2)
    assert "babaze that" in md2 and md1 == md2 and len(calls) == 1      # one model call; the re-render used the cache
