import json
from pathlib import Path

import httpx
from openpyxl import load_workbook

from pipeline.literature import citations as C, library as L, related as R, workbook as W
from pipeline.literature.run import ingest_inbox


def test_verdict_parse():
    v, q = C._parse('reasoning...\nVERDICT: NOT_SUPPORTED\nQUOTE: "We study OTFS radar."')
    assert v == "NOT_FOUND" and q == ["We study OTFS radar."]   # old label → the weaker reading
    assert C._parse('VERDICT: CONTRADICTED\nQUOTE: "x"')[0] == "CONTRADICTED"
    assert C._parse('VERDICT: NOT_FOUND')[0] == "NOT_FOUND"
    assert C._parse("no lines")[0] == "UNCLEAR"


def _lib(tmp: Path):
    d = tmp / "literature" / "library"
    (d / "pdf").mkdir(parents=True); (d / "text").mkdir()
    e = L.LibraryEntry(rid="3", reference="A. B, “T,” 2020.", resolved=True, title="T", needs_human=True)
    (d / "manifest.jsonl").write_text(json.dumps(e.__dict__) + "\n")
    return d


def test_inbox_ingest(tmp_path):
    d = _lib(tmp_path)
    lit = d.parent
    (lit / "inbox").mkdir()
    (lit / "inbox" / "ref3.pdf").write_bytes(b"%PDF-1.4 not really")
    lib = L.load(d)
    # a file whose identity cannot be verified is refused (it used to be accepted on its name alone);
    # the accepted case, with real PDFs, is in test_browser_retrieval.py
    assert ingest_inbox(lit, lib) == 0
    e = L.load(d)["3"]
    assert e.needs_human and not e.text and (lit / "inbox" / "rejected" / "ref3.pdf").is_file()


def test_protocol_draft_validates_queries(tmp_path):
    (tmp_path / "text_order_sanitized.txt").write_text("A Title Line\nAuthors\n\nAbstract—We study X. Index Terms—x\f")
    reply = {"review_question": "q", "inclusion": "i", "exclusion": "e",
             "queries": ['("unique word" OR UW) AND radar', "bad* query, with comma"]}

    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})
    real = httpx.post
    httpx.post = lambda url, **kw: httpx.Client(transport=httpx.MockTransport(handler)).post(url, **kw)
    try:
        p = R.draft_protocol(tmp_path, "http://x/v1", "m", tmp_path / "proto.json")
    finally:
        httpx.post = real
    assert p["approved"] is False and p["query_problems"]['("unique word" OR UW) AND radar'] == []
    assert p["query_problems"]["bad* query, with comma"]  # wildcard / comma refused by JevRev's validator


def test_search_refuses_unapproved():
    import pytest
    with pytest.raises(PermissionError):
        R.search({"approved": False, "queries": []}, {}, Path("."))


def test_workbook(tmp_path):
    lib = [L.LibraryEntry(rid="1", reference="r", resolved=True, title="t", text="text/ref1.txt", sha256="ab")]
    chk = [C.CitationCheck(0, "[1]", "1", 1, "s", "fulltext", "SUPPORTED", "q", True, [0.9])]
    recs = [{"id": f"d{i}", "title": "t", "year": 2020, "venue": "v", "source_db": "openalex", "doi": None, "citations": 1,
             "already_cited": False, "screen_choice": "include" if i % 2 else "exclude", "p_include": i / 40,
             "retrieve": bool(i % 2), "needs_human": False, "reason": "", "pdf_url": None, "abstract": "a"} for i in range(40)]
    p = W.build(tmp_path / "l.xlsx", library=lib, checks=chk, search_log={"queries": [], "retrieved": 50}, records=recs,
                protocol={"review_question": "q", "queries": ["x"]})
    wb = load_workbook(p)
    assert wb.sheetnames == ["PRISMA", "Evidence", "References", "Citation checks", "Search log", "Records", "Label sample"]
    prisma = dict((r[0], r[1]) for r in wb["PRISMA"].iter_rows(min_row=2, max_row=20, values_only=True))
    assert prisma["  supported (full text, verified quote)"] == 1 and prisma["Records screened (title + abstract)"] == 40
    assert wb["Label sample"].max_row > 1


def test_workbook_strips_control_chars(tmp_path):
    lib = [L.LibraryEntry(rid="1", reference="bad\x0bchar\x02s")]
    W.build(tmp_path / "w.xlsx", library=lib)
    assert load_workbook(tmp_path / "w.xlsx")["References"]["B2"].value == "badchars"


def test_manuscript_head_strips_page_number_and_authors(tmp_path):
    (tmp_path / "text_order_sanitized.txt").write_text(
        "1\nToken Based Layout Design for Paired Widget\nAssembly Systems\n"
        "Alex Example and Sam Sample, Senior Member, IEEE\n\nAbstract—We study frames. Index Terms—x\f")
    title, abstract = R.manuscript_head(tmp_path)
    assert title == "Token Based Layout Design for Paired Widget Assembly Systems"
    assert abstract.startswith("We study frames")


def test_resolve_falls_back_to_crossref_and_does_not_cache_quota(tmp_path):
    def handler(req):
        if "openalex" in req.url.host:
            return httpx.Response(429, headers={"retry-after": "43000", "x-ratelimit-remaining": "0"}, json={})
        if req.url.path == "/works" and "filter" in str(req.url):
            return httpx.Response(200, json={"message": {"items": []}})          # no retraction notice
        return httpx.Response(200, json={"message": {"items": [{"DOI": "10.1/X", "title": ["Covert polarforming for MIMO"],
                                                                "type": "journal-article", "container-title": ["IEEE TWC"],
                                                                "issued": {"date-parts": [[2025]]}}]}})
    lib = L.Library(tmp_path / "lib", client=httpx.Client(transport=httpx.MockTransport(handler)), project_root=tmp_path)
    lib.delay = 0
    import pipeline.literature.scholarly as S
    S.time.sleep = lambda s: None
    e = lib.resolve("1", "A. B, “Covert polarforming for MIMO,” IEEE TWC, 2025.")
    assert e.resolved and e.doi == "10.1/x" and e.is_retracted is False and "resolved via Crossref" in e.notes
    assert [p.name for p in (tmp_path / "lib" / "openalex").iterdir() if not p.name.startswith("cr_")] == [], \
        "a quota failure must not be cached as an OpenAlex 'no match'"


def test_hostile_reference_ids_cannot_escape_library(tmp_path):
    import pytest
    assert L.safe_rid("A.1") == "A.1" and L.safe_rid("12") == "12" and L.safe_rid("3 b") == "3_b"
    for bad in ("..", "../../etc/passwd", "a/../../b", ""):
        with pytest.raises(ValueError):
            L.safe_rid(bad)
    lib = L.Library(tmp_path / "lib", project_root=tmp_path)
    e = lib.fulltext(L.LibraryEntry(rid="../../evil", reference="r", resolved=True))
    assert e.needs_human and "unsafe reference id" in e.notes[-1]
    assert list((tmp_path / "lib" / "pdf").iterdir()) == [] and not (tmp_path / "evil.pdf").exists()


def test_label_sample_is_loadable_by_jevrev(tmp_path):
    from jevrev.validate import load_labels
    from openpyxl import load_workbook
    recs = [{"id": f"d{i}", "title": "t", "year": 2020, "venue": "v", "source_db": "openalex", "doi": None, "citations": 1,
             "already_cited": False, "screen_choice": "exclude", "p_include": i / 40, "retrieve": True, "needs_human": True,
             "reason": "", "pdf_url": None, "abstract": "a"} for i in range(40)]
    p = W.build(tmp_path / "l.xlsx", library=[], records=recs)
    wb = load_workbook(p); ws = wb["Label sample"]
    assert [c.value for c in ws[1]][:2] == ["id", "human_include"]
    ws["B2"] = 1; ws["B3"] = 0; wb.save(p)
    import csv
    rows = list(ws.iter_rows(min_row=2, values_only=True))
    with open(tmp_path / "l.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "human_include"]); [w.writerow([r[0], r[1]]) for r in rows if r[1] is not None]
    assert len(load_labels(tmp_path / "l.csv")) == 2


# ------------------------------------------------------------------ verbatim evidence (evidence.locate, quotes)
from pipeline.literature import evidence as E

SRC = ("Page one text about channels.\f"
       "We propose a dual-function wave-\nform that jointly maximizes the sensing SNR and the communication rate.\n"
       "The beam- former con\ufb01guration is set under a per-antenna power constraint.\fReferences\n[1] A. B, IEEE Trans.")


def test_locate_exact_with_page():
    q = "The beam- former con\ufb01guration is set under a per-antenna power constraint."
    e = E.locate(SRC, q)
    assert e["found"] and e["match"] == "exact" and e["page"] == 2 and e["source_span"] == q


def test_locate_normalized_hyphen_ligature_case():
    e = E.locate(SRC, "we propose a dual-function waveform that jointly maximizes the sensing SNR and the communication rate")
    assert e["found"] and e["match"] == "normalized" and e["page"] == 2
    assert e["source_span"].startswith("We propose a dual-function wave- form")   # the paper's own words, not the model's
    assert E.locate(SRC, "The beamformer configuration is set under a per-antenna power constraint.")["found"]   # ligature fi


def test_locate_rejects_paraphrase_changed_word_and_short_phrase():
    assert not E.locate(SRC, "We propose a dual-function waveform that jointly minimizes the sensing SNR and the communication rate.")["found"]
    assert not E.locate(SRC, "The authors design a waveform maximizing both sensing SNR and rate.")["found"]
    assert not E.locate(SRC, "per-antenna power constraint")["found"]       # < 30 letters/digits: matches by chance
    assert not E.locate("", "We propose a dual-function waveform that jointly maximizes")["found"]
    assert E.where(E.locate(SRC, "nonsense quote that is long enough to be checked here")) == "not found in the cited paper"


def test_locate_abstract_has_no_page():
    e = E.locate("Abstract sentence one is here for testing purposes. Two.", "Abstract sentence one is here for testing purposes.",
                 location="abstract")
    assert e["found"] and e["page"] is None and E.where(e) == "abstract"


def test_parse_quotes_takes_final_block_dedupes_and_caps():
    t = ('Draft QUOTE: "early draft sentence that should be ignored by the parser"\nVERDICT: SUPPORTED\n'
         'QUOTE: "first"\nQUOTE: \u201csecond\u201d\nQUOTE: "first"\nQUOTE: "third"\nQUOTE: "fourth"')
    assert C.parse_quotes(t) == ["first", "second", "third"]


def _it(**kw):
    return {"marker_index": 0, "marker": "[1]", "rid": "1", "page": 3, "sentence": "Ref [1] jointly maximizes SNR and rate.",
            "evidence": "fulltext", "title": "t", "passages": [SRC.split("\f")[1]], "scores": [0.9], "n_ids": 1, **kw}


def _fake_chat(replies):
    calls = []

    async def chat(c, url, model, prompt, thinking, max_tokens):
        calls.append(prompt)
        return replies[len(calls) - 1]
    return chat, calls


def test_verdict_one_locates_quotes_in_whole_paper(monkeypatch):
    import asyncio
    good = "We propose a dual-function wave- form that jointly maximizes the sensing SNR and the communication rate."
    chat, calls = _fake_chat([f'VERDICT: SUPPORTED\nQUOTE: "{good}"\nQUOTE: "a sentence the paper never says anywhere"'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(), asyncio.Semaphore(1), SRC))
    assert r.verdict == "SUPPORTED" and r.quote_verified and r.quote == good and not r.quote_retry and len(calls) == 1
    assert [e["found"] for e in r.quotes] == [True, False] and r.quotes[0]["page"] == 2


def test_verdict_one_retry_then_downgrade(monkeypatch):
    import asyncio
    chat, calls = _fake_chat(['VERDICT: CONTRADICTED\nQUOTE: "a paraphrase that does not occur in the paper text"',
                              'QUOTE: "another invented sentence that is not in the source"'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(), asyncio.Semaphore(1), SRC))
    assert len(calls) == 2 and r.quote_retry and r.verdict == "UNCLEAR" and not r.quote_verified   # no evidence → no verdict
    chat, calls = _fake_chat(['VERDICT: NOT_FOUND', 'QUOTE: "nothing usable"'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(), asyncio.Semaphore(1), SRC))
    assert r.verdict == "NOT_FOUND"   # absence needs no quote; it is never a major issue (deliverables.MINOR_KINDS)
    chat, calls = _fake_chat(['VERDICT: SUPPORTED\nQUOTE: "a paraphrase that does not occur in the paper text"',
                              'QUOTE: "The beam- former con\ufb01guration is set under a per-antenna power constraint."'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(), asyncio.Semaphore(1), SRC))
    assert r.quote_retry and r.verdict == "SUPPORTED" and r.quote_verified and r.quotes[1]["page"] == 2


def test_verdict_one_abstract_quotes(monkeypatch):
    import asyncio
    ab = "This paper studies covert communication in satellite networks. We derive the detection error probability."
    chat, calls = _fake_chat(['ANSWER: A because it is on topic.',
                              'QUOTE: "This paper studies covert communication in satellite networks."'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(evidence="abstract", card="c", abstract=ab), asyncio.Semaphore(1)))
    assert r.verdict == "OK_TOPICAL" and r.quote_verified and r.quotes[0]["location"] == "abstract"
    assert "QUOTE" not in calls[0] and len(calls) == 2   # verdict prompt unchanged from exp21/22; quotes asked separately


def test_env_key_strips_inline_comments(tmp_path):
    (tmp_path / ".env").write_text("A=abc123  # my key\nB=# (paste token here)\nC='q v'\nD=x#y\n")
    assert L._env_key("A", tmp_path) == "abc123"
    assert L._env_key("B", tmp_path) is None          # a placeholder comment is not a value
    assert L._env_key("C", tmp_path) == "q v"
    assert L._env_key("D", tmp_path) == "x#y"         # '#' inside a value (no space before it) is kept


def test_ieee_text_sections_and_location():
    body = {"sec": [{"label": "I.", "title": "Introduction", "p": [{"children": [
        "Radar and communication have converged ", {"xref": {"attr": {"rid": "ref1"}, "children": ["[1]"]}},
        ". Both moved to high frequencies and many antennas."]}],
        "sec": [{"label": "A.", "title": "Scope", "p": ["We study the paired case with marker words only."]}]}]}
    t = L.ieee_text(body)
    assert "§ I. Introduction" in t and "converged [1]." in t and "§ A. Scope" in t
    e = E.locate(t, "We study the paired case with marker words only.")
    assert e["found"] and e["page"] is None and E.where(e) == "§ A. Scope"
    e = E.locate("No page breaks in this API text at all, just one long body of words.",
                 "No page breaks in this API text at all, just one long body")
    assert e["found"] and e["page"] is None and E.where(e) == "full text"


def test_sentence_like():
    assert C.sentence_like("We propose a dual-function waveform that jointly maximizes the sensing SNR.")
    assert not C.sentence_like("maxASD [ns] 42.9° N/A 10.8° 21.7° N/A 40.4° N/A 33.7° 18.0° N/A µASD [ns")
    assert not C.sentence_like("The symbol period Ts ≈ 1/W")          # < 6 words
    assert not C.sentence_like(None)


def test_table_cell_quote_triggers_retry(monkeypatch):
    import asyncio
    src = SRC.replace("\fReferences", "\nN/A 42.9 10.8 21.7 N/A 40.4 N/A 33.7 18.0 N/A 58.4 36.3 15.3\fReferences")
    good = "The beam- former conﬁguration is set under a per-antenna power constraint."
    chat, calls = _fake_chat(['VERDICT: SUPPORTED\nQUOTE: "N/A 42.9 10.8 21.7 N/A 40.4 N/A 33.7 18.0 N/A 58.4 36.3 15.3"',
                              f'QUOTE: "{good}"'])
    monkeypatch.setattr(C, "_chat", chat)
    r = asyncio.run(C.verdict_one(None, "u", "m", _it(), asyncio.Semaphore(1), src))
    assert r.quote_retry and "not usable" in calls[1] and r.quote == good and r.verdict == "SUPPORTED"


def test_combine_runs_unanimous_or_unstable():
    def chk(v, span):
        e = {"quote": span, "found": True, "match": "exact", "location": "fulltext", "page": 1, "section": None,
             "offset": 0, "source_span": span}
        return C.CitationCheck(0, "[1]", "1", 1, "s", "fulltext", v, span, True, [0.9], quotes=[e])
    s1 = "First sentence that is long enough to read as prose."
    s2 = "Second sentence that is also long enough to read."
    same = C.combine_runs([[chk("SUPPORTED", s1)], [chk("SUPPORTED", s1)], [chk("SUPPORTED", s2)]])[0]
    assert same.verdict == "SUPPORTED" and same.run_verdicts == ["SUPPORTED"] * 3 and len(same.quotes) == 2
    mixed = C.combine_runs([[chk("NOT_SUPPORTED", s1)], [chk("SUPPORTED", s1)], [chk("NOT_SUPPORTED", s2)]])[0]
    assert mixed.verdict == "UNSTABLE" and not C.is_problem(mixed)     # no vote: 2/3 flagged is not a flag


def test_bibliography_entry_not_evidence():
    ref = "Elayan, O. Amin, B. Shihada, R. M. Shubair, and M.-S. Alouini, \u201cTerahertz band: The last piece of RF spectrum puzzle for communication systems,\u201d IEEE Open J. Commun. Soc., vol. 1, pp. 1\u201332, 2020."
    assert C.sentence_like(ref) and C.bibliography_entry(ref)
    assert not C.bibliography_entry("In NLOS cases, the majority of measured multipath components have RMS delay spreads below 200 ns.")
    assert not C.bibliography_entry("As shown by Smith et al. in their survey, the delay spread is below 200 ns indoors.")   # one mark only


def test_sampling_reaches_requests(monkeypatch):
    import asyncio
    sent = []

    class FakeResp:
        status_code = 200
        def json(self):
            return {"choices": [{"message": {"content": "VERDICT: SUPPORTED"}}]}

    class FakeClient:
        async def post(self, url, json):
            sent.append(json); return FakeResp()

    async def run(samp):
        if samp:
            C.SAMPLING.set({"temperature": 0, **samp})
        return await C._chat(FakeClient(), "u", "m", "p", False, 10)
    asyncio.run(run(None)); asyncio.run(run({"temperature": 0.6, "top_p": 0.95, "seed": 2}))
    assert sent[0]["temperature"] == 0 and "seed" not in sent[0]
    assert sent[1]["temperature"] == 0.6 and sent[1]["seed"] == 2       # each run its own seed: independent samples


def test_protocol_prompt_includes_cited_titles():
    t = R.PROTO_PROMPT.format(title="T", abstract="A", cited=R.CITED_BLOCK.format(titles="- Covert UAV links"))
    assert "Covert UAV links" in t and "WORKS THE MANUSCRIPT ALREADY CITES" in t
    assert "{cited}" not in R.PROTO_PROMPT.format(title="T", abstract="A", cited="")


def test_network_failure_does_not_abort_library(tmp_path, monkeypatch):
    import httpx
    lib = L.Library(tmp_path / "library", project_root=tmp_path)
    calls = []

    def boom(rid, ref):
        calls.append(rid)
        if rid == "2":
            raise httpx.ReadTimeout("timed out")
        return L.LibraryEntry(rid=rid, reference=ref, resolved=False)
    monkeypatch.setattr(lib, "resolve", boom)
    monkeypatch.setattr(lib, "fulltext", lambda e: e)
    monkeypatch.setattr("pipeline.literature.scholarly.s2_abstracts", lambda dois, client: {})
    out = lib.build({"1": "A. B, “One,” 2020.", "2": "C. D, “Two,” 2021.", "3": "E. F, “Three,” 2022."})
    assert [e.rid for e in out] == ["1", "2", "3"] and calls == ["1", "2", "3"]
    bad = out[1]
    assert bad.needs_human and any("network failure" in n for n in bad.notes)


def test_retrying_client_retries_then_raises(monkeypatch):
    import httpx
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    n = []

    class C:
        def get(self, *a, **k):
            n.append(1)
            if len(n) < 3:
                raise httpx.ConnectError("down")
            return "ok"
    assert L.Retrying(C()).get("u") == "ok" and len(n) == 3
    n.clear()

    class D:
        def get(self, *a, **k):
            n.append(1); raise httpx.ReadTimeout("t")
    import pytest
    with pytest.raises(httpx.ReadTimeout):
        L.Retrying(D()).get("u")
    assert len(n) == 3


def test_retrying_attaches_credentials_per_host(tmp_path):
    (tmp_path / ".env").write_text("OPENALEX_KEY=oa123\nSEMANTIC_SCHOLAR_API_KEY=s2abc\n")
    seen = []

    class C:
        def get(self, url, **kw):
            seen.append((url, kw)); return "ok"
        post = get
    r = L.Retrying(C(), root=tmp_path)
    r.get("https://api.openalex.org/works", params={"search": "x"})
    r.post("https://api.semanticscholar.org/graph/v1/paper/batch", json={})
    r.get("https://export.arxiv.org/api/query", params={"q": 1})
    assert seen[0][1]["params"] == {"search": "x", "api_key": "oa123"}
    assert seen[1][1]["headers"] == {"x-api-key": "s2abc"}
    assert seen[2][1]["params"] == {"q": 1} and "headers" not in seen[2][1]     # keys never sent to other hosts


# ---------------------------------------------------------------- 3GPP specs via ETSI, long-source prefilter
LISTING = ('  4/9/2024  9:05 AM        &lt;dir&gt; <A HREF="/deliver/etsi_ts/138200_138299/138213/17.08.00_60/">x</A><br>'
           '  1/9/2025  9:05 AM        &lt;dir&gt; <A HREF="/deliver/etsi_ts/138200_138299/138213/18.04.00_60/">x</A><br>'
           ' 10/6/2025  9:05 AM        &lt;dir&gt; <A HREF="/deliver/etsi_ts/138200_138299/138213/19.01.00_60/">x</A><br>'
           '  4/9/2026  9:05 AM        &lt;dir&gt; <A HREF="/deliver/etsi_ts/138200_138299/138213/19.03.00_60/">x</A><br>')


def test_spec_of():
    from pipeline.literature.library import spec_of
    assert spec_of('3GPP, "NR; Balozede layer procedures," TS 38.213, 2025.') == ("TS", "38", "213")
    assert spec_of("3GPP TR~38.901 V17.0.0") == ("TR", "38", "901")
    assert spec_of("A. Author, TS 38.213 lookalike without the body") is None
    assert spec_of("3GPP, a white paper, 2024") is None


def test_pick_version():
    from pipeline.literature.library import pick_version
    assert pick_version(LISTING, "3GPP TS 38.213 V18.4.0")[0].endswith("18.04.00_60/")
    assert pick_version(LISTING, "3GPP TS 38.213, Rel-17")[0].endswith("17.08.00_60/")
    assert pick_version(LISTING, "3GPP TS 38.213, 2025")[0].endswith("19.01.00_60/")     # dated ≤ 2025
    assert pick_version(LISTING, "3GPP TS 38.213")[0].endswith("19.03.00_60/")           # newest
    assert pick_version("<html>nothing</html>", "3GPP TS 38.213") is None


def test_prefilter_keeps_relevant_in_order():
    from pipeline.literature.citations import prefilter
    paras = [f"filler paragraph number {i} about unrelated scheduling topics" for i in range(50)]
    paras[7] = "the preamble format and root sequence index for sonatu mukiri"
    paras[31] = "sonatu mukiri preamble detection uses the zadoff chu root sequence"
    out = prefilter("The SODE preamble uses a Zadoff-Chu root sequence for sonatu mukiri", paras, keep=5)
    assert len(out) == 5 and paras[7] in out and paras[31] in out
    assert out.index(paras[7]) < out.index(paras[31])
    assert prefilter("x", paras[:3], keep=5) == paras[:3]


