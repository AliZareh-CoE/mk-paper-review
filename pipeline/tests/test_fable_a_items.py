"""Tests for the approved items of docs/FABLE_PLAN_2026-10-30.md: A1 credentials, A3 BRIEF target + venue in the package, A4 reference
titles, A7 phase 3b. (A5, the web interface, is in ui/tests/test_fable_a5.py.) Every item: a positive control (the defect is fixed), a
negative control (what must NOT change does not), determinism (same input, same bytes). EXPLORATORY; no GPU, no network, no model."""
import json
import socket
import subprocess
from pathlib import Path

import httpx
import pytest

from pipeline import check_package as CP
from pipeline import council as C
from pipeline import deliverables as D
from pipeline import package as P
from pipeline import urlsafe as U
from pipeline import venue_recommend as V
from pipeline.literature import library as L
from tools.resolve_refs import title_of

ROOT = Path(__file__).resolve().parents[2]
KEY = "S3CR3T-KEY-VALUE-123"          # a made-up value: no real key is ever written into a test


# ============================================================ A1: credentials
@pytest.mark.parametrize("url,want", [
    ("https://api.openalex.org/sources?search=x&api_key=" + KEY + "&per-page=5", "https://api.openalex.org/sources?search=x&per-page=5"),
    ("https://a.org/s?api_key=" + KEY + "&q=1", "https://a.org/s?q=1"),
    ("https://a.org/s?api_key=" + KEY, "https://a.org/s"),
    ("https://a.org/s?q=1&token=" + KEY + "&mailto=a@b.c", "https://a.org/s?q=1"),
    ("https://a.org/s?q=1&APIKEY=" + KEY, "https://a.org/s?q=1"),
    ("https://a.org/s?q=1&x-api-key=" + KEY + "#frag", "https://a.org/s?q=1#frag"),
])
def test_a1_clean_url_removes_credential_parameters(url, want):
    assert U.clean_url(url) == want and KEY not in U.clean_url(url)


def test_a1_negative_control_innocent_urls_are_untouched():
    for u in ["https://a.org/s?q=1&per-page=5", "https://a.org/s?turkey=1&keyword=api&monkey=2", "https://doi.org/10.1109/tap.2022.3197272",
              "https://a.org/s?tokens=5&authors=x", "plain text without a url"]:
        assert U.clean_url(u) == u


def test_a1_redact_text_headers_and_bare_pairs_and_idempotence():
    t = f"GET https://x/y?mailto=a@b.c&token={KEY} ok; x-api-key: {KEY} and api_key={KEY} end"
    r = U.redact_text(t)
    assert KEY not in r and U.leaks(r) == [] and U.redact_text(r) == r
    assert U.redact_text(t) == U.redact_text(t)                                            # determinism


def test_a1_leaks_reports_lines_and_names_never_values():
    out = U.leaks(f"clean line\nsecret x-api-key: {KEY}\nand api_key={KEY}")
    assert out == ["line 2: x-api-key", "line 3: api_key"]
    assert all(KEY not in o for o in out)


def _deliverables(tmp_path, md_text, internal_text=None):
    d = tmp_path / "deliverables"
    (d / "2_sources_md_tex").mkdir(parents=True)
    (d / "1_deliverables_pdf").mkdir()
    (d / "2_sources_md_tex" / "similar_papers.md").write_text(md_text)
    if internal_text:
        (d / "internal").mkdir()
        (d / "internal" / "run.log").write_text(internal_text)
    return d


def test_a1_package_check_fails_on_a_leaked_credential_without_echoing_it(tmp_path):
    d = _deliverables(tmp_path, f"| src | https://api.openalex.org/s?api_key={KEY} |\nok\n")
    bad = CP.credential_leaks(d)
    assert len(bad) == 1 and "similar_papers.md" in bad[0] and "api_key" in bad[0] and KEY not in bad[0]
    d2 = _deliverables(tmp_path / "b", "x-api-key header was used\n")
    assert len(CP.credential_leaks(d2)) == 1


def test_a1_package_check_passes_a_clean_package_and_ignores_internal_logs(tmp_path):
    d = _deliverables(tmp_path, "| src | https://api.openalex.org/s?q=1 |\n", internal_text=f"api_key={KEY}\n")
    assert CP.credential_leaks(d) == []                                                    # internal/ is the run's own log area, not a deliverable


def test_a1_package_check_reads_pdf_text(tmp_path):
    fitz = pytest.importorskip("fitz")
    if not __import__("shutil").which("pdftotext"):
        pytest.skip("pdftotext not installed")
    d = _deliverables(tmp_path, "clean\n")
    for name, text in (("leaky.pdf", f"url with api_key={KEY}"), ("clean.pdf", "nothing to see")):
        doc = fitz.open(); doc.new_page().insert_text((72, 72), text); doc.save(d / "1_deliverables_pdf" / name); doc.close()
    bad = CP.credential_leaks(d)
    assert len(bad) == 1 and "leaky.pdf" in bad[0] and KEY not in bad[0]


def test_a1_check_package_itself_fails_on_a_leak(tmp_path, monkeypatch):
    """Through check(), not only credential_leaks(): the rule is part of the package check and its exit status."""
    job = tmp_path / "job"
    d = job / "deliverables"
    (d / "2_sources_md_tex").mkdir(parents=True); (d / "1_deliverables_pdf").mkdir()
    for name in CP.DOCS:
        (d / "2_sources_md_tex" / f"{name}.md").write_text("clean text\n")
        (d / "1_deliverables_pdf" / f"{name}.pdf").write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(CP, "findings", lambda j: {"all": []})
    monkeypatch.setattr(CP, "displayed_located", lambda j: set())
    monkeypatch.setattr(CP, "credential_leaks", CP.credential_leaks)
    bad, _ = CP.check(job)
    assert [b for b in bad if "credential" in b] == []                                   # clean package: no credential message
    (d / "2_sources_md_tex" / "similar_papers.md").write_text(f"https://api.openalex.org/s?api_key={KEY}\n")
    bad, _ = CP.check(job)
    leak = [b for b in bad if "credential" in b]
    assert len(leak) == 1 and "similar_papers.md" in leak[0] and KEY not in "\n".join(bad)


def test_a1_package_build_redacts_what_the_writers_produce(tmp_path, monkeypatch):
    job = tmp_path / "job"; job.mkdir()
    monkeypatch.setattr(P, "DOCS", ["fake_doc"])
    monkeypatch.setattr(P, "fake_doc", lambda job, F, W: f"see https://api.openalex.org/s?q=1&api_key={KEY} and x-api-key: {KEY}", raising=False)
    monkeypatch.setattr(D, "findings", lambda job: {})
    monkeypatch.setattr(D, "Writer", lambda *a, **k: None)
    monkeypatch.setattr(D, "title_of", lambda job: "T")
    P.build(job, pdf=False, split=True)
    text = (job / "deliverables" / "2_sources_md_tex" / "fake_doc.md").read_text()
    assert KEY not in text and U.leaks(text) == [] and "https://api.openalex.org/s?q=1" in text
    P.build(job, pdf=False)                                    # default: one review.md, same redaction
    one = (job / "deliverables" / "review.md").read_text()
    assert KEY not in one and U.leaks(one) == [] and "https://api.openalex.org/s?q=1" in one


def test_a1_library_records_only_clean_fulltext_urls(tmp_path):
    e = L.LibraryEntry(rid="1", reference="r")
    e.fulltext_url = U.clean_url(f"https://x.org/a.pdf?api_key={KEY}")
    assert e.fulltext_url == "https://x.org/a.pdf"
    assert "clean_url(url)" in (ROOT / "pipeline/literature/library.py").read_text()


# ============================================================ A3: shared brief_target, venue named in the package
def _job(tmp_path, brief, venues, with_pdf=False):
    job = tmp_path / "job"
    (job / "literature" / "library").mkdir(parents=True)
    (job / "literature" / "library" / "manifest.jsonl").write_text("\n".join(
        json.dumps({"rid": str(i + 1), "title": f"Paper {i}", "venue": v, "year": 2020, "reference": f"ref {i}", "resolved": True}) for i, v in enumerate(venues)))
    (job / "manuscript").mkdir()
    (job / "manuscript" / "text_order.txt").write_text("My Title\nAn Author\n\fsecond page\n")        # title_of(job) reads the first page
    if brief is not None:
        (job / "BRIEF.md").write_text(brief)
    return job


def test_a3_brief_fields_reads_every_target_form(tmp_path):
    for k, (brief, want) in enumerate([("**Format/target:** IEEE Trans. X, 12 pages\nmore", "IEEE Trans. X, 12 pages"),
                                       ("Target venue: IEEE Transactions on Y (as printed on the manuscript). Page limit: not specified.", "IEEE Transactions on Y"),
                                       ("Target: Journal Z\n", "Journal Z")]):
        job = _job(tmp_path / f"case{k}", brief, [])
        assert P.brief_fields(job).get("target") == want


def test_a3_negative_control_original_form_is_read_exactly_as_before(tmp_path):
    line = "**Format/target:** IEEE Trans. X, 12-page limit. Page limit: 12"
    assert V.brief_target(line) == "IEEE Trans. X, 12-page limit. Page limit: 12"     # not trimmed: review content must not change
    assert P.brief_fields(_job(tmp_path, line, []))["page_limit"] == 12
    assert "target" not in P.brief_fields(_job(tmp_path / "n", "Manuscript: 'x'. Page limit: 6.", []))


def test_a3_journal_recommendation_names_ranked_venues_and_keeps_the_check_sentence(tmp_path, monkeypatch):
    job = _job(tmp_path, "Target venue: Journal A\nManuscript: 'My Title'\n", ["Journal A"] * 3 + ["Journal B"] * 2 + ["Journal C"])
    monkeypatch.setattr(C, "pages", lambda j: 5)
    monkeypatch.setattr(socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("package_block must not use the network")))
    doc = P.journal_recommendation(job, {"all": []}, None)
    assert "Journal A" in doc.split("## 2. Candidate venues, ranked by evidence")[1].split("## 3.")[0]
    assert doc.index("Journal A") < doc.index("Journal B") < doc.index("Journal C")       # ranked by count
    assert "Check the current call for papers on the venue's own website" in doc          # kept
    assert "[UNVERIFIED: no page of the journal could be fetched and read]" in doc          # no cache: evidence is not invented
    assert "evidence not fetched in this run" in doc
    assert doc == P.journal_recommendation(job, {"all": []}, None)                        # determinism


def test_a3_empty_reference_list_says_cannot_rank(tmp_path, monkeypatch):
    job = _job(tmp_path, "Target: Journal Z\n", [])
    monkeypatch.setattr(C, "pages", lambda j: 5)
    doc = P.journal_recommendation(job, {"all": []}, None)
    assert "**Cannot rank.**" in doc and "Journal Z" in doc and "Check the current call" in doc


def test_a3_cache_is_used_when_fresh_and_ignored_when_the_reference_list_changed(tmp_path, monkeypatch):
    job = _job(tmp_path, "Manuscript: 'T'\n", ["Journal A"] * 2)
    monkeypatch.setattr(C, "pages", lambda j: 5)
    page = ("This page names Journal A. " * 30) + "Regular Papers must not exceed 12 pages in length."
    fetcher = type("F", (), {"get": lambda self, url, params=None: (
        V.Resp(200, json.dumps({"results": [{"display_name": "Journal A", "homepage_url": "https://www.ex.org/a", "issn_l": "1111-2222", "is_oa": False,
                                             "apc_usd": 10, "host_organization_name": "Ex Org"}]}).encode(), url, "application/json") if "openalex" in url else
        V.Resp(200, b'<a class="result__a" href="https://www.ex.org/a/authors">x</a>', url) if "duckduckgo" in url else
        V.Resp(200, f"<html><body><p>{page}</p></body></html>".encode(), url, "text/html"))})()
    md, meta = V.recommend(job, tmp_path / "sources", fetcher, "2026-10-30", n=1)
    V.write_cache(job, meta)
    doc = "\n".join(V.package_block(job))
    assert "Regular Papers must not exceed 12 pages in length." in doc and "evidence not fetched" not in doc
    (job / "literature" / "library" / "manifest.jsonl").write_text((job / "literature" / "library" / "manifest.jsonl").read_text() + "\n" +
                                                                    json.dumps({"rid": "9", "title": "x", "venue": "Journal Q", "resolved": True}))
    doc2 = "\n".join(V.package_block(job))
    assert "Regular Papers must not exceed 12 pages" not in doc2 and "different reference list" in doc2          # stale cache is never shown


def test_a3_cli_cache_step_writes_once_and_skips_when_fresh(tmp_path, monkeypatch, capsys):
    job = _job(tmp_path, "Manuscript: 'T'\n", ["Journal A"] * 2)
    calls = []

    class F:
        def get(self, url, params=None):
            calls.append(url)
            return V.Resp(404, b"", url)
    monkeypatch.setattr(V, "HttpFetcher", F)
    args = [str(job), "--cache", "--sources", str(tmp_path / "s")]
    assert V.main(args) == 0 and (job / "venue" / "recommendation.json").is_file()
    n = len(calls)
    assert V.main(args) == 0 and len(calls) == n and "fresh" in capsys.readouterr().out         # fresh: no network
    assert V.main(args + ["--force"]) == 0 and len(calls) > n                                    # forced: recomputed


# ============================================================ A4: reference titles quoted with U+201D
TAP_REFS = {
    "5": ("S. Loso, Rizedeva-ud-Din, D. Zepe, K. Kideba and T. A. Zemuva, ”A Tutuki Via-Mutudede Pelo-Zede Ridevatutu Zekideso Lovaba "
          "With Pelo-Vaze Pebapeva for Denaba Nasolobava Lotupe,” in IEEE Sopevatu and Kinazelo Mupevakize Zeriso, doi: 10.1109/X.",
          "A Tutuki Via-Mutudede Pelo-Zede Ridevatutu Zekideso Lovaba With Pelo-Vaze Pebapeva for Denaba Nasolobava Lotupe"),
    "9": ("S. Loso, A. Soba and T. A. Zemuva, ”Kizebatuna Pelo-Zede Deturizeze Lovaba for Tuvatu Losodeva Desori,” in IEEE AWPL.",
          "Kizebatuna Pelo-Zede Deturizeze Lovaba for Tuvatu Losodeva Desori"),
    "10": ("M. Benaissa et al., ”A Pepe Tutuki NAPE Lovaba for Lodepepe Tunabape Deturizeze Derivapede,” in IEEE AWPL, vol. 25.",
           "A Pepe Tutuki NAPE Lovaba for Lodepepe Tunabape Deturizeze Derivapede"),
    "11": ("A. Soba, M. Al-Batu, I. B. Mutumu and T. A. Zemuva, ”SelfDiplexing Deturizeze NAPE Lovaba,” in IEEE AWPL, doi: 10.1109/Y.",
           "SelfDiplexing Deturizeze NAPE Lovaba"),
}


@pytest.mark.parametrize("rid", sorted(TAP_REFS))
def test_a4_title_extracted_when_the_same_quote_character_opens_and_closes(rid):
    raw, want = TAP_REFS[rid]
    assert title_of(raw) == want


def test_a4_negative_controls_other_reference_shapes_are_unchanged():
    assert title_of('A. B, “Covert polarforming for NAPE,” IEEE TWC, 2025.') == "Covert polarforming for NAPE"     # the old form
    assert title_of('A. B, "Plain ascii quotes for a title," IEEE TWC.') == "Plain ascii quotes for a title"
    assert title_of("A. B, no quotes at all in this reference string.") == "A. B, no quotes at all in this reference string"
    assert title_of("A. B, one stray ” quote only and then text") == "A. B, one stray ” quote only and then text"
    assert title_of("A. B, ”short”, 2020") == "A. B, ”short”, 2020"                 # under 8 characters: not a title


def _lib(tmp_path, handler):
    lib = L.Library(tmp_path / "lib", client=httpx.Client(transport=httpx.MockTransport(handler)), project_root=tmp_path)
    lib.delay = 0
    import pipeline.literature.scholarly as S
    S.time.sleep = lambda s: None
    return lib


def test_a4_resolves_by_the_extracted_title_and_keeps_the_threshold(tmp_path):
    raw, want = TAP_REFS["9"]
    seen = []

    def handler(req):
        if "openalex" in req.url.host:
            seen.append(req.url.params.get("search"))
            return httpx.Response(200, json={"results": [{"id": "https://openalex.org/W1", "title": want, "publication_year": 2026,
                                                          "doi": "https://doi.org/10.1109/lawp.2026.3708347", "type": "article",
                                                          "primary_location": {"source": {"display_name": "IEEE Sopevatu and Kinazelo Mupevakize Zeriso"}}}]})
        return httpx.Response(200, json={"message": {"items": []}})
    e = _lib(tmp_path, handler).resolve("9", raw)
    assert seen == [want] and e.resolved and e.title == want and e.match_score == 1.0
    assert L.MIN_SIM == 0.9                                                                  # unchanged


def test_a4_a_title_below_the_threshold_stays_unresolved(tmp_path):
    raw, want = TAP_REFS["11"]

    def handler(req):
        if "openalex" in req.url.host:
            return httpx.Response(200, json={"results": [{"id": "x", "title": "Self-Diplexing Lovaba for Something Else Entirely", "publication_year": 2020}]})
        return httpx.Response(200, json={"message": {"items": []}})
    e = _lib(tmp_path, handler).resolve("11", raw)
    assert not e.resolved and e.match_score < 0.9 and any("unresolved" in n for n in e.notes)


def test_a4_a_stale_cache_from_the_raw_string_search_is_not_reused_but_old_style_keys_still_are(tmp_path):
    import hashlib
    raw, want = TAP_REFS["9"]
    stale = tmp_path / "lib" / "openalex" / f"{hashlib.sha256(raw.encode()).hexdigest()[:16]}.json"
    stale.parent.mkdir(parents=True)
    stale.write_text(json.dumps({"id": "stale", "title": "A completely different stale record", "publication_year": 1999}))
    calls = []

    def handler(req):
        calls.append(req.url.host)
        return httpx.Response(200, json={"results": [{"id": "https://openalex.org/W2", "title": want, "publication_year": 2026}]})
    e = _lib(tmp_path, handler).resolve("9", raw)
    assert e.resolved and e.openalex == "https://openalex.org/W2" and calls                  # fresh query: the stale entry was not used
    old_raw = 'A. B, “Covert polarforming for NAPE,” IEEE TWC, 2025.'
    cache = tmp_path / "lib" / "openalex" / f"{hashlib.sha256(old_raw.encode()).hexdigest()[:16]}.json"
    cache.write_text(json.dumps({"id": "cached", "title": "Covert polarforming for NAPE", "publication_year": 2025}))
    calls.clear()
    e2 = _lib(tmp_path, handler).resolve("1", old_raw)
    assert e2.resolved and e2.openalex == "cached" and calls == []                           # the old key still hits: no re-query


def test_a4_cited_cells_never_blank_and_unresolved_show_the_raw_string():
    raw, _ = TAP_REFS["5"]
    t, y, v = D.cited_cells({"rid": "5", "reference": raw, "resolved": False, "title": None, "year": None, "venue": None})
    assert t.startswith("S. Loso, Rizedeva-ud-Din") and "Denaba Nasolobava Lotupe" in t and y == "— (unresolved)" and v == "— (unresolved)"
    t, y, v = D.cited_cells({"rid": "2", "reference": "r", "resolved": True, "title": "A Title", "year": 2022, "venue": "IEEE TAP"})
    assert (t, y, v) == ("A Title", "2022", "IEEE TAP")
    t, y, v = D.cited_cells({"rid": "3", "reference": "r", "resolved": True, "title": "T", "year": None, "venue": None})
    assert y == "— (not recorded)" and v == "— (not recorded)"
    assert all(D.cited_cells({"reference": "x", "resolved": False})), "no empty cell"


def test_a4_similar_papers_table_has_no_empty_cells(tmp_path):
    job = _job(tmp_path, None, [])
    rows = [{"rid": "1", "reference": "A, ”Some Long Title Here,” in X.", "resolved": False, "title": None, "year": None, "venue": None},
            {"rid": "2", "reference": "r2", "resolved": True, "title": "T2", "year": 2020, "venue": "V2", "text": "t"}]
    (job / "literature" / "library" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    md = D.similar_papers(job, None, None)
    lines = [l for l in md.splitlines() if l.startswith("| [")]
    assert len(lines) == 2
    for l in lines:
        assert all(c.strip() for c in l.strip().strip("|").split("|")[:4]), l                   # ref, title, year, venue never blank
    assert md == D.similar_papers(job, None, None)                                           # determinism


# ============================================================ A7: phase 3b cache skip and time budget
class FakeClient:
    def __init__(self):
        self.calls = 0

    def ask(self, prompt, **kw):
        self.calls += 1
        return "VERDICT: VALID\nREASON: fine\nQUOTE: \"q\""


@pytest.fixture
def adj_job(tmp_path, monkeypatch):
    job = tmp_path / "job"; (job / "council").mkdir(parents=True)
    issues = [{"id": f"qwen-math-{i}", "backend": "qwen", "seat": "math", "severity": "major" if i < 4 else "minor", "title": f"t{i}"} for i in range(6)]
    issues.append({"id": "code-venue-0", "backend": "code", "seat": "editorial", "severity": "major"})
    issues.append({"id": "glm-math-0", "backend": "glm", "seat": "math", "severity": "major"})
    monkeypatch.setattr(C, "all_issues", lambda j: issues)
    for name, val in (("checks", lambda j: {}), ("brief", lambda j: "b"), ("pages", lambda j: 3), ("reference_list", lambda j: ("refs", 1)),
                      ("source_text", lambda j: "src"), ("pdf_text", lambda j: "pdf")):
        monkeypatch.setattr(C, name, val)
    return job


def test_a7_pending_skips_ruled_ids_from_either_family(adj_job):
    assert [i["id"] for i in C.pending_adjudications(adj_job, "glm", only_major=True)] == [f"qwen-math-{i}" for i in range(4)]
    (adj_job / "council" / "adjudication_glm.json").write_text(json.dumps({"qwen-math-0": {"verdict": "VALID", "same_family": False}}))
    (adj_job / "council" / "adjudication_qwen.json").write_text(json.dumps({"qwen-math-1": {"verdict": "VALID", "same_family": False}}))
    assert [i["id"] for i in C.pending_adjudications(adj_job, "glm", only_major=True)] == ["qwen-math-2", "qwen-math-3"]
    assert [i["id"] for i in C.pending_adjudications(adj_job, "glm")] == [f"qwen-math-{i}" for i in (2, 3, 4, 5)]      # minor ones too without --only-major


def test_a7_time_budget_stops_starting_rulings_and_a_rerun_continues(adj_job, monkeypatch, capsys):
    fc = FakeClient()
    monkeypatch.setattr(C, "client", lambda b, u, m: fc)
    ticks = iter(range(0, 10_000, 20))                                                          # a fake clock: 20 s per reading
    C.run_adjudicate(adj_job, "glm", "u", "m", only_major=True, max_minutes=1, clock=lambda: next(ticks))   # deadline = 0 + 60 s
    saved = json.loads((adj_job / "council" / "adjudication_glm.json").read_text())
    assert sorted(saved) == ["qwen-math-0", "qwen-math-1"] and fc.calls == 2                    # readings 20 and 40 start a ruling, 60 does not
    assert "time budget of 1 min reached: 2 of 4 rulings not started" in capsys.readouterr().out
    C.run_adjudicate(adj_job, "glm", "u", "m", only_major=True)                                 # no budget: only the missing two are ruled
    assert fc.calls == 4 and len(json.loads((adj_job / "council" / "adjudication_glm.json").read_text())) == 4


def test_a7_nothing_pending_never_builds_a_client(adj_job, monkeypatch, capsys):
    (adj_job / "council" / "adjudication_glm.json").write_text(json.dumps({f"qwen-math-{i}": {"verdict": "VALID", "same_family": False} for i in range(4)}))
    monkeypatch.setattr(C, "client", lambda *a: (_ for _ in ()).throw(AssertionError("the model client must not be created")))
    C.run_adjudicate(adj_job, "glm", "u", "m", only_major=True, max_minutes=5)
    assert "nothing to rule, 4 rulings already saved" in capsys.readouterr().out


def test_a7_negative_control_no_budget_rules_everything_deterministically(adj_job, monkeypatch):
    out = []
    for k in range(2):
        job = adj_job.parent / f"run{k}"; (job / "council").mkdir(parents=True)
        fc = FakeClient(); monkeypatch.setattr(C, "client", lambda b, u, m, fc=fc: fc)
        C.run_adjudicate(job, "glm", "u", "m", only_major=True)
        out.append((job / "council" / "adjudication_glm.json").read_text())
        assert fc.calls == 4
    assert out[0] == out[1]


def test_a7_count_stage_prints_the_pending_number(adj_job, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["council", str(adj_job), "adjudicate", "--backend", "glm", "--only-major", "--count"])
    C.main()
    assert capsys.readouterr().out.strip() == "4"


# ------------------------------------------------------------ exp42 hooks: workers and limit (defaults must not change)
def test_exp42_limit_takes_the_first_pending_issues_in_order(adj_job, monkeypatch):
    fc = FakeClient(); monkeypatch.setattr(C, "client", lambda b, u, m: fc)
    C.run_adjudicate(adj_job, "glm", "u", "m", only_major=True, limit=2)
    assert list(json.loads((adj_job / "council" / "adjudication_glm.json").read_text())) == ["qwen-math-0", "qwen-math-1"] and fc.calls == 2


def test_exp42_workers_sets_the_concurrency_and_the_default_is_unchanged(adj_job, monkeypatch):
    import threading
    seen = {"max": 0, "now": 0}
    lock = threading.Lock()

    class Slow(FakeClient):
        def ask(self, prompt, **kw):
            with lock:
                seen["now"] += 1; seen["max"] = max(seen["max"], seen["now"])
            threading.Event().wait(0.05)          # not time.sleep: another test stubs time.sleep process-wide (scholarly.time.sleep = ...)
            with lock:
                seen["now"] -= 1
            return super().ask(prompt, **kw)
    monkeypatch.setattr(C, "client", lambda b, u, m: Slow())
    C.run_adjudicate(adj_job, "glm", "u", "m", only_major=True)                      # default for glm: one at a time
    assert seen["max"] == 1
    seen["max"] = 0
    j2 = adj_job.parent / "j2"; (j2 / "council").mkdir(parents=True)
    C.run_adjudicate(j2, "glm", "u", "m", only_major=True, workers=4)
    assert 2 <= seen["max"] <= 4


def test_exp42_parallel_and_serial_save_identical_bytes_with_a_deterministic_client(adj_job, monkeypatch):
    out = []
    for k, w in enumerate((1, 4)):
        job = adj_job.parent / f"w{k}"; (job / "council").mkdir(parents=True)
        monkeypatch.setattr(C, "client", lambda b, u, m: FakeClient())
        C.run_adjudicate(job, "glm", "u", "m", only_major=True, workers=w)
        out.append((job / "council" / "adjudication_glm.json").read_text())
    assert out[0] == out[1]                                                          # saved in submission order whatever the finishing order
