"""Venue recommendation: ranking by code, honest 'cannot rank', fetch-before-characterise, determinism.
No network: every test uses FakeFetcher. Controls: positive (a planted sentence is recovered with its exact quote), negative (a page
without such a sentence yields no claim, never an invented one), determinism (same inputs, same bytes)."""
import json
from pathlib import Path

import pytest

from pipeline import venue_recommend as V

TODAY = "2026-10-30"


def lib(rows):
    return [{"rid": str(i + 1), "title": f"Paper {i}", "venue": v, "year": 2020} for i, v in enumerate(rows)]


def make_job(tmp_path, venues, brief="Manuscript: 'A Test Paper'\n", screened=None):
    job = tmp_path / "job"
    (job / "literature" / "library").mkdir(parents=True)
    (job / "literature" / "library" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in lib(venues)))
    (job / "BRIEF.md").write_text(brief)
    if screened is not None:
        (job / "literature" / "screened.jsonl").write_text("\n".join(json.dumps(r) for r in screened))
    return job


def search_page(urls):
    return ("".join(f'<a class="result__a" href="//duckduckgo.com/l/?uddg={u}">x</a>' for u in urls)).encode()


class FakeFetcher:
    """Routes by URL substring. pages: {url: html or (status, body)}; sources: {venue display name: record}."""

    def __init__(self, sources=None, pages=None, search=None):
        self.sources, self.pages, self.search, self.calls = sources or {}, pages or {}, search or {}, []

    def get(self, url, params=None):
        self.calls.append((url, dict(params or {})))
        if "api.openalex.org/sources" in url:
            q = params["search"]
            res = [self.sources[q]] if q in self.sources else []
            return V.Resp(200, json.dumps({"results": res}).encode(), url + "?x", "application/json")
        if "duckduckgo" in url:
            return V.Resp(200, search_page(self.search.get(params["q"].split(" information")[0].split(" aims")[0], [])), url)
        if url in self.pages:
            v = self.pages[url]
            st, body = v if isinstance(v, tuple) else (200, v)
            return V.Resp(st, body.encode() if isinstance(body, str) else body, url, "text/html")
        return V.Resp(404, b"not found", url)


def page(name, *sentences):
    filler = " ".join(f"This page belongs to {name} and describes general information for readers of the journal website." for _ in range(8))
    return f"<html><body><h1>{name}</h1><p>{filler}</p><p>{' '.join(sentences)}</p></body></html>"


# ------------------------------------------------------------------ ranking
def test_known_cited_venues_give_the_expected_ranking(tmp_path):
    rows = ["Journal A"] * 3 + ["journal a."] * 1 + ["Journal B"] * 3 + ["Journal C"] * 2 + ["Journal D", "arXiv (Cornell University)", "Research Square"]
    job = make_job(tmp_path, rows)
    data = V.collect_counts(job)
    cands, info = V.rank(data["cited"], data["similar"], n=3)
    assert [c.venue for c in cands] == ["Journal A", "Journal B", "Journal C"]          # A merges with 'journal a.' (4), B 3, C 2
    assert [c.cited for c in cands] == [4, 3, 2]
    assert info["excluded_preprint"] == {"arXiv (Cornell University)": 1, "Research Square": 1}
    assert info["n_cited"] == len(rows) and info["n_distinct"] == 4


def test_ties_are_broken_by_cited_then_name_and_similar_works_add_to_the_score():
    cited = lib(["Beta", "Alpha"])
    similar = [{"venue": "Beta", "p_include": 0.9}, {"venue": "Gamma", "p_include": 0.8}, {"venue": "Gamma", "p_include": 0.7}]
    cands, _ = V.rank(cited, similar, n=5)
    # scores: Beta 1+1 = 2, Gamma 0+2 = 2, Alpha 1+0 = 1; Beta and Gamma tie at 2, Beta has more cited works so it comes first
    assert [(c.venue, c.cited, c.similar, c.score) for c in cands] == [("Beta", 1, 1, 2), ("Gamma", 0, 2, 2), ("Alpha", 1, 0, 1)]
    same = V.rank(lib(["Zed", "Abe"]), [], n=5)[0]
    assert [c.venue for c in same] == ["Abe", "Zed"]                                    # full tie: by name


def test_empty_citation_list_is_an_honest_cannot_rank(tmp_path):
    job = make_job(tmp_path, [])
    fetcher = FakeFetcher()
    md, meta = V.recommend(job, tmp_path / "sources", fetcher, TODAY)
    assert "**Cannot rank.**" in md and meta["candidates"] == []
    assert V.CHECK_SENTENCE in md                                                        # the old sentence is kept
    assert fetcher.calls == []                                                           # nothing fetched, nothing named
    assert "| Rank |" not in md


def test_only_preprint_servers_is_also_cannot_rank(tmp_path):
    md, meta = V.recommend(make_job(tmp_path, ["arXiv", "arXiv preprint"]), tmp_path / "s", FakeFetcher(), TODAY)
    assert "**Cannot rank.**" in md and "preprint server" in md


# ------------------------------------------------------------------ BRIEF
@pytest.mark.parametrize("text,want", [
    ("**Format/target:** IEEE Trans. X, 12 pages", "IEEE Trans. X, 12 pages"),
    ("Target venue: IEEE Transactions on Y (as printed on the manuscript). Page limit: not specified.", "IEEE Transactions on Y"),
    ("Target: Journal Z\nother", "Journal Z"),
    ("Manuscript: 'x'. Page limit: 6.", None),
])
def test_brief_target_forms(text, want):
    assert V.brief_target(text) == want


# ------------------------------------------------------------------ fetch before characterise
def _setup(tmp_path, venue="Journal A", guidelines=None, scope=None, host_ok=True):
    job = make_job(tmp_path, [venue] * 3 + ["Journal B"])
    rec = {"id": "https://openalex.org/S1", "display_name": venue, "homepage_url": "https://www.example-pub.org/jA", "issn_l": "1111-2222",
           "is_oa": False, "apc_usd": 1234, "host_organization_name": "Example Publishing Society"}
    gurl = "https://www.example-pub.org/jA/authors"
    surl = "https://www.example-pub.org/jA/scope"
    pages = {"https://www.example-pub.org/jA": page(venue, "Welcome."),
             gurl: page(venue, *(guidelines or [])), surl: page(venue, *(scope or []))}
    search = {venue: [gurl, surl, "https://www.researchgate.net/post/pages-in-journal"]}
    return job, FakeFetcher({venue: rec}, pages, search)


def test_positive_control_planted_sentences_are_recovered_with_exact_quotes(tmp_path):
    g = ["Regular Papers must not exceed 12 pages in the IEEE double-column format.",
         "Authors should download the LaTeX template from the author center before submission.",
         "The median time from submission to first decision is about 8 weeks for reviewed papers."]
    s = ["The Journal publishes original research on the design of widgets and related engineering topics."]
    job, f = _setup(tmp_path, guidelines=g, scope=s)
    md, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    claims = {c["topic"]: c for c in meta["results"][0]["claims"]}
    assert claims["page_limit"]["quote"] == g[0] and claims["template"]["quote"] == g[1] and claims["review_time"]["quote"] == g[2]
    assert claims["scope"]["quote"] == s[0]
    assert claims["openalex_apc"]["quote"] == '"apc_usd": 1234' and claims["openalex_oa"]["quote"] == '"is_oa": false'
    for c in claims.values():                                                              # K-13: every quote is in the saved file
        assert " ".join(c["quote"].split()) in " ".join(Path(c["file"]).read_text().split())
        assert Path(c["file"]).is_file() and len(c["sha256"]) == 64
    assert "“" + g[0] + "”" in md                                                          # printed with its quote
    man = (tmp_path / "sources" / "MANIFEST.md").read_text()
    assert "openalex_source.json" in man and "page_1.html" in man and TODAY in man


def test_negative_control_no_sentence_means_unverified_never_an_invented_value(tmp_path):
    job, f = _setup(tmp_path, guidelines=["Please read the policies of the journal carefully before you submit your work."], scope=[])
    md, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    topics = {c["topic"] for c in meta["results"][0]["claims"]}
    assert "page_limit" not in topics and "review_time" not in topics and "template" not in topics
    assert "[UNVERIFIED: not found in the fetched pages: " in md and "Page limit" in md.split("[UNVERIFIED: not found")[1].split("]")[0]
    assert "Deadlines and calls for papers: [UNVERIFIED" in md                              # never a deadline


def test_page_that_does_not_name_the_venue_is_rejected(tmp_path):
    job, f = _setup(tmp_path, guidelines=["Papers must not exceed 12 pages."])
    f.pages["https://www.example-pub.org/jA/authors"] = page("Some Other Journal", "Papers must not exceed 12 pages.")
    _, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    assert "page_limit" not in {c["topic"] for c in meta["results"][0]["claims"]}
    assert any("does not name the venue" in n for n in meta["results"][0]["notes"])


def test_failed_fetches_leave_everything_unverified(tmp_path):
    job = make_job(tmp_path, ["Journal A"] * 2)
    md, meta = V.recommend(job, tmp_path / "sources", FakeFetcher(), TODAY, n=1)
    r = meta["results"][0]
    assert r["claims"] == [] and "[UNVERIFIED: no page of the journal could be fetched and read]" in md
    assert V.CHECK_SENTENCE in md


def test_openalex_record_needs_an_exact_name_match(tmp_path):
    job = make_job(tmp_path, ["Journal A"] * 2)
    f = FakeFetcher({"Journal A": {"display_name": "Journal AB", "apc_usd": 99, "homepage_url": None}})
    _, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    assert meta["results"][0]["openalex"] is None and meta["results"][0]["claims"] == []


def test_host_filter_rejects_aggregators_and_unrelated_hosts():
    assert V.host_ok("https://www.example-pub.org/x", "https://www.example-pub.org/jA", None, "J")          # same registrable domain
    assert V.host_ok("https://ieeeaps.org/a", "http://ieeexplore.ieee.org/p", "IEEE Antennas & Propagation Society", "J")  # org word 'ieee'
    assert not V.host_ok("https://www.researchgate.net/post/1", "https://www.example-pub.org", "Example Publishing Society", "J")
    assert not V.host_ok("https://unrelated-blog.com/x", "https://www.example-pub.org", "Example Publishing Society", "J")


def test_stated_target_not_among_candidates_is_characterised_too(tmp_path):
    job = make_job(tmp_path, ["Journal A"] * 3, brief="Target: Journal Z\nManuscript: 'T'\n")
    fz = {"id": "x", "display_name": "Journal Z", "homepage_url": None, "issn_l": None, "is_oa": True, "apc_usd": 10, "host_organization_name": "Z Org"}
    md, meta = V.recommend(job, tmp_path / "s", FakeFetcher({"Journal Z": fz}), TODAY, n=1)
    assert "(stated target)" in md and "Journal Z" in md.split("### 3.2")[1]


# ------------------------------------------------------------------ determinism and safety
def test_same_inputs_give_identical_bytes(tmp_path):
    outs = []
    for k in range(2):
        d = tmp_path / f"run{k}"
        d.mkdir()
        job, f = _setup(d, guidelines=["Regular Papers must not exceed 12 pages in length."], scope=[])
        md, _ = V.recommend(job, d / "sources", f, TODAY, n=2)
        outs.append(md.replace(str(d), "<DIR>"))
    assert outs[0] == outs[1]


def test_cli_refuses_to_overwrite_an_existing_file(tmp_path, monkeypatch):
    job = make_job(tmp_path, [])
    out = tmp_path / "venue_recommendation.md"
    out.write_text("DELIVERED")
    assert V.main([str(job), "--out", str(out), "--sources", str(tmp_path / "s")]) == 2
    assert out.read_text() == "DELIVERED"


def test_module_has_no_language_model_and_no_manuscript_text_query():
    src = Path(V.__file__).read_text()
    assert "127.0.0.1" not in src and "chat/completions" not in src                      # no model endpoint
    assert 'f"{cand.venue} information for authors page limit"' in src                    # queries are the venue name plus fixed words


# ------------------------------------------------------------------ added after the first real run
def test_credentials_in_urls_never_reach_the_output_or_the_manifest(tmp_path):
    job, f = _setup(tmp_path, guidelines=["Regular Papers must not exceed 12 pages in length."])
    orig = f.get

    def leaky(url, params=None):                              # a server that echoes the key in the final URL, as OpenAlex's did
        r = orig(url, params)
        return V.Resp(r.status, r.content, r.url + "&api_key=SECRETKEY123", r.ctype)
    f.get = leaky
    md, _ = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    assert "SECRETKEY123" not in md
    assert "SECRETKEY123" not in (tmp_path / "sources" / "MANIFEST.md").read_text()
    assert V.clean_url("https://x/y?a=1&api_key=ABC&b=2") == "https://x/y?a=1&b=2"          # A1: the parameter is removed, name and value
    assert V.clean_url("https://x/y?token=ABC") == "https://x/y"
    assert "api_key" not in md and "api_key" not in (tmp_path / "sources" / "MANIFEST.md").read_text()


def test_http_fetcher_returns_redacted_urls(monkeypatch):
    import httpx

    class C:
        def __init__(self, **kw): pass
        def get(self, url, params=None):
            return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url, params=params))
    monkeypatch.setattr(httpx, "Client", C)
    monkeypatch.setattr(V, "_env_key", lambda name: "SECRETKEY123" if name == "OPENALEX_API_KEY" else None)
    r = V.HttpFetcher(delay=0).get("https://api.openalex.org/sources", {"search": "x"})
    assert "SECRETKEY123" not in r.url and "api_key" not in r.url


def test_acronym_rule_recognises_a_journal_on_its_own_abbreviating_pages():
    assert V.acronym("IEEE Transactions on Antennas and Propagation") == "IEEE TAP"
    assert V.acronym("IEEE Antennas and Wireless Propagation Letters") == "IEEE AWPL"
    assert V.acronym("Nature") is None
    assert V.names_venue("IEEE TAP for Authors. Papers must be formatted", "IEEE Transactions on Antennas and Propagation", None)
    assert not V.names_venue("IEEE TAPS for Authors", "IEEE Transactions on Antennas and Propagation", None)       # whole word only
    assert not V.names_venue("IEEE AWPL for Authors", "IEEE Transactions on Antennas and Propagation", None)       # a sister journal is not it


@pytest.mark.parametrize("topic,sentence,ok", [
    ("article_types", "Special Article Collection on 5G/6G Communications", False),          # heading, no statement
    ("article_types", "Regular Papers and Communications are accepted for review in this Transactions.", True),
    ("article_types", "Call for papers: special issue on communications and papers for the Transactions.", False),
    ("scope", "Scope of Articles in the Transactions", False),
    ("scope", "The Transactions publishes original research on antennas, propagation and related topics.", True),
    ("template", "Download the template for Papers Word, PDF", True),
])
def test_statement_filter(topic, sentence, ok):
    assert V.statement_ok(topic, sentence) is ok


def test_manifest_rows_are_not_duplicated_by_a_rerun(tmp_path):
    job, f = _setup(tmp_path, guidelines=["Regular Papers must not exceed 12 pages in length."])
    V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    first = (tmp_path / "sources" / "MANIFEST.md").read_text()
    V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    assert (tmp_path / "sources" / "MANIFEST.md").read_text() == first


# ------------------------------------------------------------------ attribution (found by reading the first real output)
def _listing_text(venue):
    sisters = ["IEEE Transactions on Communications", "IEEE Communications Letters", "IEEE Transactions on Wireless Communications",
               "IEEE Journal on Selected Areas in Communications", "IEEE Transactions on Vehicular Technology"]
    items = " ".join(f"{n} publishes short contributions, up to 4 pages, on its own topics." for n in sisters)
    return page(venue, items, "Every month this journal publishes 20-25 short (up to 4 pages) contributions on communications theory.")


def test_a_listing_page_is_never_a_source_for_page_limits_of_one_journal(tmp_path):
    job, f = _setup(tmp_path, guidelines=[], scope=[])
    f.pages["https://www.example-pub.org/jA/authors"] = _listing_text("Journal A")
    _, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    topics = {c["topic"] for c in meta["results"][0]["claims"]}
    assert "page_limit" not in topics and "article_types" not in topics        # the sentence "up to 4 pages" belongs to a sister journal
    assert any("lists many journals" in n for n in meta["results"][0]["notes"])


def test_listing_threshold_and_other_names():
    key = V.normalise("IEEE Transactions on Antennas and Propagation")
    ded = "IEEE Transactions on Antennas and Propagation. See also IEEE Antennas and Wireless Propagation Letters."
    assert len(V.other_venue_names(ded, key)) == 1                                     # the sister journal; the candidate itself is not counted
    assert not V.is_listing_page(ded, key)
    assert V.is_listing_page(_listing_text("X"), V.normalise("Journal A"))


def test_sentence_naming_another_journal_is_rejected_and_scope_must_name_the_venue():
    other = "IEEE Transactions on Communications publishes papers of at most 14 pages in length."
    assert not V.statement_ok("page_limit", other, "IEEE Transactions on Antennas and Propagation")
    assert V.statement_ok("page_limit", "Papers must not exceed 14 pages in length.", "IEEE Transactions on Antennas and Propagation")
    assert V.statement_ok("scope", "The IEEE Access publishes original research in all areas of electrical engineering.", "IEEE Access")
    assert not V.statement_ok("scope", "Manuscripts about widgets and other devices are welcomed by the editors of the website.", "IEEE Access")


def test_fit_columns_replaces_equal_widths():
    tex = "{\\small\\begin{longtable}{p{0.19\\linewidth}p{0.19\\linewidth}p{0.19\\linewidth}p{0.19\\linewidth}p{0.19\\linewidth}}x"
    out = V.fit_columns(tex)
    assert "p{0.08\\linewidth}p{0.50\\linewidth}p{0.12\\linewidth}p{0.12\\linewidth}p{0.08\\linewidth}" in out


def test_headings_and_off_topic_scope_sentences_are_not_claims():
    assert not V.statement_ok("fees_open_access", "Article Processing Charges (APC)")
    assert V.statement_ok("fees_open_access", "The article processing charge is 1,950 USD for accepted papers.")
    a, b = V.PATTERNS["scope"]
    off = "This is a review of an emerging area within the journal's scope that performs a technical and critical review of other articles."
    assert not (V.re.search(a, off) and V.re.search(b, off))                           # about an article type, not about the journal's scope
    on = "The Journal publishes original research on antennas and propagation in all areas of engineering."
    assert V.re.search(a, on) and V.re.search(b, on)


def test_on_a_listing_page_the_scope_sentence_must_name_the_venue_not_just_say_this_journal(tmp_path):
    job, f = _setup(tmp_path, guidelines=[], scope=[])
    f.pages["https://www.example-pub.org/jA/authors"] = _listing_text("Journal A")
    _, meta = V.recommend(job, tmp_path / "sources", f, TODAY, n=1)
    scope = [c for c in meta["results"][0]["claims"] if c["topic"] == "scope"]
    assert all("this journal" not in c["quote"] for c in scope)                      # the sister journal's "this journal publishes 20-25 ..."
