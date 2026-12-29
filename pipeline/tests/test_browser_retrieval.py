"""Browser retrieval: identity-checked ingest, the worklist, and resume of the citation checks. No network, no browser.
Controls: positive (a correct file is matched to the right reference), negative (a wrong-DOI / wrong-title / corrupt file is refused and
changes nothing), duplicates, determinism. Fixtures are real PDFs written by hand (pdftotext reads them)."""
import asyncio
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from pipeline.literature import browser_worklist as BW, citations as C, ingest as I, library as L, resume as RS, run as R

pytestmark = pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext not installed")
MINB = 400                                                           # fixtures are small; the real default is 20,000 bytes
FILL = ("This sentence is filler text so that the page carries enough extractable characters for the readable-text rule. " * 8)


def make_pdf(pages: list[list[str]], eof: bool = True) -> bytes:
    """A minimal valid PDF, Helvetica text, one content stream per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        n = len(objs)
        stream = "BT /F1 9 Tf 40 780 Td 11 TL " + " ".join(f"({l.replace(chr(92), '').replace('(', '[').replace(')', ']')}) Tj T*" for l in lines) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {n + 2} 0 R >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        kids.append(f"{n + 1} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n".encode()
    return out + (b"%%EOF\n" if eof else b"")


def paper(title: str, doi: str | None = None, extra: list[str] | None = None) -> bytes:
    page1 = [title, "A. Author, B. Author"] + ([f"Digital Object Identifier {doi}"] if doi else []) + (extra or []) + [FILL[i:i + 90] for i in range(0, len(FILL), 90)]
    return make_pdf([page1, ["Page two text. " + FILL[:300]]])


E2 = dict(rid="2", reference="A. B, “915 MHz Mubalodeki Kipe Sodekize Lovaba for Tuvatu Dedenari,” IEEE TAP, 2022.",
          title="915 MHz Mubalodeki Kipe Sodekize Lovaba for Tuvatu Dedenari", doi="10.1109/tap.2022.3197272")
E3 = dict(rid="3", reference="C. D, “Kide-Deturizeze Lovaba Desori for Vamurinamu Ribaritu Nasolobava,” IEEE TAP, 2018.",
          title="Kide-Deturizeze Lovaba Desori for Vamurinamu Ribaritu Nasolobava", doi="10.1109/tap.2018.2801346")
E5 = dict(rid="5", reference="S. Ahmad et al., “A Tutuki Via-Mutudede Pelo-Zede Ridevatutu Zekideso Lovaba With Wide Beam,” IEEE AWPL.",
          title="A Tutuki Via-Mutudede Pelo-Zede Ridevatutu Zekideso Lovaba With Wide Beam", doi=None)


def make_job(tmp_path, entries=(E2, E3, E5), have_text=()):
    job = tmp_path / "job"
    libdir = job / "literature" / "library"
    (libdir / "pdf").mkdir(parents=True)
    (libdir / "text").mkdir()
    rows = []
    for e in entries:
        le = L.LibraryEntry(resolved=bool(e["title"]), needs_human=e["rid"] not in have_text, **e)
        if e["rid"] in have_text:
            le.text, le.sha256, le.fulltext_source = f"text/ref{e['rid']}.txt", "ab" * 32, "oa_pdf"
        rows.append(json.dumps(le.__dict__))
    (libdir / "manifest.jsonl").write_text("\n".join(rows) + "\n")
    (job / "literature" / "inbox").mkdir()
    return job


def dl(tmp_path, files: dict) -> Path:
    d = tmp_path / "Downloads"
    d.mkdir(exist_ok=True)
    for name, data in files.items():
        (d / name).write_bytes(data)
    return d


def run_ingest(job, d, **kw):
    return I.ingest(job, [d], since_hours=None, min_bytes=MINB, **kw)


# ------------------------------------------------------------------ positive and negative controls
def test_correct_file_is_matched_by_doi_and_stored_with_a_manifest_row(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"download (3).pdf": paper("A different looking headline", doi="10.1109/TAP.2022.3197272")})
    res = run_ingest(job, d)
    assert [(a["rid"], a["method"]) for a in res["accepted"]] == [("2", "doi")]
    lit = job / "literature"
    data = (d / "download (3).pdf").read_bytes()
    assert (lit / "inbox" / "ref2.pdf").read_bytes() == data and (lit / "library" / "pdf" / "ref2.pdf").read_bytes() == data
    assert "Scalp" not in (lit / "library" / "text" / "ref2.txt").read_text() and len((lit / "library" / "text" / "ref2.txt").read_text()) > 400
    e = L.load(lit / "library")["2"]
    assert e.text and not e.needs_human and e.fulltext_source == "browser_download" and e.sha256 == hashlib.sha256(data).hexdigest()
    row = list(csv.DictReader(open(lit / "browser_manifest.csv")))[0]
    assert row["rid"] == "2" and row["sha256"] == e.sha256 and row["url"] == "https://doi.org/10.1109/tap.2022.3197272"
    assert row["date"] and row["method"] == "doi" and row["bytes"] == str(len(data)) and row["source_file"] == "download (3).pdf"
    assert set(row) == set(I.MANIFEST_FIELDS)                                     # nothing else (no cookies, tokens, headers) is recorded


def test_reference_without_doi_is_matched_by_its_full_title(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"x.pdf": paper("A Tutuki Via-Mutudede Pelo-Zede Ridevatutu Zekideso Lovaba With Wide Beam")})
    res = run_ingest(job, d)
    assert [(a["rid"], a["method"]) for a in res["accepted"]] == [("5", "title")]


def test_wrong_doi_is_refused_and_nothing_changes(tmp_path):
    job = make_job(tmp_path)
    data = paper("Some Unrelated Paper About Batteries", doi="10.9999/zzz.2020.1")
    d = dl(tmp_path, {"wrong.pdf": data})
    before = (job / "literature" / "library" / "manifest.jsonl").read_text()
    res = run_ingest(job, d)
    assert res["accepted"] == [] and len(res["refused"]) == 1
    assert "10.9999/zzz.2020.1" in res["refused"][0]["reason"] and "no reference" in res["refused"][0]["reason"]
    assert (job / "literature" / "library" / "manifest.jsonl").read_text() == before
    assert not list((job / "literature" / "inbox").glob("ref*.pdf")) and not (job / "literature" / "browser_manifest.csv").exists()
    assert (d / "wrong.pdf").read_bytes() == data                                  # the downloads folder is never touched


def test_title_match_with_a_different_printed_doi_is_refused(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"sib.pdf": paper(E2["title"], doi="10.1109/tap.2099.0000001")})      # same title, another paper's DOI
    res = run_ingest(job, d)
    assert res["accepted"] == [] and "probably a different paper" in res["refused"][0]["reason"]


def test_partial_title_is_not_enough(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"p.pdf": paper("Kide-Deturizeze Lovaba Desori for Blood Ribaritu Nasolobava")})   # 4 of 6 words differ in order/content
    assert run_ingest(job, d)["accepted"] == []


def test_two_references_matching_is_ambiguous_and_refused(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"two.pdf": paper("Review", doi="10.1109/tap.2022.3197272", extra=["also 10.1109/tap.2018.2801346"])})
    res = run_ingest(job, d)
    assert res["accepted"] == [] and "ambiguous" in res["refused"][0]["reason"]


@pytest.mark.parametrize("name,data,why", [
    ("page.pdf", b"<html><body>Please log in to continue</body></html>" * 20, "not a PDF"),
    ("tiny.pdf", b"%PDF-1.4\n%%EOF\n", "too small"),
    ("cut.pdf", paper(E2["title"], doi=E2["doi"])[:-300], "truncated or corrupt"),
    ("empty.pdf", make_pdf([[" "]]) + b"\n" * 600, "no extractable text"),
])
def test_corrupt_or_fake_pdfs_are_refused_with_a_reason(tmp_path, name, data, why):
    job = make_job(tmp_path)
    d = dl(tmp_path, {name: data})
    res = run_ingest(job, d)
    assert res["accepted"] == [] and why in res["refused"][0]["reason"]


def test_duplicates_and_reruns(tmp_path):
    job = make_job(tmp_path)
    good = paper("x", doi=E2["doi"])
    d = dl(tmp_path, {"a.pdf": good, "b.pdf": good, "c.pdf": paper("y", doi=E2["doi"], extra=["version 2"])})
    res = run_ingest(job, d)
    assert [a["file"] for a in res["accepted"]] == ["a.pdf"]
    assert {x["file"] for x in res["duplicate"]} == {"b.pdf", "c.pdf"}              # identical copy; a second file for the same reference
    rows1 = list(csv.DictReader(open(job / "literature" / "browser_manifest.csv")))
    res2 = run_ingest(job, d)                                                       # rerun: nothing new, no second manifest row
    assert res2["accepted"] == [] and len(list(csv.DictReader(open(job / "literature" / "browser_manifest.csv")))) == len(rows1) == 1


def test_reference_that_already_has_full_text_is_left_alone(tmp_path):
    job = make_job(tmp_path, have_text=("2",))
    d = dl(tmp_path, {"a.pdf": paper("x", doi=E2["doi"])})
    res = run_ingest(job, d)
    assert res["accepted"] == [] and res["already"] and L.load(job / "literature" / "library")["2"].sha256 == "ab" * 32


def test_inbox_file_with_a_wrong_name_is_refused_and_quarantined_not_deleted(tmp_path):
    job = make_job(tmp_path)
    inbox = job / "literature" / "inbox"
    (inbox / "ref3.pdf").write_bytes(paper("x", doi=E2["doi"]))                     # named ref3, content is reference 2
    res = I.ingest(job, [], None, min_bytes=MINB)
    assert res["accepted"] == [] and "named ref3.pdf but its content is reference 2" in res["refused"][0]["reason"]
    assert (inbox / "rejected" / "ref3.pdf").is_file() and not (inbox / "ref3.pdf").exists()


def test_inbox_file_with_the_right_content_is_ingested(tmp_path):
    job = make_job(tmp_path)
    (job / "literature" / "inbox" / "ref3.pdf").write_bytes(paper(E3["title"]))
    res = I.ingest(job, [], None, min_bytes=MINB)
    assert [(a["rid"], a["method"]) for a in res["accepted"]] == [("3", "title")]
    assert L.load(job / "literature" / "library")["3"].fulltext_source == "human_inbox"


def test_override_is_explicit_and_logged(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"odd.pdf": paper("A scanned old paper without a printed identifier")})
    res = run_ingest(job, d, overrides={"odd.pdf": "3"})
    assert [(a["rid"], a["method"]) for a in res["accepted"]] == [("3", "operator_override")]
    assert "operator_override" in (job / "literature" / "ingest_log.jsonl").read_text()


def test_old_files_are_not_scanned_and_partial_downloads_are_skipped(tmp_path):
    job = make_job(tmp_path)
    d = dl(tmp_path, {"old.pdf": paper("x", doi=E2["doi"]), "new.pdf.crdownload": paper("x", doi=E3["doi"])})
    os.utime(d / "old.pdf", (time.time() - 10 * 86400,) * 2)
    res = I.ingest(job, [d], since_hours=24, min_bytes=MINB)
    assert res["downloads_scanned"] == 0 and res["accepted"] == []


def test_determinism(tmp_path):
    outs = []
    for k in range(2):
        t = tmp_path / f"r{k}"
        t.mkdir()
        job = make_job(t)
        d = dl(t, {"a.pdf": paper("x", doi=E2["doi"]), "b.pdf": paper(E3["title"]), "c.pdf": b"junk", "d.pdf": paper("q", doi="10.1/zz")})
        res = run_ingest(job, d)
        strip = lambda items: [{k_: v for k_, v in i.items()} for i in items]       # noqa: E731
        outs.append(json.dumps({k_: strip(v) for k_, v in res.items() if k_ != "downloads_scanned"}, sort_keys=True))
    assert outs[0] == outs[1]


def test_the_ingest_module_has_no_network_and_stores_no_credentials():
    import ast
    banned = ("httpx", "requests", "socket", "urllib.request", "urllib3", "http", "ftplib", "smtplib", "ssl", "browser_cookie3", "keyring")
    for mod in (I, BW):
        tree = ast.parse(Path(mod.__file__).read_text())
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        bad = {x for x in names if any(x == b or x.startswith(b + ".") for b in banned)}
        assert not bad, (mod.__name__, bad)          # no network or credential-store module is imported (urllib.parse only builds a link string)


# ------------------------------------------------------------------ the worklist
def test_worklist_is_grouped_by_doi_prefix_labelled_by_the_majority_publisher_with_reasons_and_lookup_links(tmp_path):
    ents = [dict(E2), dict(E3), dict(E5), dict(rid="7", reference="G. H, “Seventh Paper Title About Antennas in Tissue,” 2020.", title="Seventh Paper Title About Antennas in Tissue", doi="10.1109/x.7"),
            dict(rid="9", reference="K. L, “Ninth Paper Title About Wireless Telemetry Links,” 2021.", title="Ninth Paper Title About Wireless Telemetry Links", doi="10.5555/zeta.9")]
    job = make_job(tmp_path, entries=ents)
    lit = job / "literature"
    lib = L.load(lit / "library")
    lib["2"].notes = ["oa_pdf: HTTP 403 for https://x/y.pdf"]
    lib["3"].notes = ["ieee_xplore: paywalled (LOCKED); needs institutional auth token or the inbox"]
    lineage = {"2": ["IEEE AP Society", "Institute of Electrical and Electronics Engineers"], "3": ["Odd Society", "Springer Nature"],
               "7": ["IEEE AP Society", "Institute of Electrical and Electronics Engineers"], "9": ["Zeta Society", "Zeta Publisher"]}
    for rid, pub in lineage.items():
        cache = lit / "library" / "openalex" / f"{hashlib.sha256(lib[rid].reference.encode()).hexdigest()[:16]}.json"
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps({"primary_location": {"source": {"host_organization_lineage_names": pub}}}))
    path, rows = BW.write(lit, lib)
    assert [r["ref_id"] for r in rows] == ["2", "3", "7", "9", "5"]                      # prefix 10.1109 together, then 10.5555, then no DOI
    assert [r["publisher"] for r in rows] == ["Institute of Electrical and Electronics Engineers"] * 3 + ["Zeta Publisher", "(no DOI)"]
    by = {r["ref_id"]: r for r in rows}                                                  # ref 3's odd label is outvoted within its prefix
    assert by["2"]["doi_link"] == "https://doi.org/10.1109/tap.2022.3197272" and by["2"]["target_file"] == "ref2.pdf"
    assert "HTTP 403" in by["2"]["why_open_access_failed"] and "paywalled" in by["3"]["why_open_access_failed"]
    assert by["5"]["doi_link"] == "" and by["5"]["lookup_link"].startswith("https://www.google.com/search?q=")
    assert by["5"]["title"].startswith("A Tutuki Via-Mutudede") and "Ahmad" not in by["5"]["title"]
    tsv = list(csv.reader(open(path), delimiter="\t"))
    odd = L.LibraryEntry(rid="11", reference="A. Iqbal, M. Al-Hasan and T. A. Denidni, \u201dSelfDiplexing Deturizeze MIMO Lovaba,\u201d in IEEE AWPL, 2020.")
    assert BW.display_title(odd) == "SelfDiplexing Deturizeze MIMO Lovaba"             # a closing quote mark on both sides
    assert tsv[0] == BW.FIELDS and len(tsv) == 6 and all(len(r) == len(BW.FIELDS) for r in tsv)


def test_worklist_is_header_only_when_everything_has_text_and_next_line_counts(tmp_path):
    job = make_job(tmp_path, have_text=("2", "3", "5"))
    path, rows = BW.write(job / "literature")
    assert rows == [] and path.read_text().strip() == "\t".join(BW.FIELDS)
    job2 = make_job(tmp_path / "x")
    _, rows2 = BW.write(job2 / "literature")
    nl = BW.next_line(job2, rows2)
    assert nl.startswith("NEXT: browser retrieval: 3 cited papers have no full text") and "docs/BROWSER_RETRIEVAL.md" in nl
    assert "pipeline.literature.ingest" in nl


def test_library_stage_prints_next_and_can_stop_cleanly(tmp_path, monkeypatch, capsys):
    job = make_job(tmp_path)
    (job / "manuscript").mkdir()
    (job / "manuscript" / "citations.json").write_text(json.dumps({"references": {}, "markers": []}))
    monkeypatch.setattr(L.Library, "build", lambda self, refs, reuse=None: list(L.load(job / "literature" / "library").values()))
    monkeypatch.setattr(sys, "argv", ["run", str(job), "library", "--stop-for-browser"])
    with pytest.raises(SystemExit) as ex:
        R.main()
    assert ex.value.code == 3
    out = capsys.readouterr().out
    assert "NEXT: browser retrieval: 3 cited papers" in out and (job / "literature" / "NEEDS_BROWSER.tsv").is_file()


# ------------------------------------------------------------------ resume of the citation checks
class Fake:
    def __init__(self):
        self.rank_only, self.verdict_pairs = [], []

    async def rank_all(self, markers, library, libdir, url, model, concurrency=16, context="", only=None):
        self.rank_only.append(None if only is None else sorted(only))
        out = []
        for m in markers:
            for rid in m["ids"]:
                if only is not None and (m["_i"], str(rid)) not in only:
                    continue
                e = library.get(str(rid))
                out.append(dict(marker_index=m["_i"], marker=m["marker"], rid=str(rid), page=1, sentence=m["sentence"], n_ids=1, context=context,
                                text_sha=e.sha256 if e and e.text else None,
                                evidence="fulltext" if e and e.text else ("abstract" if e and e.abstract else "reference_string"),
                                abstract=None if (e and e.text) else (e.abstract if e else None), passages=["p"] if e and e.text else None))
        return out

    async def verdict_all(self, items, markers, library, url, model, authors, concurrency=16, libdir=None, sampling=None):
        self.verdict_pairs.append([(i["marker_index"], i["rid"]) for i in items])
        return [C.CitationCheck(i["marker_index"], i["marker"], i["rid"], 1, i["sentence"], i["evidence"],
                                "SUPPORTED" if i["evidence"] == "fulltext" else "OK_TOPICAL") for i in items]


@pytest.fixture
def cite_job(tmp_path, monkeypatch):
    job = make_job(tmp_path, entries=(E2, E3), have_text=("2",))
    (job / "manuscript").mkdir()
    markers = [{"marker": "[2]", "ids": ["2"], "page": 1, "sentence": "Sentence about two."},
               {"marker": "[3]", "ids": ["3"], "page": 1, "sentence": "Sentence about three."}]
    (job / "manuscript" / "citations.json").write_text(json.dumps({"references": {}, "markers": markers}))
    (job / "manuscript" / "text_order_sanitized.txt").write_text("Title\n")
    fake = Fake()
    monkeypatch.setattr(C, "rank_all", fake.rank_all)
    monkeypatch.setattr(C, "verdict_all", fake.verdict_all)
    import pipeline.literature.related as REL
    monkeypatch.setattr(REL, "manuscript_head", lambda mdir: ("A Title", None))
    return job, fake, monkeypatch


def stage(monkeypatch, job, name, *extra):
    monkeypatch.setattr(sys, "argv", ["run", str(job), name, "--model", "m", "--url", "http://x/v1", *extra])
    R.main()


def test_rerun_rechecks_only_the_citation_whose_full_text_just_arrived(cite_job):
    job, fake, mp = cite_job
    lit = job / "literature"
    stage(mp, job, "cite-rank")
    stage(mp, job, "cite-verdict")
    assert fake.rank_only == [[(0, "2"), (1, "3")]] and fake.verdict_pairs == [[(0, "2"), (1, "3")]]
    first = json.loads((lit / "citation_checks.json").read_text())
    assert [c["verdict"] for c in first] == ["SUPPORTED", "OK_TOPICAL"]
    stage(mp, job, "cite-rank")                                                   # nothing changed: the judge is not called at all
    stage(mp, job, "cite-verdict")
    assert len(fake.rank_only) == 1 and len(fake.verdict_pairs) == 1
    assert json.loads((lit / "citation_checks.json").read_text()) == first
    page1 = [E3["title"]] + [FILL[i:i + 90] for i in range(0, len(FILL), 90)]
    (lit / "inbox" / "ref3.pdf").write_bytes(make_pdf([page1, ["page two " + FILL[:200]]]))
    res = I.ingest(job, [], None, min_bytes=MINB)                                  # the full text of reference 3 arrives
    assert [a["rid"] for a in res["accepted"]] == ["3"]
    stage(mp, job, "cite-rank")
    stage(mp, job, "cite-verdict")
    assert fake.rank_only[-1] == [(1, "3")] and fake.verdict_pairs[-1] == [(1, "3")] and len(fake.rank_only) == 2     # only that pair is redone
    final = json.loads((lit / "citation_checks.json").read_text())
    assert [c["verdict"] for c in final] == ["SUPPORTED", "SUPPORTED"] and [c["rid"] for c in final] == ["2", "3"]
    assert first[0] == final[0]                                                    # the untouched pair is byte-identical


def test_changed_code_or_no_resume_flag_recomputes_everything(cite_job):
    job, fake, mp = cite_job
    stage(mp, job, "cite-rank")
    stage(mp, job, "cite-rank", "--no-resume")
    assert len(fake.rank_only) == 2 and fake.rank_only[-1] == [(0, "2"), (1, "3")]
    stage(mp, job, "cite-rank")
    assert len(fake.rank_only) == 2                                                # unchanged: no call
    mp.setattr(RS, "code_hash", lambda: "changed-code")
    stage(mp, job, "cite-rank")
    assert len(fake.rank_only) == 3 and fake.rank_only[-1] == [(0, "2"), (1, "3")]    # stale reuse is never allowed


def test_changed_sentence_is_recomputed(cite_job):
    job, fake, mp = cite_job
    stage(mp, job, "cite-rank")
    cj = json.loads((job / "manuscript" / "citations.json").read_text())
    cj["markers"][1]["sentence"] = "A different sentence about three."
    (job / "manuscript" / "citations.json").write_text(json.dumps(cj))
    stage(mp, job, "cite-rank")
    assert fake.rank_only[-1] == [(1, "3")]
