"""Shared paper store (operator 2026-12-25): a downloaded paper is not downloaded again. Fake downloader only."""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from pipeline import driver
from pipeline.literature import library as L
from pipeline.literature import store as S
from pipeline.tests import fake_library_http as F

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def env(tmp_path, monkeypatch):
    fitz = pytest.importorskip("pymupdf")
    d = fitz.open()
    d.new_page().insert_textbox((50, 50, 550, 800), "Shared stores keep one copy of each paper. " * 40)
    d.save(tmp_path / "served.pdf")
    (tmp_path / "store").mkdir()
    (tmp_path / "paper_store.json").write_text("{}")
    for k, v in {"MKPR_PAPER_STORE": tmp_path / "store", "MKPR_PAPER_STORE_CONFIG": tmp_path / "paper_store.json",
                 "FAKE_PDF": tmp_path / "served.pdf", "FAKE_HTTP_LOG": tmp_path / "downloads.log", "FAKE_LICENSE": "cc-by",
                 "MKPR_HTTP": "pipeline.tests.fake_library_http:make"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    return tmp_path


def downloads(tmp) -> int:
    p = tmp / "downloads.log"
    return len(p.read_text().splitlines()) if p.exists() else 0


def build(tmp, job, ref=F.REF):
    return L.Library(tmp / job / "literature" / "library", delay=0).build({"1": ref})[0]


def served_sha(tmp) -> str:
    return hashlib.sha256((tmp / "served.pdf").read_bytes()).hexdigest()


def intact(tmp, job, e):
    lib = tmp / job / "literature" / "library"
    assert hashlib.sha256((lib / e.pdf).read_bytes()).hexdigest() == served_sha(tmp) == e.sha256
    assert "Shared stores" in (lib / e.text).read_text()


def test_second_job_downloads_nothing_and_the_record_says_where_from(env):
    build(env, "a")
    e = build(env, "b")
    assert downloads(env) == 1 and e.licence == "cc-by" and e.fulltext_url == F.PDF_URL and not e.needs_human
    intact(env, "b", e)
    recs = [json.loads(p.read_text()) for p in (env / "store" / "index").rglob("*.json")]
    assert recs and all(r["sha256"] == served_sha(env) and r["url"] == F.PDF_URL and r["licence"] == "cc-by" and r["date"] for r in recs)


def driver_library_stage(env, monkeypatch, job):
    run = driver.Run({"pdf": "none.pdf", "local_only": "off", "jobs_root": str(env / "jobs"), "slug": job}, client=None)
    (run.m).mkdir(parents=True)
    (run.m / "citations.json").write_text(json.dumps({"references": {"1": F.REF}, "markers": []}))
    real = run.tool
    monkeypatch.setattr(run, "tool", lambda args, *a: None if "pipeline.venue_recommend" in args else real(args, *a))
    run.evidence()
    return L.load(run.job / "literature" / "library")["1"]


def test_driver_second_job_downloads_nothing(env, monkeypatch):
    first = driver_library_stage(env, monkeypatch, "a")
    second = driver_library_stage(env, monkeypatch, "b")
    assert first.text and second.text and second.sha256 == first.sha256 and downloads(env) == 1


def test_found_by_doi_and_by_title_without_a_lookup(env):
    build(env, "a")
    for i, ids in enumerate(({"doi": F.DOI.upper()}, {"title": F.TITLE.upper() + "."})):
        e = L.LibraryEntry(rid="1", reference="x", resolved=True, **ids)
        L.Library(env / f"k{i}" / "library", delay=0).fulltext(e)
        assert e.text, ids
    assert downloads(env) == 1


def test_same_title_with_another_doi_is_not_the_same_paper(env):
    st = S.PaperStore(env / "store")
    st.put(b"data", S.keys(doi="10.1/a", title="Some rather long title here"), "a", licence="cc0", kind="text")
    assert st.get(S.keys(title="Some rather long title here"), "b")
    assert not st.get(S.keys(doi="10.1/b", title="Some rather long title here"), "b")
    assert S.keys(title="Introduction") == []                       # too short to identify a paper


@pytest.mark.parametrize("licence", ["", "cc-by-nc-nd", "publisher-specific-oa"])
def test_other_licences_stay_with_the_job_until_the_switch_is_on(env, monkeypatch, licence):
    monkeypatch.setenv("FAKE_LICENSE", licence)
    build(env, "a")
    build(env, "a")
    assert downloads(env) == 1                                      # the job that fetched it may reuse it
    build(env, "b")
    assert downloads(env) == 2                                      # another job may not
    (env / "paper_store.json").write_text('{"share_restricted": true}')
    intact(env, "c", build(env, "c"))
    assert downloads(env) == 2


@pytest.mark.parametrize("damage", [lambda p: p.write_bytes(p.read_bytes()[:100]), lambda p: p.write_bytes(b"junk"), Path.unlink])
def test_damaged_file_is_detected_and_refetched(env, damage):
    build(env, "a")
    blob = next(p for p in (env / "store" / "blobs").rglob("*") if p.is_file())
    damage(blob)
    damaged = blob.read_bytes() if blob.exists() else None
    intact(env, "b", build(env, "b"))
    assert downloads(env) == 2 and hashlib.sha256(blob.read_bytes()).hexdigest() == served_sha(env)
    if damaged is not None:                                         # kept for inspection, not deleted
        assert [p.read_bytes() for p in (env / "store" / "quarantine").iterdir()] == [damaged]
    build(env, "c")
    assert downloads(env) == 2


def test_leftovers_of_a_crash_are_harmless(env):
    build(env, "a")
    for p in (env / "store" / "index").rglob("*.json"):
        p.write_text(p.read_text()[:20])                            # torn record
    (env / "store" / "tmp" / "half").write_bytes(b"%PDF-half")
    intact(env, "b", build(env, "b"))
    build(env, "c")
    assert downloads(env) == 2


def test_concurrent_jobs_download_once_and_corrupt_nothing(env):
    child = {**os.environ, "FAKE_DELAY": "1", "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    procs = []
    for i in range(4):
        m = env / f"p{i}" / "manuscript"
        m.mkdir(parents=True)
        (m / "citations.json").write_text(json.dumps({"references": {"1": F.REF}, "markers": []}))
        procs.append(subprocess.Popen([sys.executable, "-m", "pipeline.literature.run", str(m.parent), "library"], cwd=ROOT, env=child))
    assert [p.wait(120) for p in procs] == [0] * 4
    for i in range(4):
        intact(env, f"p{i}", L.load(env / f"p{i}" / "literature" / "library")["1"])
    assert downloads(env) == 1


def _hammer(args):
    root, n = args
    st, out = S.PaperStore(Path(root)), []
    for k in range(20):
        data = f"paper {k % 3}".encode() * 5000
        st.put(data, S.keys(doi=f"10.1/{k % 3}"), f"job{n}", licence="cc-by", kind="text")
        out.append(st.get(S.keys(doi=f"10.1/{k % 3}"), f"job{n}")[1] == data)
    return all(out)


def test_concurrent_writers_without_the_lock(env):
    with ProcessPoolExecutor(6) as ex:
        assert all(ex.map(_hammer, [(str(env / "store"), n) for n in range(6)]))
    for p in (env / "store" / "blobs").rglob("*"):
        assert p.is_dir() or hashlib.sha256(p.read_bytes()).hexdigest() == p.name
    assert not (env / "store" / "quarantine").exists() and not list((env / "store" / "tmp").iterdir())


def test_the_root_is_configuration_only(env, monkeypatch, capsys):
    monkeypatch.delenv("MKPR_PAPER_STORE")
    assert S.PaperStore.configured() is None                        # nothing set: no store, no built-in location
    (env / "paper_store.json").write_text(json.dumps({"root": str(env / "store")}))
    st = S.PaperStore.configured()
    assert st.root == env / "store" and st.share_restricted is False
    monkeypatch.setenv("MKPR_PAPER_STORE", str(env / "not-mounted"))
    assert S.PaperStore.configured() is None and not (env / "not-mounted").exists()
    assert "not-mounted" in capsys.readouterr().out
    build(env, "a")
    assert downloads(env) == 1                                      # a missing disk never stops a job


def test_3gpp_versions_are_different_documents():
    a = S.spec_key("3GPP TS 38.213 V17.2.0, 2022", ("TS", "38", "213"))
    assert a != S.spec_key("3GPP TS 38.213 V16.1.0, 2020", ("TS", "38", "213"))
    assert a == S.spec_key("3GPP, “Physical layer,” TS 38.213 V17.2.0, Jun. 2022.", ("TS", "38", "213"))


def seeded(env, **ids):
    st = S.PaperStore(env / "store")
    st.put(b"the other paper " * 100, S.keys(**ids), "a", licence="cc-by", kind="text", source="arxiv", url="u",
           title=ids.get("title") or F.TITLE, year=2020)
    return st


def looked_up(env, monkeypatch, **entry):
    lib = L.Library(env / "j" / "library", delay=0)
    monkeypatch.setattr(lib, "_fetch", lambda e: e)
    return lib.fulltext(L.LibraryEntry(rid="1", **entry)).text


def test_a_wrong_arxiv_id_in_a_reference_does_not_bring_another_paper(env, monkeypatch):
    seeded(env, arxiv="2001.00001")
    assert not looked_up(env, monkeypatch, reference='B, "An entirely unrelated manuscript on antennas," arXiv:2001.00001')
    assert looked_up(env, monkeypatch, reference=f'B, "{F.TITLE}," arXiv:2001.00001')


def test_an_unresolved_reference_is_not_matched_by_title_alone(env, monkeypatch):
    seeded(env, title=F.TITLE)
    assert not looked_up(env, monkeypatch, reference=F.REF)
    assert not looked_up(env, monkeypatch, reference="x", resolved=True, title=F.TITLE, year=1999)
    assert looked_up(env, monkeypatch, reference="x", resolved=True, title=F.TITLE, year=2020)


def test_non_ascii_letters_keep_titles_apart():
    assert S.keys(title="Outage analysis over κ-μ fading channels") != S.keys(title="Outage analysis over α-μ fading channels")


def test_only_the_etsi_file_is_kept_as_the_specification(env, monkeypatch):
    lib = L.Library(env / "j" / "library", delay=0)

    def fallback(e):
        lib._store_text(e, b"not the specification " * 100, "oa_pdf", "u")
    monkeypatch.setattr(lib, "_fetch", fallback)
    lib.fulltext(L.LibraryEntry(rid="1", reference="3GPP TS 38.213 V17.2.0"))
    assert not list((env / "store").rglob("*.json"))
