"""Identity of publisher-API full texts (Elsevier TDM, IEEE Xplore), from what the API states for the copy (2026-12-25)."""
import pytest

from pipeline.literature import identity
from pipeline.literature import library as L

DOI, TITLE = "10.1016/s1053-8119(03)00202-7", "Dynamic causal modelling"
REF = f'Friston, K. J., Harrison, L.. "{TITLE}." NeuroImage 19 (2003). doi:{DOI}'
BODY = "\n" + "In this paper we present an approach to identification. " * 100


def els(doi=DOI, title=TITLE, authors="Friston, K.J. Harrison, L.", pii="S1053-8119(03)00202-7"):
    return (f"https://api.elsevier.com/content/article/pii/S1053811903002027 doi:{doi} 1-s2.0-S1053811903002027 {doi} {pii} "
            f"{title}  NeuroImage Journal fla 10538119 19 4 text/plain 2003-08-31 Elsevier Science (USA). {authors} " + BODY)


def entry(source="elsevier_tdm", ref=REF, doi=DOI, title=TITLE, url=None):
    return L.LibraryEntry(rid="1", reference=ref, doi=doi, title=title, fulltext_source=source,
                          fulltext_url=url or L.ELSEVIER + (doi or ""))


def test_elsevier_header_confirms_and_a_doi_with_parentheses_is_read_whole():
    assert identity.confirmed(entry(), els())


@pytest.mark.parametrize("text", [
    els(doi="10.1016/s1053-8119(03)00999-9"),                        # the API answered with another DOI
    els(title=TITLE + " Part II"),
    els(title="Comment on " + TITLE),
    els(authors="Stranger, C."),
    els(authors="Fristonson, K."),
    BODY + els(),                                                     # the header counts only at the start
])
def test_elsevier_wrong_paper_is_refused(text):
    assert not identity.confirmed(entry(), text)


def test_elsevier_another_request_or_another_stated_doi_is_refused():
    assert not identity.confirmed(entry(url=L.ELSEVIER + "10.1016/other"), els())
    assert not identity.confirmed(entry(ref=REF.replace("00202-7", "00203-9")), els())
    assert not identity.confirmed(entry(source="oa_pdf"), els())     # the header is trusted from that API only


def test_latex_commands_in_the_printed_title_are_not_words_of_it():
    ref = 'Sweeney, S. T.. "Toxin expression in \\textit{Drosophila} neurons." Neuron 14 (1995).'
    assert identity.confirmed(entry(ref=ref), els(title="Toxin expression in Drosophila neurons", authors="Sweeney, Sean T"))


class Answer:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class Xplore:
    def __init__(self, record):
        self.record = record

    def get(self, url, **kw):
        if url.endswith("/fulltext"):
            return Answer({"response": {"body": {"sec": [{"label": "I.", "title": "Introduction", "p": [BODY * 2]}]}}})
        return Answer({"articles": [self.record]})


RECORD = {"doi": DOI.upper(), "article_number": "1", "title": TITLE,
          "authors": {"authors": [{"full_name": "K. J. Friston"}, {"full_name": "L. Harrison"}]}}


def fetch_ieee(tmp_path, monkeypatch, **record):
    monkeypatch.setenv("MKPR_PAPER_STORE_CONFIG", str(tmp_path / "none.json"))
    monkeypatch.delenv("MKPR_PAPER_STORE", raising=False)
    lib = L.Library(tmp_path / "lib", client=Xplore({**RECORD, **record}), delay=0)
    lib.store = None
    e = entry("", url="x")
    got = lib._ieee(e, "key")
    return e, got, (tmp_path / "lib" / e.text).read_text() if got else ""


def test_ieee_record_is_kept_with_the_text_and_confirms_it(tmp_path, monkeypatch):
    e, got, text = fetch_ieee(tmp_path, monkeypatch)
    assert got and identity.confirmed(e, text) and "§ I. Introduction" in text


@pytest.mark.parametrize("record", [
    {"title": TITLE + ": Part II"}, {"title": None}, {"authors": {"authors": [{"full_name": "C. Stranger"}]}}, {"authors": None},
])
def test_ieee_record_of_another_paper_is_refused(tmp_path, monkeypatch, record):
    e, got, text = fetch_ieee(tmp_path, monkeypatch, **record)
    assert got and not identity.confirmed(e, text)


@pytest.mark.parametrize("doi", ["10.1109/other.1", None])
def test_ieee_answer_with_another_or_no_doi_is_not_stored(tmp_path, monkeypatch, doi):
    e, got, _ = fetch_ieee(tmp_path, monkeypatch, doi=doi)
    assert not got and not e.text and "DOI" in e.notes[-1]


def test_ieee_body_without_the_record_stays_unconfirmed():
    assert not identity.confirmed(entry("ieee_xplore_oa"), f"\n§ I. Introduction\n\n{TITLE} Friston {DOI}{BODY}")
