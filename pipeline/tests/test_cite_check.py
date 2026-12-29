from pipeline.cite_check import self_cite_flags

REFS = {"16": {"reference": "S. E. Zegrar, H. Arslan, “Radar sensing with OTFS,” IEEE TWC, 2024."},
        "27": {"reference": "R. Example and M. Sample, “Token-based layout design for paired widgets,” GLOBECOM, 2024."}}
AUTH = ["Alex Example", "Sam Sample"]


def test_self_citation_needs_shared_author():
    m = [{"marker": "[16]", "ids": [16], "sentence": "We propose a new frame, which is partially presented in [16]."}]
    assert [f["rid"] for f in self_cite_flags(m, REFS, AUTH)] == ["16"]
    m2 = [{"marker": "[27]", "ids": [27], "sentence": "We propose a new frame, which is partially presented in [27]."}]
    assert self_cite_flags(m2, REFS, AUTH) == []


def test_non_self_citation_sentences_ignored():
    m = [{"marker": "[16]", "ids": [16], "sentence": "OTFS has been studied for radar [16]."}]
    assert self_cite_flags(m, REFS, AUTH) == []
