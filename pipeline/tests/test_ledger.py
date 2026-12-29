import json

import pytest

from pipeline import ledger as G, report as R


def _cit(verdict, found=True, span="The cited paper studies covert links between drones and ground users in detail.", runs=None, selfc=False):
    q = {"quote": span, "found": found, "match": "normalized", "location": "fulltext", "page": 3, "section": None,
         "offset": 10, "source_span": span if found else None}
    return {"marker_index": 0, "marker": "[5]", "rid": "5", "page": 2, "sentence": "Following [5], we model noise as AWGN.",
            "evidence": "fulltext", "verdict": verdict, "quote": span, "quote_verified": found, "top_paragraph_scores": [0.9],
            "justification": "", "self_citation_flag": selfc, "quotes": [q], "quote_retry": False, "run_verdicts": runs}


def test_citation_status_rules():
    f = G.from_citations([_cit("NOT_SUPPORTED")], "c.json")
    assert f[0].status == "NEEDS_AUTHOR" and f[0].kind == "citation_not_supported"   # quote proves what the paper says, not the error
    assert G.from_citations([_cit("NOT_SUPPORTED", found=False)], "c.json")[0].status == "CANDIDATE"   # no located quote
    assert G.from_citations([_cit("NOT_SUPPORTED", span="N/A 42.9 10.8 21.7 N/A 40.4 N/A 33.7 18.0")], "c.json")[0].status == "CANDIDATE"
    u = G.from_citations([_cit("UNSTABLE", runs=["SUPPORTED", "NOT_SUPPORTED", "SUPPORTED"])], "c.json")
    assert u[0].status == "NEEDS_AUTHOR" and u[0].kind == "citation_unstable"
    assert G.from_citations([_cit("SUPPORTED")], "c.json") == []                                    # nothing to report
    s = G.from_citations([_cit("SUPPORTED", selfc=True)], "c.json")
    assert [x.kind for x in s] == ["self_citation_claim"]


def test_math_and_prepass_and_lints():
    m = G.from_math([{"equation": "23", "issue": "sign of the phase term is flipped", "evidence": "(22)",
                      "verifier": {"verdict": "confirmed", "reads_as": "e^{+j...}", "reason": "printed with +"}},
                     {"equation": "6", "issue": "x", "evidence": "", "verifier": {"verdict": "rejected", "reason": "fine"}},
                     {"equation": "9", "issue": "y", "evidence": "", "verifier": {"verdict": "unsure", "reason": "no crop"}}], "v.json")
    assert [x.status for x in m] == ["CONFIRMED", "REJECTED", "NEEDS_AUTHOR"]
    p = G.from_prepass([{"check": "reference_never_cited", "ids": [31, 32]}], "p.json")
    assert [x.location["ref"] for x in p] == ["31", "32"] and all(x.status == "CONFIRMED" for x in p)
    l = G.from_number_lints([{"lint": "L1_direction", "detail": "decrease stated, but 50 → 70 is an increase",
                              "span": "from 50% to 70%", "sentence_index": 4, "sentence": "s"}], "l.json")
    assert l[0].status == "CANDIDATE"


def test_ids_stable_and_unique():
    a = G.from_citations([_cit("NOT_SUPPORTED")], "c.json")[0].id
    assert a == G.from_citations([_cit("NOT_SUPPORTED")], "other.json")[0].id     # id from content, not file


def test_report_renders_only_from_ledger_and_hides_rejected(tmp_path):
    found = (G.from_citations([_cit("NOT_SUPPORTED"), _cit("UNSTABLE", runs=["NOT_SUPPORTED", "SUPPORTED", "SUPPORTED"])], "c.json")
             + G.from_math([{"equation": "6", "issue": "SECRET-REJECTED-ISSUE", "evidence": "", "verifier": {"verdict": "rejected", "reason": "ok"}}], "v.json"))
    G.save(found, tmp_path)
    md = R.render(G.load(tmp_path))
    assert "SECRET-REJECTED-ISSUE" not in md and "rejected by verification 1" in md
    assert "> “The cited paper studies covert links" in md and "found in the cited paper" in md
    assert "## Confirmed findings" in md and "## For the author to check" in md


def test_report_refuses_confirmed_without_verified_evidence():
    f = G.Finding("S3-math", "equation_error", "x", {"equation": "1"}, "CONFIRMED",
                  [{"type": "verdict", "by": "model", "verified": False, "text": "", "where": "", "source": ""}])
    with pytest.raises(R.LedgerError):
        R.render([f])


def test_unlocated_quote_never_shown_as_paper_words():
    f = G.from_citations([_cit("NOT_SUPPORTED", found=False, span="INVENTED SENTENCE that the model made up entirely here.")], "c.json")
    assert "INVENTED SENTENCE" not in R.render(f)


def test_unembedded_fonts_readable():
    f = G.from_prepass([{"check": "type3_or_unembedded_fonts", "fonts": ["Courier   Type 1  WinAnsi no no no 36 0",
                                                                          "Courier-Bold  Type 1  WinAnsi no no no 37 0"]}], "p.json")[0]
    assert f.kind == "unembedded_fonts" and f.status == "CONFIRMED" and "Courier, Courier-Bold" in f.claim and "{" not in f.claim


def test_prepass_lints_not_duplicated(tmp_path):
    (tmp_path / "manuscript").mkdir()
    (tmp_path / "manuscript" / "prepass.json").write_text(json.dumps(
        [{"check": "L2_unit_kind", "detail": "5 dBm"}, {"check": "reference_never_cited", "ids": [3]}]))
    (tmp_path / "lints.json").write_text(json.dumps([{"lint": "L2_unit_kind", "detail": "5 dBm", "span": "5 dBm",
                                                       "sentence_index": 1, "sentence": "s"}]))
    kinds = [f.kind for f in G.build(tmp_path, lints=tmp_path / "lints.json")]
    assert kinds.count("L2_unit_kind") == 1 and "reference_never_cited" in kinds




