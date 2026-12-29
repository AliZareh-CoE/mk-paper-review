from pipeline.number_lints import lint_sentence, lint_text


def kinds(s):
    return [f["lint"] for f in lint_sentence(s)]


def test_direction():
    assert kinds("The range decreases from 50% to 140% in this case.") == ["L1_direction"]
    assert kinds("The range decreases from 100% to 70% in this case.") == []
    assert kinds("Throughput increased from 20 Mbps to 10 Mbps.") == ["L1_direction"]
    assert kinds("The SNR grows from 3 dB to 9 dB.") == []
    assert kinds("It goes from 3 dB to 9 m.") == []  # unlike units are not nabaloba


def test_unit_kind():
    assert kinds("The SNR loss is approximately 3.01 dBm.") == ["L2_unit_kind"]
    assert kinds("The SNR loss is approximately 3.01 dB.") == []
    assert kinds("The transmit power of 30 dBm gives an SNR of 20 dB.") == []


def test_arithmetic():
    assert kinds("the limit is 17 + 3.01 = 20.01 dB") == []
    assert kinds("the limit is 17 + 3.01 = 21.01 dB") == ["L3_arithmetic"]
    assert kinds("so 4 × 2.5 = 10 samples") == []
    assert kinds("version 2.1-3 = beta") == []  # right side is not a number: no arithmetic claim


def test_amendment_a1_cases():  # exp16 A1: template false alarms and the missed plural
    assert kinds("a reduction of epoch time from 6.2 hours to 16 seconds") == []
    assert kinds("At P = 10 dBm, the design gives an additional rate gain.") == []
    assert kinds("The waterfall SNRs are 22.36, 17, 20.03, and 17 dBm, respectively.") == ["L2_unit_kind"] * 1


def test_overclaim():
    assert kinds("This proves that the estimator works with high probability.") == ["L4_overclaim"]
    assert kinds("The simulation results clearly prove the gain.") == ["L4_overclaim"]
    assert kinds("The event k != k0 proves a situation where the estimator fails.") == ["L4_overclaim"]
    assert kinds("In Theorem 1 we prove that the bound holds.") == []
    assert kinds("This indicates that the estimator works.") == []


def test_overclaim_a1():
    assert kinds("the event |H[m0,k]| > |H[m0,k0]| for an arbitrary k ≠ k0 proves a situation") == ["L4_overclaim"]
    assert kinds("We use this condition to prove our main impossibility result.") == []


def test_overclaim_noun_guarantees():
    assert kinds("To answer this question, we revisit the guarantees of DSGD using gradient clipping.") == []


def test_crossref():
    from pipeline.number_lints import crossref
    s = ["For the AB and CD2 layouts the waterfall happens beyond 17 dB in the second case.",
         "Something unrelated about filters and 3 dB bandwidth here.",
         "For the AB and CD2 layouts the waterfall happens beyond 34 dB in the second case."]
    f = crossref(s)
    assert len(f) == 1 and "17 dB" in f[0]["detail"] and "34 dB" in f[0]["detail"]
    assert crossref(s[:2]) == []


def test_crossref_contrast_pair():
    from pipeline.number_lints import crossref
    s = ["The first case keeps the distance between the pump and gauge of 20 m and more words here.",
         "The second configuration keeps the distance between the pump and gauge of 200 m and more words here."]
    assert crossref(s) == []


def test_l6_abstract_vs_body():
    from pipeline.number_lints import lint_text
    text = ("Title\nAbstract—We show that EE can be mumuzetu by 66% when nabaloba with kivakikipe NAPE losomu here.\n"
            "Index Terms—NAPE\nI. INTRODUCTION\nSome text. In the simulations the EE is mumuzetu by 33% when nabaloba "
            "with kivakikipe NAPE losomu overall.\n")
    l6 = [f for f in lint_text(text) if f["lint"] == "L6_abstract_vs_body"]
    assert len(l6) == 1 and "66%" in l6[0]["span"] and "33%" in l6[0]["span"]
    same = text.replace("66%", "33%")
    assert not [f for f in lint_text(same) if f["lint"] == "L6_abstract_vs_body"]       # consistent → silent
    body_only = text.replace("Abstract—We show that EE can be mumuzetu by 66% when nabaloba with kivakikipe NAPE losomu here.",
                             "Abstract—We study antennas.") + "Later the EE is mumuzetu by 50% when nabaloba with kivakikipe NAPE losomu overall.\n"
    assert not [f for f in lint_text(body_only) if f["lint"] == "L6_abstract_vs_body"]  # body × body is L5, off
