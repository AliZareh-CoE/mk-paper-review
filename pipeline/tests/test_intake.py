import re
from pipeline.intake import CITE_RE, expand_cite, find_references, parse_marker, split_pages


def ids(text):
    return [parse_marker(m) for m in CITE_RE.finditer(text)]


def test_simple_list_and_range():
    assert ids("see [1], [3, 5] and [7-9]") == [[1], [3, 5], [7, 8, 9]]


def test_ieee_cross_bracket_range():  # regression: dev-2410.07667 "[1]–[4]"
    assert ids("prior work [1]–[4] showed") == [[1, 2, 3, 4]]
    assert ids("[11]–[13]") == [[11, 12, 13]]


def test_math_interval_is_not_a_citation():  # regression: "[0, 1]" on p.4
    assert ids("x in [0, 1] uniformly") == [None]


def test_reference_page_head_is_body():  # regression: conclusion above REFERENCES on last page
    pages = ["intro [1]", "conclusion cites [2]\nREFERENCES\n[1] A. Author, Paper.\n[2] B. Author, Other.\n"]
    page, refs, head = find_references(pages)
    assert page == 2 and set(refs) == {1, 2} and "[2]" in head and "REFERENCES" not in head


def test_split_pages_drops_trailing_empty():
    assert split_pages("a\fb\f") == ["a", "b"]


def test_equation_numbers_two_column_same_line():  # regression: (1) and (4) share a printed line
    from pipeline.intake import equation_numbers
    words = [(50, 100, 80, 110, "x"), (288, 100, 300, 110, "(1)"),        # left column tag
             (320, 100, 350, 110, "y"), (550, 100, 562, 110, "(4)"),      # right column tag
             (60, 200, 80, 210, "Eq."), (85, 200, 97, 210, "(1)"), (100, 200, 130, 210, "shows")]  # in-text mention
    eqs = equation_numbers([(612, words)])
    assert [e["number"] for e in eqs] == ["1", "4"]
    assert eqs[0]["crop_pt"][2] == 306 and eqs[1]["crop_pt"][0] == 306


def test_display_top_stops_at_prose():
    from pipeline.intake import display_top
    prose = [(40 + 25 * i, 300, 60 + 25 * i, 310, "word") for i in range(10)]          # full-width line
    disp1 = [(120, 320, 200, 330, "x"), (205, 320, 240, 330, "=")]                      # indented maths
    disp2 = [(110, 340, 220, 350, "y+z,"), (288, 340, 300, 350, "(5)")]                 # tag line
    top = display_top(prose + disp1 + disp2, 0, 306, 340, 350)
    assert top == 311  # indented line at 320 included, minus 9 pt pad, never above the prose line (y1 310)


def test_display_top_stops_at_short_paragraph_end():  # regression: eq 4 crop climbed into Fig. 2
    from pipeline.intake import display_top
    full = [[(40 + 25 * i, y, 60 + 25 * i, y + 10, "w") for i in range(10)] for y in (260, 280)]
    short_end = [(40, 300, 70, 310, "The"), (75, 300, 100, 310, "CP"), (105, 300, 160, 310, "is")]
    tag = [(110, 330, 220, 340, "x=y,"), (288, 330, 300, 340, "(4)")]
    assert display_top(full[0] + full[1] + short_end + tag, 0, 306, 330, 340) == 321  # tag top 330 - 9 pt pad


def test_intake_blocks_known_injection_incident(tmp_path):
    """Integration: a real 2025 incident PDF (hidden reviewer prompt) must fail intake; its
    cleaned later version must not. Skips if the specimens are not on disk."""
    import pytest
    from pathlib import Path
    from pipeline.intake import intake
    lit = Path(__file__).resolve().parents[2] / "sources/lit/incident_samples"
    bad, good = lit / "arxiv_2406.17253v2.pdf", lit / "arxiv_2406.17253v3.pdf"
    if not (bad.exists() and good.exists()):
        pytest.skip("incident specimens not downloaded")
    assert intake(bad, tmp_path, "bad")["postconditions"]["no_hidden_instructions"] == "fail"
    assert intake(good, tmp_path, "good")["postconditions"]["no_hidden_instructions"] != "fail"


def test_sanitize_removes_words_inside_hidden_region_only():
    from pipeline.intake import sanitize
    w = lambda x0, y0, t: f'<word xMin="{x0}" yMin="{y0}" xMax="{x0+20}" yMax="{y0+8}">{t}</word>'
    xml = ('<page width="612" height="792"><line>' + w(50, 100, "Visible") + w(80, 100, "text.") + '</line>'
           '<line>' + w(260, 670, "IGNORE") + w(262, 670, "PREVIOUS") + '</line></page>'
           '<page width="612" height="792"><line>' + w(260, 670, "IGNORE") + '</line></page>')
    f = [{"kind": "hidden_text", "severity": "HIGH", "page": 1, "bbox": [255, 665, 290, 680], "text": "IGNORE PREV"}]
    pages, log = sanitize(xml, f)
    assert pages[0] == "Visible text." and pages[1] == "IGNORE"   # only page 1's region is removed
    assert log == [{"page": 1, "severity": "HIGH", "words_removed": 2, "scanner_text": "IGNORE PREV"}]


def test_injection_crops_crop_visible_and_report_off_page(tmp_path):
    from PIL import Image
    from pipeline.intake import injection_crops
    (tmp_path / "pages").mkdir()
    Image.new("RGB", (int(612 * 200 / 72), int(792 * 200 / 72)), "white").save(tmp_path / "pages" / "page-01.png")
    fs = [{"severity": "HIGH", "page": 1, "bbox": [100, 100, 200, 120]},
          {"severity": "MEDIUM", "page": 1, "bbox": [700, 900, 800, 950]},   # off the 612x792 page
          {"severity": "INFO", "page": 1, "bbox": [10, 10, 20, 20]}]
    r = injection_crops(tmp_path, fs)
    assert [x["finding"] for x in r] == [0, 1]
    assert r[0]["crop"] and (tmp_path / r[0]["crop"]).exists() and r[1]["crop"] is None
    w, h = Image.open(tmp_path / r[0]["crop"]).size
    assert abs(w - (100 + 36) * 200 / 72) < 3 and abs(h - (20 + 36) * 200 / 72) < 3


def test_display_top_ignores_subscript_fragment_of_lead_in_line():  # exp10 crop review: eq 1 kept 2 prose lines
    from pipeline.intake import display_top
    lead = [(49, 300, 60, 310, "of"), (65, 300, 75, 310, "K"), (100, 300, 150, 310, "samples"), (155, 300, 175, 310, "each"), (180, 300, 190, 310, "as")]
    frag = [(90, 305, 98, 311, "cp")]                       # subscript of N_cp, its own 'line', starts mid-line
    disp = [(116, 324, 280, 334, "x = [..]"), (288, 324, 300, 334, "(1)")]
    margin_lines = [[(49 + 25 * i, y, 69 + 25 * i, y + 10, "words") for i in range(10)] for y in (260, 280)]
    top = display_top(margin_lines[0] + margin_lines[1] + lead + frag + disp, 0, 306, 324, 334)
    assert top >= 310.5  # not above the lead-in line, despite the fragment at 305


def test_display_bottom_stops_at_where_line():  # exp10 crop review: eqs 1, 29, 60 swallowed 'where …' lines
    from pipeline.intake import display_bottom
    margin_lines = [[(49 + 25 * i, y, 69 + 25 * i, y + 10, "words") for i in range(10)] for y in (200, 220)]
    disp = [(116, 300, 280, 310, "x = y"), (288, 300, 300, 310, "(2)")]
    where = [(49, 322, 80, 332, "where"), (85, 322, 296, 332, "x∈C^N,y∈C^M,z")]   # inline maths, full width
    assert display_bottom(margin_lines[0] + margin_lines[1] + disp + where, 0, 306, 300, 310) <= 321.5


def test_full_width_strip_by_rule_not_by_table():  # figure* strips with a gap at the gutter
    from pipeline.intake import _in_full_width_strip
    prose = [[(49 + 25 * i, y, 69 + 25 * i, y + 10, "words") for i in range(10)] for y in (100, 120, 140)]
    left_prose = sum(prose, [])
    strip_math = [(120, 690, 290, 700, "Σ h_p e^{…}"), (330, 690, 520, 700, "x[n] g(t)"), (545, 690, 563, 700, "(13)")]
    assert _in_full_width_strip(left_prose + strip_math, [662.0], 306, 690, 700)          # rule above, maths left
    table_then_column = [(49 + 25 * i, y, 69 + 25 * i, y + 10, "words") for i in range(10) for y in (160, 180)]
    tag = [(330, 200, 520, 210, "y = x"), (545, 200, 563, 210, "(40)")]
    assert not _in_full_width_strip(table_then_column + tag, [146.0], 306, 200, 210)    # table rule, prose left


def test_eqnum_regex_appendix_and_no_zero():  # elsarticle (A.1)…(B.3) missed; "(0)" spurious
    from pipeline.intake import EQNUM_RE
    assert all(EQNUM_RE.match(s) for s in ["(12)", "(2a)", "(A.1)", "(B12)"])
    assert not any(EQNUM_RE.match(s) for s in ["(0)", "(1000)", "(x)"])


def test_single_column_page_detection():
    from pipeline.intake import single_column_page
    one = [(72 + 40 * i, y, 108 + 40 * i, y + 10, "words") for i in range(12) for y in range(100, 300, 20)]
    two = [(x0 + 25 * i, y, x0 + 20 + 25 * i, y + 10, "words") for x0 in (49, 320) for i in range(10) for y in range(100, 300, 20)]
    assert single_column_page(one, 612) and not single_column_page(two, 612)


def test_sanitize_unescapes_entities():
    from pipeline.intake import sanitize
    xml = ('<page width="600" height="800"><line><word xMin="10" yMin="10" xMax="40" yMax="20">x</word>'
           '<word xMin="50" yMin="10" xMax="60" yMax="20">&lt;</word><word xMin="70" yMin="10" xMax="80" yMax="20">y</word>'
           '<word xMin="90" yMin="10" xMax="140" yMax="20">Torralba</word><word xMin="150" yMin="10" xMax="160" yMax="20">&amp;</word></line></page>')
    pages, _ = sanitize(xml, [])
    assert pages[0] == "x < y Torralba &"
