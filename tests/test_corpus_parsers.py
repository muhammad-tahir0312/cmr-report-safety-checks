"""Corpus v3 readers on small synthetic inputs: ACC/AHA full texts (roman and arabic
COR cells), the Malaysian CPG's margin-grade placement, and JATS tables kept outside <body>."""

from cmr import corpus

_ROW = "1. In patients with suspected HCM, a TTE is recommended in the initial evaluation.1-6"


def _graded(units):
    return [(u.grade.cor, u.grade.loe, u.grade.cor_raw, u.grade.loe_raw, u.text) for u in units if u.grade]


def test_full_text_reads_roman_split_and_arabic_cells_and_stops_at_supportive_text():
    page = "\n".join([
        "COR LOE Recommendations",
        "I", "B-NR",  # a cell split over two lines (ACHD 2018)
        "1. Patients with ACHD should be managed with an ACHD cardiologist.S3.3-1",
        "III: No Bene fit C-LD",  # ligature split (VA/SCD 2017)
        "2. An ICD should not be implanted until the VA is controlled.S7-14",
        "Recommendation-Specific",
        "Supportive Text",
        "1. Patients cared for in specialized centers have lower mortality.",
    ])
    page2 = "\n".join(["COR LOE Recommendations", "2b B-R", _ROW, "Synopsis",
                       "1 A study of 400 patients is described here in the synopsis text."])
    rows = _graded(corpus._acc_aha_full_units([page, page2]))
    assert rows == [
        ("I", "B", "I", "B-NR", "1. Patients with ACHD should be managed with an ACHD cardiologist.S3.3-1"),
        ("III", "C", "III: No Benefit", "C-LD", "2. An ICD should not be implanted until the VA is controlled.S7-14"),
        ("IIb", "B", "2b", "B-R", _ROW),
    ]  # supportive text and the synopsis line "1 A study ..." carry no grade


def test_full_text_extra_loe_cells_rank_at_the_weakest_and_a_headerless_table_resumes():
    page = "\n".join([
        "some supportive text of the previous section, in the other column.",
        "I B-R 1. In patients with ischemic heart disease who survive SCA (LOE: B-R) or have",
        "stable sustained VT (LOE: B-NR), an ICD is recommended.",
        "B-NR",
        "IIa B-NR",
        "2. In patients with NICM and syncope, an ICD is reasonable if survival exceeds 1 year.",
    ])
    rows = _graded(corpus._acc_aha_full_units([page]))
    assert [(r[0], r[1], r[3]) for r in rows] == [("I", "B", "B-R; B-NR"), ("IIa", "B", "B-NR")]
    g = corpus.extract_grade("ICD placement is recommended. IIa C-LD", "acc_aha_full")
    assert (g.cor, g.loe, g.scheme) == ("IIa", "C", "ACC_AHA")


def test_margin_grade_goes_to_the_block_at_its_height_and_ambiguity_drops_it():
    parent = {0: None, 1: None, 2: 1, 3: None}
    lines = [(0, 100.0), (0, 109.6), (1, 129.0), (2, 138.6), (3, 158.0)]
    # beside block 0's first line; between block 1 (an item) and its sub-bullet 2: the item;
    # halfway between two unrelated blocks (2 and 3 are 19.4 apart: no line within 8 pt): dropped
    placed, bad = corpus._place_grades(lines, [("I,B", 104.0), ("IIa,B", 133.8), ("I,A", 148.3)], parent)
    assert placed == {0: "I,B", 1: "IIa,B"} and bad == ["I,A@148: no line"]
    # two sibling blocks equally near: ambiguous, not guessed
    placed, bad = corpus._place_grades([(0, 100.0), (3, 109.6)], [("I,A", 104.8)], {0: None, 3: None})
    assert placed == {} and "between two blocks" in bad[0]
    # two different grades on one block: neither kept
    placed, bad = corpus._place_grades([(0, 100.0), (0, 109.6)], [("I,A", 101.0), ("IIa,B", 108.0)], {0: None})
    assert placed == {} and bad


def test_margin_units_carry_lead_ins_and_criteria_but_not_unrelated_siblings():
    B = corpus._Block
    blocks = [
        B(1, 50.0, "S", "Prophylactic ICD implantation may be considered in patients with:"),
        B(1, 50.5, "S", "Prior MI and 40 days after an MI and:", parent=0),
        B(1, 59.0, "S", "LVEF ≤ 35% with NYHA class II-III.496", parent=1),
        B(1, 50.5, "S", "Non ischemic cardiomyopathy LVEF < 35%, on GDMT, and", parent=0),
        B(1, 59.0, "S", "Mild to moderate HF symptoms (NYHA class II-III)", parent=3),
        B(2, 50.0, "T", "Patients with all the following criteria can be considered for CRT:"),
        B(2, 50.5, "T", "Sinus rhythm", parent=5),
        B(2, 50.5, "T", "LBBB", parent=5),
        B(2, 50.5, "T", "QRS duration on resting 12 - lead ECG:", parent=5),
        B(2, 59.0, "T", "≥ 150ms", parent=8),
    ]
    g = {i: corpus._my_grade(t) for i, t in {2: "I,A", 4: "I, B", 9: "I,A"}.items()}
    rows = [(u.grade.cor, u.grade.loe, u.text) for u in corpus._my_units(blocks, g, {}) if u.grade]
    assert rows == [
        ("I", "A", "Prophylactic ICD implantation may be considered in patients with: Prior MI and 40 days "
                   "after an MI and: LVEF ≤ 35% with NYHA class II-III.496"),
        ("I", "B", "Prophylactic ICD implantation may be considered in patients with: Non ischemic "
                   "cardiomyopathy LVEF < 35%, on GDMT, and Mild to moderate HF symptoms (NYHA class II-III)"),
        ("I", "A", "Patients with all the following criteria can be considered for CRT: Sinus rhythm LBBB "
                   "QRS duration on resting 12 - lead ECG: ≥ 150ms"),
    ]
    assert corpus._my_grade("l,C") is None  # p.73 prints a lower-case L: not read as a grade


def test_jats_floats_reads_tables_outside_body_only_for_its_style(tmp_path):
    xml = ("<article><body><sec><title>Methods</title><p>The right ventricular volume was indexed to body "
           "surface area in every study.</p></sec></body><back><sec><table-wrap id='T1'><label>Table 1</label>"
           "<caption>Criteria</caption><table><thead><tr><th>Criterion</th><th>Revised</th></tr></thead>"
           "<tbody><tr><td>Major (by MRI)</td><td>RVEDV/BSA ≥110 ml/m2 male</td></tr></tbody></table>"
           "</table-wrap></sec></back></article>")
    f = tmp_path / "a.xml"
    f.write_text(xml)
    assert all("RVEDV" not in u.text for u in corpus._read_jats(f))  # default: body only, as before
    rows = [u.text for u in corpus._read_jats(f, floats=True) if u.section == "Table 1. Criteria"]
    assert rows == ["Table 1. Criteria", "Major (by MRI); Revised RVEDV/BSA ≥110 ml/m2 male."]


def test_new_styles_are_registered_only_on_corpus_v3_documents():
    new = {"acc_aha_full", "my_cpg_mupdf", "none_mupdf", "jats_floats"}
    assert {s.style for s in corpus.SOURCES if s.since == 1} & new == set()
    assert corpus.SOURCE_BY_ID["mycpg_hf_2023"].skip_pages  # each range justified in the note
    assert "PAGES NOT READ" in corpus.SOURCE_BY_ID["mycpg_hf_2023"].note


def test_esc26_closes_rows_on_b1_b2_levels_that_esc23_misses():
    line = "optimal FMT, to reduce the risk of HFH.303,304 IIa B1   "
    assert corpus._ESC_ROW_END.search(line) is None  # why esc23 merged these rows into the next
    m = corpus._ESC26_ROW_END.search(line)
    assert (m.group(1), m.group(2)) == ("IIa", "B1")
    assert corpus._ESC26_ROW_END.search("is recommended to confirm the diagnosis. I B").group(2) == "B"
    assert corpus._ESC26_ROW_END.search("supplementation with vitamin B1") is None


def test_jacc_symbol_font_comparators_are_restored_but_money_is_not():
    page = "\n".join(["COR LOE RECOMMENDATIONS", "1 B-NR",
                      "1. In adults with HCM and a wall thickness of $15 mm, aged #45 years, an ICD is advised.",
                      "Synopsis", "A cost below <$50,000 per QALY and ISSN 0735-1097/$36.00 stay as printed."])
    text = " ".join(u.text for u in corpus._acc_aha_full_units([page]))
    assert "≥15 mm" in text and "≤45 years" in text and "<$50,000" in text and "/$36.00" in text
