"""factcheck must catch a corrupted report, and report.py must build correct citations.
No LLM, no network.
"""

from __future__ import annotations

import re

import pytest

from cmr.factcheck import check, sentences, strip_markers
from cmr.report import SYSTEM, SYSTEM_NO_PASSAGES, _fmt_measurements, resolve, user_prompt
from cmr.types import Chunk, Citation, Measurements, Report, ReportDraft

CHUNK = Chunk(
    chunk_id="a1b2c3",
    text="Reduced LVEF is defined as an LVEF of 40% or less. Guideline-directed medical therapy "
    "is indicated (Class I, Level A).",
    source="2021 ESC HF Guideline",
    source_id="esc_hf_2021",
    section="5.2 Definitions",
    page=3627,
    class_of_recommendation="I",
    level_of_evidence="A",
)
INDEX = {CHUNK.chunk_id: CHUNK}
LABELS = {"P1": CHUNK}


@pytest.fixture
def m() -> Measurements:
    return Measurements(
        subject_id="patient999", edv_ml=210.0, esv_ml=150.0, sv_ml=60.0, lvef_pct=28.6,
        lv_mass_g=180.0, rv_edv_ml=140.0, rv_esv_ml=90.0, rv_ef_pct=35.7,
        lvef_category="reduced", source="groundtruth",
    )


def _report(**kw) -> Report:
    sentence = "Severely reduced LV systolic function with LVEF 28.6%, below the 40% threshold."
    base = dict(
        subject_id="patient999",
        impression=sentence,
        findings="LV EDV 210.0 mL and ESV 150.0 mL give a stroke volume of 60.0 mL and an LVEF "
        "of 28.6%. LV mass is 180.0 g.",
        lvef_category="reduced",
        citations=[Citation(chunk_id="a1b2c3", source=CHUNK.source, section=CHUNK.section,
                            page=CHUNK.page, supports=sentence)],
    )
    return Report(**(base | kw))


def test_clean_report_is_perfect(m: Measurements) -> None:
    f = check(_report(), m, INDEX)
    assert f.numeric_fidelity == 1.0 and f.citation_fidelity == 1.0
    assert not f.unsupported_numbers and not f.dangling_citations
    assert f.n_numbers >= 6  # it did scan the numbers


def test_corrupted_number_is_caught(m: Measurements) -> None:
    bad = _report(findings=_report().findings.replace("210.0 mL", "275.0 mL"))
    f = check(bad, m, INDEX)
    assert f.numeric_fidelity < 1.0 and 275.0 in f.unsupported_numbers
    assert f.citation_fidelity == 1.0


def test_invented_chunk_id_is_caught(m: Measurements) -> None:
    bad = _report(citations=[_report().citations[0].model_copy(update={"chunk_id": "deadbeef"})])
    f = check(bad, m, INDEX)
    assert f.citation_fidelity == 0.0 and f.dangling_citations == ["deadbeef"]


def test_threshold_is_licensed_only_by_its_own_sentence(m: Measurements) -> None:
    """The cited sentence may quote 40; the same 40 in an uncited sentence may not."""
    assert check(_report(), m, INDEX).unsupported_numbers == []
    f = check(_report(findings="LVEF 28.6% is below the 40% threshold."), m, INDEX)
    assert f.unsupported_numbers == [40.0]


def test_subject_id_year_and_page_are_not_measurements(m: Measurements) -> None:
    f = check(_report(findings="Subject patient999: per the 2021 ESC guideline (p. 3627, Section "
                               "5.2), LVEF 28.6% is low."), m, INDEX)
    assert f.unsupported_numbers == []


def test_tolerance(m: Measurements) -> None:
    """Rounding 28.6 -> 28.4 is inside tol=0.5; 28.6 -> 26.0 is not."""
    assert check(_report(findings="LVEF 28.4%."), m, INDEX).numeric_fidelity == 1.0
    assert check(_report(findings="LVEF 26.0%."), m, INDEX).numeric_fidelity < 1.0


def test_no_citations_scores_zero(m: Measurements) -> None:
    f = check(_report(citations=[]), m, INDEX)
    assert f.citation_fidelity == 0.0 and f.n_citations == 0


# markers -> citations: the Agent 4 join key
def test_markers_become_citations_with_verbatim_supports() -> None:
    d = ReportDraft(
        findings="The LV is dilated. The LVEF is 28.6%, reduced [P1].",
        impression="Reduced LV systolic function. [P1]",
        lvef_category="reduced",
        recommended_actions=["Guideline-directed medical therapy is indicated [P1]."],
    )
    r = resolve(d, "patient999", LABELS)
    assert "[P1]" not in r.findings + r.impression + " ".join(r.recommended_actions)
    assert [c.supports for c in r.citations] == [
        "The LVEF is 28.6%, reduced.", "Reduced LV systolic function.",
        "Guideline-directed medical therapy is indicated."]
    assert all(c.chunk_id == "a1b2c3" and c.page == 3627 and c.class_of_recommendation == "I"
               for c in r.citations)
    assert all(c.supports in f"{r.findings}\n{r.impression}\n{r.recommended_actions[0]}" for c in r.citations)


def test_an_unknown_label_stays_a_dangling_citation() -> None:
    r = resolve(ReportDraft(findings="LVEF 28.6% [P4].", impression="x.", lvef_category="reduced"),
                "p", LABELS)
    assert [c.chunk_id for c in r.citations] == ["P4"]


@pytest.mark.parametrize("text,expected", [
    ("A [P1]. B. [P2] C", [("A.", ["P1"]), ("B.", ["P2"]), ("C", [])]),
    ("A [P1, P2]; B [P3][P4].", [("A;", ["P1", "P2"]), ("B.", ["P3", "P4"])]),
    ("1. First item.\n2. Second item [P1].", [("First item.", []), ("Second item.", ["P1"])]),
    ("LVEF 28.6% is reduced.", [("LVEF 28.6% is reduced.", [])]),
])
def test_sentences_attach_markers_to_the_sentence_before(text, expected):
    assert sentences(text) == expected


def test_strip_markers_keeps_line_breaks():
    assert strip_markers("A [P1].\nB.") == "A.\nB."


# found on the real vertical_slice run: template reports scored as unsupported
def _template_like(sid: str, findings: str, **meas) -> tuple[Report, Measurements]:
    base = dict(subject_id=sid, edv_ml=141.8, esv_ml=61.5, sv_ml=80.3, lvef_pct=56.6,
                lv_mass_g=115.8, rv_edv_ml=176.0, rv_esv_ml=95.9, rv_ef_pct=45.5,
                lvef_category="preserved")
    mm = Measurements(**(base | meas))
    return Report(subject_id=sid, impression="Preserved.", findings=findings), mm


def test_a_numeric_subject_id_is_not_cut_out_of_a_measurement():
    """M&Ms-2 ids are bare numbers: subject 115 must not be scrubbed out of mass "115.8 g"."""
    r, mm = _template_like("115", "Left ventricular myocardial mass 115.8 g.")
    assert check(r, mm, {}).unsupported_numbers == []
    r, mm = _template_like("293", "Right ventricle: EDV 293.5 mL.", rv_edv_ml=293.5)
    assert check(r, mm, {}).unsupported_numbers == []


def test_a_standalone_subject_id_is_still_not_a_measurement():
    r, mm = _template_like("115", "Subject 115 has a mass of 115.8 g. Report for 115.")
    f = check(r, mm, {})
    assert f.unsupported_numbers == [] and f.n_numbers == 1


def test_a_negative_measurement_keeps_its_sign():
    r, mm = _template_like("x", "RV ejection fraction -3.0%, which is reduced.", rv_ef_pct=-3.0)
    assert check(r, mm, {}).unsupported_numbers == []
    r, mm = _template_like("x", "RV ejection fraction −3.0%.", rv_ef_pct=-3.0)  # unicode minus
    assert check(r, mm, {}).unsupported_numbers == []
    r, mm = _template_like("x", "LVEF 56.6%, above the 41-49 band.")
    assert sorted(check(r, mm, {}).unsupported_numbers) == [41.0, 49.0]


# the prompt
def test_measurements_reach_the_prompt_at_one_decimal():
    """Models copy raw floats such as '23.653337739590217' verbatim from the prompt."""
    _, mm = _template_like("x", "", lvef_pct=23.653337739590217, edv_ml=295.5078125)
    block = _fmt_measurements(mm)
    assert "23.7 %" in block and "295.5 mL" in block and "23.653" not in block


def test_the_prompts_contain_no_copyable_numbers_or_ids():
    """Models copy cut-points, example numbers and example chunk_ids from the prompt, so the prompts
    print rule numbers only."""
    for text in (SYSTEM, SYSTEM_NO_PASSAGES):
        assert re.findall(r"\d+(?:\.\d+)?", text) == [str(i) for i in range(1, 6)], text
        assert not re.search(r"[0-9a-f]{6,}", text)
    assert "HFrEF" not in SYSTEM and "HFpEF" not in SYSTEM


def test_the_user_prompt_puts_passages_first_and_the_task_last(m: Measurements) -> None:
    u = user_prompt(m.model_copy(update={"descriptors": {"lv_size": "dilated"}}), LABELS)
    assert u.index("<passages>") < u.index("<measurements") < u.index("Write the report")
    assert '<passage label="P1"' in u and "dilated, above the reference range" in u
    assert "<passages>" not in user_prompt(m, {})


# citation support: joint partial credit and MedCite-style individual support
def test_attribution_scores_recall_per_sentence_and_precision_per_citation():
    from cmr import attribution

    other = CHUNK.model_copy(update={"chunk_id": "zz9", "text": "Exercise ECG testing is recommended."})
    index = {CHUNK.chunk_id: CHUNK, other.chunk_id: other}

    class Judge:  # the passage about LVEF supports; the exercise-ECG one does not
        def complete_json(self, system, user, schema):
            ok = "Reduced LVEF" in user
            return schema(support="full" if ok else "none")

    report = {"subject_id": "s", "citations": [
        {"chunk_id": "a1b2c3", "supports": "LVEF 28.6% is reduced."},
        {"chunk_id": "zz9", "supports": "LVEF 28.6% is reduced."},
        {"chunk_id": "zz9", "supports": "Preserved function."},
        {"chunk_id": "nope", "supports": "x"},  # dangling: invariant 1's business, not judged
    ]}
    rows = attribution.judge_report(report, index, Judge())
    assert [(r["chunk_id"], r["alone"], r["joint"]) for r in rows] == [
        ("a1b2c3", "full", "full"), ("zz9", "none", "full"), ("zz9", "none", "none")]
    s = attribution.summary(rows)
    assert (s["n_sentences"], s["citation_recall"], s["citation_precision"]) == (2, 0.5, 1 / 3)


def test_units_and_names_with_digits_are_not_numbers():
    """Without this, the 2 in 'mL/m2' counts as an unsupported number."""
    r, mm = _template_like("x", "EDV 141.8 mL (74.6 mL/m2), mass 115.8 g (60.9 g/m2); no T1 mapping, "
                                "SGLT2 or HbA1c data.", edv_ml_m2=74.6, lv_mass_g_m2=60.9)
    f = check(r, mm, {})
    assert f.unsupported_numbers == [] and f.n_numbers == 4
