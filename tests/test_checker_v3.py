"""Checker v3 (`guardrails.version: 3`): the three faults found in the saved drafts. Each test also
pins what version 1, which scored the runs, does with the same draft."""

from __future__ import annotations

import pytest

from cmr.guardrails import kind, recommends_treatment, violations
from cmr.types import Chunk, Measurements, ReportDraft

NORMAL = Measurements(
    subject_id="n1", edv_ml=140.0, esv_ml=55.0, sv_ml=85.0, lvef_pct=60.7, lv_mass_g=110.0,
    rv_edv_ml=150.0, rv_esv_ml=65.0, rv_ef_pct=56.7, lvef_category="preserved", max_wall_mm=11.2,
    descriptors={"lv_function": "preserved", "lv_size": "normal", "lv_mass": "normal",
                 "rv_size": "normal", "rv_function": "normal", "lv_wall": "normal"})
LABELS = {"P1": Chunk(chunk_id="c1", text="LVEDV: Men LL-UL 81-204; Women LL-UL 68-158.", source="SCMR reference",
                      source_id="scmr_2025", section="3", page=1)}


def kinds(findings: str, version: int, actions: tuple[str, ...] = ()) -> set[str]:
    draft = ReportDraft(findings=findings, impression="Normal left ventricular size and preserved systolic function.",
                        lvef_category="preserved", recommended_actions=list(actions))
    return {kind(v) for v in violations(draft, NORMAL, LABELS, version=version)}


@pytest.mark.parametrize("text", ["[81-204 mL] [P1]", "[no citation needed]", "[within the reference range]"])
def test_text_in_brackets_is_not_a_citation(text):
    s = f"The LV end-diastolic volume is 140.0 mL {text}."
    assert "citation" in kinds(s, 1) and kinds(s, 3) == set()


@pytest.mark.parametrize("label", ["[P9]", "[X9Y9Z9]", "[ESC 2021]", "[P1, P9]"])
def test_an_invented_label_is_still_flagged(label):
    assert "citation" in kinds(f"The LV end-diastolic volume is 140.0 mL {label}.", 3)


def test_a_number_in_brackets_still_needs_a_source():
    assert "number" in kinds("The LV end-diastolic volume is 140.0 mL [81-333 mL] [P1].", 3)


def test_a_quoted_number_may_end_the_sentence_of_the_passage():
    s = "The LV end-diastolic volume is 140.0 mL (women 68 to 158 mL) [P1]."
    assert kinds(s, 1) == {"number"} and kinds(s, 3) == set()
    assert "number" in kinds("The LV end-diastolic volume is 140.0 mL (women 68 to 15 mL) [P1].", 3)
    assert "number" in kinds("The LV end-diastolic volume is 140.0 mL (women 68 to 158 mL).", 3)  # not cited


@pytest.mark.parametrize("action", [
    "Identification of the aetiology is mandatory as the specific pathology can determine subsequent treatment.",
    "Further evaluation is recommended to determine underlying causes and appropriate management strategies.",
    "Assess for signs of advanced heart failure to determine eligibility for advanced therapies",
    "Consider an echocardiographic follow-up to monitor response to therapy"])
def test_an_evaluation_may_name_treatment_as_its_purpose(action):
    assert recommends_treatment(action) and not recommends_treatment(action, version=3)


@pytest.mark.parametrize("action", [
    "Start guideline-directed treatment.",
    "Consideration of heart failure management strategies appropriate for HFrEF",
    "Assess for heart failure and consider appropriate management strategies",
    "Assess renal function and start treatment.",
    "Further evaluation and treatment is recommended.",
    "Identify the cause, then refer for therapy.",
    "Assess eligibility for an implantable cardioverter defibrillator.",
    "Further evaluation for beta-blocker therapy.",
    "Evaluate for surgical repair of the valve."])
def test_a_treatment_recommendation_is_still_flagged(action):
    assert recommends_treatment(action, version=3)
