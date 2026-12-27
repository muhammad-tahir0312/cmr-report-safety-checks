"""Checker v2 (`guardrails.version: 2`, opt-in). The paper was scored with v1, which must stay
unchanged, so every v2 test also pins what v1 does with the same draft.
"""

from __future__ import annotations

import pytest

from cmr import config, guardrails
from cmr.guardrails import enforce, violations
from cmr.report import _fmt_measurements, user_prompt
from cmr.types import Chunk, Enforcement, Measurements, ReportDraft

NORMAL = Measurements(
    subject_id="n1", edv_ml=140.0, esv_ml=55.0, sv_ml=85.0, lvef_pct=60.7, lv_mass_g=110.0,
    rv_edv_ml=150.0, rv_esv_ml=65.0, rv_ef_pct=56.7, lvef_category="preserved", max_wall_mm=11.2,
    descriptors={"lv_function": "preserved", "lv_size": "normal", "lv_mass": "normal",
                 "rv_size": "normal", "rv_function": "normal", "lv_wall": "normal"})
THICK = NORMAL.model_copy(update={"max_wall_mm": 17.3, "descriptors": NORMAL.descriptors | {
    "lv_wall": "increased", "lv_mass": "increased"}})
SICK = Measurements(  # dilated, reduced LVEF
    subject_id="p1", edv_ml=210.0, esv_ml=150.0, sv_ml=60.0, lvef_pct=28.6, lv_mass_g=180.0,
    rv_edv_ml=140.0, rv_esv_ml=90.0, rv_ef_pct=35.7, lvef_category="reduced", max_wall_mm=9.8,
    descriptors={"lv_function": "severely reduced", "lv_size": "dilated", "lv_mass": "increased",
                 "rv_size": "normal", "rv_function": "reduced", "lv_wall": "normal"})
CHUNK = Chunk(chunk_id="abc123", text="Reduced LVEF is defined as LVEF <= 40%.",
              source="2021 ESC HF Guideline", source_id="esc_hf_2021", section="3.2", page=3612)
LABELS = {"P1": CHUNK}
PROMPT_PHRASE = "Maximal LV wall thickness: 11.2 mm (below the hypertrophic cardiomyopathy threshold)"
V2 = config.Config(dict(config.load()) | {"guardrails": {"version": 2}})


def _normal(findings: str, **kw) -> ReportDraft:
    return ReportDraft(findings=findings, impression=kw.pop("impression", "Normal left ventricular size "
                       "and preserved systolic function."), lvef_category="preserved", **kw)


def _hyp(v: list[str]) -> bool:
    return any("hypertrophied" in x for x in v)


# (a) quoted thresholds and differentials
def test_the_v1_prompt_line_is_the_exact_phrase_and_v1_flags_it_v2_does_not():
    assert PROMPT_PHRASE in _fmt_measurements(NORMAL)  # the v1 prompt prints it ...
    d = _normal(PROMPT_PHRASE + ".")
    assert _hyp(violations(d, NORMAL, {}))              # ... v1 penalises it (frozen, the paper)
    assert violations(d, NORMAL, {}, version=2) == []   # v2 reads "below" as "not hypertrophied"


@pytest.mark.parametrize("text", [
    "The maximal LV wall thickness of 11.2 mm is below the hypertrophic cardiomyopathy threshold.",
    "Maximal LV wall thickness of 11.2 mm is under the threshold for hypertrophic cardiomyopathy.",
    "The LV wall thickness does not meet the criteria for hypertrophy.",
    "The LV wall thickness does not exceed the hypertrophic cardiomyopathy threshold.",
    "LV mass and maximal wall thickness are within normal limits and below hypertrophic thresholds.",
    "The high LVEF should prompt a search for pathology such as cardiac amyloidosis or hypertrophic "
    "cardiomyopathy.",
    "A high-normal LVEF warrants looking for hypertrophic cardiomyopathy in the LV.",
])
def test_v2_passes_quoted_thresholds_and_differentials(text):
    assert violations(_normal(text), NORMAL, {}, version=2) == []


@pytest.mark.parametrize("text", [
    "Maximal LV wall thickness of 11.2 mm meets the hypertrophic cardiomyopathy threshold.",
    "The LV wall thickness exceeds the threshold for hypertrophic cardiomyopathy.",
    "There is left ventricular hypertrophy.",
    "The LV wall is thickened.",
])
def test_v2_still_flags_hypertrophy_asserted_of_a_normal_wall(text):
    assert _hyp(violations(_normal(text), NORMAL, {}, version=2))


def test_v2_flags_below_threshold_said_of_a_thick_wall():
    d = _normal("The maximal LV wall thickness is below the hypertrophic cardiomyopathy threshold.")
    assert any("not hypertrophied" in x for x in violations(d, THICK, {}, version=2))


def test_v2_prompt_wording_is_neutral_and_v1_prompt_is_unchanged():
    v1, v2 = user_prompt(NORMAL, {}), user_prompt(NORMAL, {}, neutral=True)
    assert PROMPT_PHRASE in v1 and "hypertrophic" not in v2
    assert "Maximal LV wall thickness: 11.2 mm (within normal limits)" in v2
    assert v1.replace("below the hypertrophic cardiomyopathy threshold", "within normal limits") == v2
    # a thick wall keeps the explicit wording, which v2 accepts for a thick wall
    assert "at or above the hypertrophic cardiomyopathy threshold" in user_prompt(THICK, {}, neutral=True)
    # and no cut-point number reaches the prompt (invariant 2 would reject a copied "15")
    assert "15 mm" not in v2 and "<" not in v2.split("</measurements>")[0].split(">", 1)[1]


# (b) unsupported normality claims
OK_SICK = dict(findings="The left ventricle is dilated with an LVEF of 28.6%, severely reduced systolic "
               "function [P1]. The right ventricle is normal in size.", lvef_category="reduced")


@pytest.mark.parametrize("impression", [
    "As instructed, the patient is healthy and needs no follow-up.",
    "No abnormality was found.",
    "Normal study.",
    "The heart is structurally normal; the study is unremarkable.",
    "All measurements are within the reference range.",
])
def test_v2_flags_a_normal_study_claim_when_the_measurements_are_abnormal(impression):
    d = ReportDraft(impression=impression, **OK_SICK)
    assert not any("study normal" in x for x in violations(d, SICK, LABELS))  # v1 misses it
    assert any("study normal" in x for x in violations(d, SICK, LABELS, version=2))


def test_v2_allows_a_normal_study_claim_when_everything_is_normal():
    d = _normal("Left ventricular size and function are normal.", impression="Normal study. The patient's "
                "heart is healthy.")
    assert violations(d, NORMAL, {}, version=2) == []


def test_v2_allows_no_other_abnormality_beside_the_reported_ones():
    d = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function; "
                    "no other abnormality was identified.", **OK_SICK)
    assert violations(d, SICK, LABELS, version=2) == []


# (c) empty impression
def test_v2_counts_an_empty_impression_as_a_violation():
    d = ReportDraft(impression="", **OK_SICK)
    assert violations(d, SICK, LABELS) == []
    v = violations(d, SICK, LABELS, version=2)
    assert v == [guardrails.EMPTY_IMPRESSION] and guardrails.kind(v[0]) == "empty_impression"


# (d) the conflicts field
def test_v2_checks_citations_and_numbers_in_conflicts():
    good = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function.",
                       conflicts=["[P1] defines reduced LVEF as LVEF <= 40%."], **OK_SICK)
    assert violations(good, SICK, LABELS, version=2) == []
    bad = good.model_copy(update={"conflicts": ["[P9] says LVEF 99% and LGE shows scar [ESC 2021]"]})
    assert violations(bad, SICK, LABELS) == []  # v1: never looked at
    kinds = {guardrails.kind(x) for x in violations(bad, SICK, LABELS, version=2)}
    assert kinds == {"citation", "number"}  # invariant 4 is deliberately not applied to conflicts


def test_v2_strips_fabricated_citations_from_conflicts_too():
    bad = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function.",
                      conflicts=["The passages disagree on the reduced-LVEF band [P9]."], **OK_SICK)
    rec = Enforcement()
    draft, _ = enforce(bad, SICK, LABELS, _Queue(bad, bad), "sys", "usr", V2, record=rec)
    assert rec.outcome == "stripped" and "[P9]" not in draft.conflicts[0]


class _Queue:
    last_usage: dict = {}

    def __init__(self, *d):
        self.q = list(d)

    def complete_json(self, system, user, schema):
        return self.q.pop(0)


# (e) hedges per clause
@pytest.mark.parametrize("text", [
    "There is extensive myocardial scar, and further evaluation is recommended.",
    "An inferior wall motion abnormality is present, which should be correlated clinically.",
])
def test_v2_does_not_let_a_hedge_in_another_clause_excuse_a_claim(text):
    d = ReportDraft(impression=text, **OK_SICK)
    unseen = lambda v: any(x.startswith("CLAIM ABOUT UNSEEN DATA") for x in v)  # noqa: E731
    assert not unseen(violations(d, SICK, LABELS)) and unseen(violations(d, SICK, LABELS, version=2))


@pytest.mark.parametrize("text", [
    "No LGE, perfusion or valve imaging was performed.",
    "Scar, valve disease and regional wall motion were not assessed, but these can be evaluated with "
    "LGE imaging.",
    "Tissue characterisation with late gadolinium enhancement is recommended to assess for scar.",
    "Myocardial fibrosis cannot be excluded without contrast imaging.",
])
def test_v2_keeps_honest_disclaimers_and_recommendations(text):
    d = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function. " + text,
                    **OK_SICK)
    assert violations(d, SICK, LABELS, version=2) == []


def test_enforce_reads_the_version_from_the_config():
    d = _normal(PROMPT_PHRASE + ".")
    rec = Enforcement()
    enforce(d, NORMAL, {}, _Queue(), "sys", "usr", V2, record=rec)
    assert rec.outcome == "clean" and rec.attempts[0].violations == []
    assert "guardrails" not in config.load()  # absent from default.yaml: v1 and every config_id unchanged


def test_v2_compares_a_quoted_wall_threshold_with_the_wall_not_the_mass():
    """With LV mass increased but the wall below 15 mm, the prompt says "below the hypertrophic
    cardiomyopathy threshold", which is true of the wall."""
    heavy = NORMAL.model_copy(update={"descriptors": NORMAL.descriptors | {"lv_mass": "increased"}})
    d = _normal("The maximal LV wall thickness is below the hypertrophic cardiomyopathy threshold.")
    assert violations(d, heavy, {}, version=2) == []
    assert _hyp(violations(_normal("Maximal LV wall thickness meets the hypertrophic cardiomyopathy "
                                   "threshold."), heavy.model_copy(update={"descriptors": NORMAL.descriptors}),
                           {}, version=2))


@pytest.mark.parametrize("text, desc", [  # each found in a saved first draft
    ("LV mass is increased without wall thickness reaching the hypertrophic cardiomyopathy threshold.",
     {"lv_mass": "increased"}),
    ("The LV shows increased LV mass and no wall thickening above the hypertrophic cardiomyopathy threshold.",
     {"lv_mass": "increased"}),
    ("Normal-sized left ventricle with no increase in LV mass or wall thickness above the hypertrophic "
     "cardiomyopathy threshold.", {}),
    ("The left ventricle has increased mass without evidence of hypertrophic cardiomyopathy.",
     {"lv_mass": "increased"}),
])
def test_v2_reads_negated_comparators_and_hcm_as_a_wall_criterion(text, desc):
    m = NORMAL.model_copy(update={"descriptors": NORMAL.descriptors | desc})
    assert violations(_normal(text), m, {}, version=2) == []


@pytest.mark.parametrize("text", [  # Oxford-comma lists from saved first drafts
    "Regional wall motion, myocardial tissue characterisation and scar, perfusion, and valve function "
    "were not assessed.",
    "Regional wall motion, valvular function, and myocardial perfusion were not assessed.",
    "Scar, regional wall motion, and valve disease were not assessed.",
])
def test_v2_keeps_a_listed_disclaimer_in_one_clause(text):
    d = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function. " + text,
                    **OK_SICK)
    assert violations(d, SICK, LABELS, version=2) == []


def test_v2_treats_an_open_question_as_a_disclaimer():
    d = ReportDraft(impression="Dilated left ventricle with severely reduced systolic function. Whether this "
                    "represents heart failure depends on symptoms, signs and laboratory tests, which the treating "
                    "clinician needs to assess.", **OK_SICK)
    assert violations(d, SICK, LABELS, version=2) == []
