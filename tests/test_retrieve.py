"""Retrieval and corpus tests.

The slow ones load MedCPT and the real corpus, and are skipped unless the corpus has been built
(`scripts/fetch_guidelines.py` then `python -m cmr.corpus`).

On Apple silicon `config.device()` resolves to "mps", and torch 2.13 aborts on `.to("mps")`, so run
the slow tests with CMR_DEVICE=cpu.
"""

from __future__ import annotations

import pytest

from cmr import config
from cmr.corpus import _is_heading, extract_cor_loe
from cmr.retrieve import (
    Retriever,
    build_queries,
    detect_conflicts,
    detect_conflicts_v2,
    format_conflict,
)
from cmr.types import Chunk, Measurements


@pytest.fixture(scope="module")
def cfg():
    return config.load()


def _chunk(text: str, **kw) -> Chunk:
    base = dict(
        chunk_id="x", text=text, source="s", source_id="esc_hf_2021", section="Recommendations", page=1
    )
    return Chunk(**{**base, **kw})


# CoR / LoE extraction


def test_esc_class_and_level():
    text = "An ACE-I is recommended for patients with HFrEF to reduce the risk of death. IA"
    assert extract_cor_loe(text, "esc") == ("I", "A")


def test_acc_aha_is_normalised_onto_the_esc_scale():
    # COR 2a -> IIa, LOE B-NR -> B, so ESC and ACC/AHA passages can be compared by detect_conflicts.
    text = "2a B-NR 1. In patients with HFrEF, intravenous iron replacement is reasonable."
    assert extract_cor_loe(text, "acc_aha") == ("IIa", "B")


def test_prose_is_not_tagged():
    # "IA" appears, but this is not a recommendation. Tagging it would inflate coverage.
    assert extract_cor_loe("Figure 3 shows the trajectory of LVEF over time.", "esc") == (None, None)


def test_reference_values_document_carries_no_recommendations():
    assert extract_cor_loe("LV ejection fraction is recommended. IA", "none") == (None, None)


# query construction


def _m(**descriptors) -> Measurements:
    return Measurements(subject_id="x", edv_ml=250, esv_ml=190, sv_ml=60, lvef_pct=24.0, lv_mass_g=150,
                        rv_edv_ml=150, rv_esv_ml=80, rv_ef_pct=46.7, lvef_category="reduced",
                        descriptors=descriptors)


def test_build_queries_asks_one_question_per_finding():
    """One query from the HF category alone gave only 19 distinct passage sets for 819 subjects."""
    normal = build_queries(_m(lv_size="normal", lv_mass="normal", rv_size="normal", rv_function="normal"))
    dcm = build_queries(_m(lv_size="dilated", lv_mass="normal", rv_size="normal", rv_function="reduced",
                           lv_function="severely reduced"))
    assert len(dcm) == len(normal) + 3  # DCM, severe, RV reference table
    assert "dilated cardiomyopathy" in dcm[0] and "severely reduced" in dcm[1]
    # RV is looked up only in the reference table (an RV finding query fetches unrelated surgical
    # recommendations), and LV mass only in the LV table every study gets.
    assert [q for q in dcm if "right ventricular" in q] == [dcm[-1]] and "normal range" in dcm[-1]
    assert build_queries(_m(lv_mass="increased")) == normal
    assert any("normal range" in q for q in normal) and any("definition of heart failure" in q for q in normal)
    assert not any(ch.isdigit() for q in dcm for ch in q)  # numbers match nothing in guideline prose


def test_retrieve_many_interleaves_and_deduplicates():
    """Round-robin: every finding gets its first passage before any finding gets a second."""
    r = Retriever.__new__(Retriever)
    r.k, r.per_query, r.mode = 4, 2, "hybrid"
    hits = {"a": [_chunk("1", chunk_id="A1"), _chunk("2", chunk_id="A2")],
            "b": [_chunk("1", chunk_id="A1"), _chunk("3", chunk_id="B2")],
            "c": [_chunk("4", chunk_id="C1"), _chunk("5", chunk_id="C2")]}
    r.retrieve = lambda q, k=None: hits[q][:k]
    assert [c.chunk_id for c in r.retrieve_many(["a", "b", "c"])] == ["A1", "C1", "A2", "B2"]
    r.k = 1  # more queries than k: one slot per query, so every top passage is in (b shares A1)
    assert [c.chunk_id for c in r.retrieve_many(["a", "b", "c"])] == ["A1", "C1", "A2"]


@pytest.mark.parametrize("line,last,ok", [
    ("3.2 Terminology", 3, True),
    ("4 Chronic heart failure", 3, True),
    ("2 LVEF ≤40% LVEF 41 49% LVEF ≥50%", 3, False),          # ESC 2021 HF Table 3, row 2
    ("3 Objective evidence of cardiac structural", 3, False),  # row 3: a bare 3 inside section 3
    ("32 The prevalence increases with age: from", 3, False),  # a reference number at line start
    ("4 Chronic heart failure ........ 3618", 0, False),       # a table-of-contents line
])
def test_table_rows_are_not_headings(line, last, ok):
    assert (_is_heading(line, last) is not None) is ok


# conflict detection


def test_conflict_is_detected_and_resolved_by_recency():
    a = _chunk("In HFrEF, LVEF <=40% defines reduced ejection fraction.",
               source_id="esc_hf_2021", source="2021 ESC HF", page=1,
               section="Recommendations for definition of heart failure",
               class_of_recommendation="I", level_of_evidence="A")
    b = _chunk("In HFrEF, LVEF <=45% defines reduced ejection fraction.",
               source_id="aha_hf_2022", source="2022 AHA HF", page=2,
               section="Recommendations for definition of heart failure",
               class_of_recommendation="I", level_of_evidence="B")
    out = detect_conflicts([a, b])
    assert len(out) == 1
    # both sides are always named
    assert "40%" in out[0] and "45%" in out[0]
    assert "2021 ESC HF" in out[0] and "2022 AHA HF" in out[0]
    assert "recency" in out[0]


def test_different_clinical_questions_are_not_a_conflict():
    # <=35% for an ICD and <=40% for HFrEF are different questions, not a contradiction.
    icd = _chunk("An ICD is recommended when LVEF <=35%.", source_id="esc_hf_2021",
                 section="Recommendations for implantable cardioverter defibrillator")
    hf = _chunk("HFrEF is defined by LVEF <=40%.", source_id="aha_hf_2022",
                section="Recommendations for classification of heart failure")
    assert detect_conflicts([icd, hf]) == []


def test_same_document_quoting_two_numbers_is_not_a_conflict():
    a = _chunk("LVEF <=40% is HFrEF.", source_id="esc_hf_2021", section="Recommendations for HF")
    b = _chunk("LVEF <=35% indicates an ICD.", source_id="esc_hf_2021", section="Recommendations for HF")
    assert detect_conflicts([a, b]) == []


# conflict detection v2: texts copied from the frozen corpus

_ESC_NICM = _chunk("An ICD should be considered to reduce the risk of sudden death and all-cause mortality in "
                   "patients with symptomatic HF (NYHA class II III) of a non-ischaemic aetiology, and an LVEF "
                   "≤35% despite ≥3 months of OMT.161,166,167", chunk_id="e", source="2021 ESC HF",
                   class_of_recommendation="IIa", cor_scheme="ESC")
_AHA_ICD = _chunk("1. In patients with nonischemic DCM or ischemic heart disease at least 40 days post-MI with "
                  "LVEF ≤35% and NYHA class II or III symptoms on chronic GDMT, ICD therapy is recommended for "
                  "primary prevention of SCD to reduce total mortality.", chunk_id="a", source="2022 AHA HF",
                  source_id="aha_hf_2022", class_of_recommendation="I", cor_scheme="ACC_AHA")


def test_v2_flags_a_class_disagreement_at_a_shared_cut_point():
    """v1 misses this: same LVEF <=35%, ESC IIa vs AHA/ACC/HFSA 1, different section headings."""
    assert detect_conflicts([_ESC_NICM, _AHA_ICD]) == []
    (d,) = detect_conflicts_v2([_ESC_NICM, _AHA_ICD])
    assert d["kind"] == "class of recommendation" and d["on"] == "LVEF below 35"
    assert [x["class"] for x in d["sides"]] == ["IIa", "I"]  # both sides, attributed
    assert d["resolution"].startswith("not resolved")  # across societies no side ever wins
    line = format_conflict(d)
    assert "2021 ESC HF" in line and "2022 AHA HF" in line and "non-ischaemic" in line


def test_scope_management_states_the_value_and_leaves_the_decision():
    (d,) = detect_conflicts_v2([_ESC_NICM, _AHA_ICD])
    assert d["scope"] == "management"
    line = format_conflict(d, _m(lvef_category="reduced"))  # LVEF 24.0%
    assert "Scope management" in line and "treating clinician" in line
    assert "LVEF 24.0%" in line and line.count("below 35%: meets") == 2


def test_scope_measured_states_the_value_against_both_criteria():
    # synthetic texts (no such pair in the corpus): a pure LVEF cut-point disagreement
    esc = _chunk("HFrEF is defined by an LVEF ≤40% in this guideline.", chunk_id="e", cor_scheme="ESC")
    aha = _chunk("HFrEF (HF with reduced EF) • LVEF ≤35%", chunk_id="a", source_id="aha_hf_2022",
                 cor_scheme="ACC_AHA")
    (d,) = detect_conflicts_v2([esc, aha])
    assert d["scope"] == "measured" and d["metrics"] == ["LVEF"]
    m = _m().model_copy(update={"lvef_pct": 38.0})
    line = format_conflict(d, m)
    assert "ESC criterion below 40%: meets" in line and "ACC/AHA criterion below 35%: does not meet" in line


def test_scope_needs_other_data_names_what_is_missing():
    esc = _chunk("CRT should be considered for symptomatic patients with HF in SR with a QRS duration of 130 149 "
                 "ms and LBBB QRS morphology and with LVEF ≤35% despite OMT.211,220", chunk_id="e",
                 class_of_recommendation="IIa", cor_scheme="ESC")
    aha = _chunk("10. For patients who have LVEF ≤35%, sinus rhythm, LBBB with a QRS duration of 120 to 149 ms, "
                 "and NYHA class II, III, or ambulatory IV symptoms on GDMT, CRT can be useful.", chunk_id="a",
                 source_id="aha_hf_2022", class_of_recommendation="IIa", cor_scheme="ACC_AHA")
    (d,) = detect_conflicts_v2([esc, aha])
    assert d["scope"] == "needs_other_data" and "QRS duration/morphology (ECG)" in d["missing"]
    assert "does not have" in format_conflict(d)


def test_v2_does_not_compare_different_qrs_strata_or_different_devices():
    esc150 = _chunk("CRT is recommended for symptomatic patients with HF in SR with a QRS duration ≥150 ms and LBBB "
                    "QRS morphology and with LVEF ≤35% despite OMT.205 215", chunk_id="e",
                    class_of_recommendation="I", cor_scheme="ESC")
    aha120 = _chunk("10. For patients who have LVEF ≤35%, sinus rhythm, LBBB with a QRS duration of 120 to 149 ms, "
                    "and NYHA class II, III, or ambulatory IV symptoms on GDMT, CRT can be useful.", chunk_id="a",
                    source_id="aha_hf_2022", class_of_recommendation="IIa", cor_scheme="ACC_AHA")
    assert detect_conflicts_v2([esc150, aha120]) == []  # QRS >=150 vs 120-149: two strata, not one question
    upgrade = _chunk("Patients with an LVEF ≤35% who have received a conventional pacemaker or an ICD and "
                     "subsequently develop worsening HF should be considered for upgrade to CRT.", chunk_id="u",
                     class_of_recommendation="IIa", cor_scheme="ESC")
    assert detect_conflicts_v2([upgrade, _AHA_ICD]) == []  # ICD+CRT upgrade is not an ICD indication


def test_recency_resolves_only_within_one_society():
    newer = _AHA_ICD.model_copy(update={"source_id": "esc_va_scd_2022", "source": "2022 ESC VA"})
    assert detect_conflicts_v2([_ESC_NICM, newer]) == []  # within-society comparison is off by default
    (d,) = detect_conflicts_v2([_ESC_NICM, newer], within_society=True)
    assert d["resolution"].startswith("superseded within ESC: 2022 ESC VA (2022)")


def test_v2_flags_a_qrs_range_disagreement():
    esc = _chunk("CRT should be considered for symptomatic patients with HF in SR with a QRS duration of 130 149 "
                 "ms and LBBB QRS morphology and with LVEF ≤35% despite OMT.211,220", chunk_id="e",
                 class_of_recommendation="IIa", cor_scheme="ESC")
    aha = _chunk("10. For patients who have LVEF ≤35%, sinus rhythm, LBBB with a QRS duration of 120 to 149 ms, "
                 "and NYHA class II, III, or ambulatory IV symptoms on GDMT, CRT can be useful.", chunk_id="a",
                 source_id="aha_hf_2022", class_of_recommendation="IIa", cor_scheme="ACC_AHA")
    (d,) = detect_conflicts_v2([esc, aha])
    assert d["kind"] == "cut-point" and d["on"] == "QRS range"


def test_v2_stays_silent_on_agreement_other_questions_and_one_society():
    same = _AHA_ICD.model_copy(update={"text": _AHA_ICD.text, "class_of_recommendation": "IIa"})
    assert detect_conflicts_v2([_ESC_NICM, same]) == []  # same cut-point, same class
    nyha1 = _chunk("3. In patients at least 40 days post-MI with LVEF ≤30% and NYHA class I symptoms while "
                   "receiving GDMT, ICD therapy is recommended.", chunk_id="b", source_id="aha_hf_2022",
                   class_of_recommendation="I", cor_scheme="ACC_AHA")
    assert detect_conflicts_v2([_ESC_NICM, nyha1]) == []  # NYHA I is another question
    esc_too = _AHA_ICD.model_copy(update={"source_id": "esc_va_scd_2022"})
    assert detect_conflicts_v2([_ESC_NICM, esc_too]) == []  # within one society: not compared


def test_attach_conflicts_is_off_by_default_and_deterministic_when_on(cfg):
    from cmr.report import attach_conflicts
    from cmr.types import Report

    rep = Report(subject_id="x", conflicts=["model's own entry"])
    assert cfg.get_path("conflicts.detect") is None  # absent from default.yaml: config_ids unchanged
    assert attach_conflicts(rep, [_ESC_NICM, _AHA_ICD], cfg) is rep
    on = config.Config({**cfg, "conflicts": {"detect": True}})
    a = attach_conflicts(rep, [_ESC_NICM, _AHA_ICD], on)
    assert a.conflicts[0] == "model's own entry" and len(a.conflicts) == 2
    assert "2021 ESC HF" in a.conflicts[1] and "2022 AHA HF" in a.conflicts[1]
    assert attach_conflicts(rep, [_ESC_NICM, _AHA_ICD], on).conflicts == a.conflicts
    assert rep.conflicts == ["model's own entry"]  # the input report is not mutated


# acceptance test


@pytest.mark.slow
def test_hfref_threshold_query_retrieves_the_40_percent_cutpoint(cfg):
    """Asking for the HFrEF cut-point returns a passage that states 40."""
    from cmr.corpus import load_chunks
    from cmr.retrieve import Retriever

    if not load_chunks(cfg):
        pytest.skip("corpus not built — run scripts/fetch_guidelines.py, then python -m cmr.corpus")

    r = Retriever(cfg)
    top = r.retrieve("LVEF threshold for HFrEF heart failure with reduced ejection fraction", k=3)

    assert top, "retriever returned nothing"
    assert any("40" in c.text for c in top), (
        "no top-3 passage states the 40% cut-point:\n"
        + "\n".join(f"  {c.source} p{c.page}: {c.text[:100]}" for c in top)
    )


@pytest.mark.slow
def test_every_retrieved_chunk_resolves_against_the_index(cfg):
    """Every retrieved chunk_id must resolve in the index."""
    from cmr.retrieve import Retriever

    r = Retriever(cfg)
    for c in r.retrieve("cardiac magnetic resonance in dilated cardiomyopathy", k=5):
        assert r.index[c.chunk_id].text == c.text


def test_format_conflict_marks_a_cut_quote():
    side = {"society": "ESC", "source": "S", "page": 1, "class": None, "cuts": [], "statement": "word " * 80}
    d = {"kind": "cut-point", "topic": "t", "on": "o", "sides": [side, dict(side, statement="short")],
         "scope": "management", "missing": [], "also_missing": [], "resolution": "retained"}
    line = format_conflict(d)
    assert "word …\"" in line and "\"short\"" in line
