"""Baseline: fixed-template report from the measurements, with no LLM, retrieval or model.

Its numeric_fidelity is 1.0 by construction. It cites nothing, so report citation_fidelity as N/A,
not 1.0. It cannot weigh borderline cases or conflicting guidance, and its next steps are a lookup
table. ACDC and M&Ms ship no free-text reports, so these are also the BERTScore reference corpus.
"""

from __future__ import annotations

import logging

from cmr.config import Config
from cmr.types import Measurements, Report

log = logging.getLogger("baselines.template_report")

_SIZE = {"dilated": "dilated", "normal": "normal in size"}
_WALL = {"normal": "below the hypertrophic cardiomyopathy threshold",
         "at or above the hypertrophic cardiomyopathy threshold": "at or above the hypertrophic cardiomyopathy threshold"}

# Next steps keyed by LV systolic function, deliberately shallow.
_ACTIONS = {
    "severely reduced": ["Correlate with the clinical assessment for heart failure.",
                         "Late gadolinium enhancement imaging may help establish the aetiology."],
    "reduced": ["Correlate with the clinical assessment for heart failure.",
                "Late gadolinium enhancement imaging may help establish the aetiology."],
    "mildly reduced": ["Correlate with the clinical assessment; repeat imaging may confirm the category."],
    "preserved": [],
}


def _fmt(m: Measurements) -> str:
    """The findings paragraph: every number is a field of `m`, every grade an Agent 2 descriptor."""
    d = m.descriptors
    ix = m.bsa_m2 is not None

    def idx(v: float | None, unit: str) -> str:
        return f" ({v:.1f} {unit}/m2)" if ix and v is not None else ""

    lv = (f"Left ventricle: {_SIZE.get(d.get('lv_size', 'normal'))}, end-diastolic volume {m.edv_ml:.1f} mL"
          f"{idx(m.edv_ml_m2, 'mL')}, end-systolic volume {m.esv_ml:.1f} mL{idx(m.esv_ml_m2, 'mL')}, "
          f"stroke volume {m.sv_ml:.1f} mL; ejection fraction {m.lvef_pct:.1f}%, "
          f"{d.get('lv_function', m.lvef_category)} systolic function. "
          f"Myocardial mass {m.lv_mass_g:.1f} g{idx(m.lv_mass_g_m2, 'g')}, {d.get('lv_mass', 'normal')}.")
    if m.max_wall_mm is not None:
        lv += f" Maximal wall thickness {m.max_wall_mm:.1f} mm, {_WALL[d.get('lv_wall', 'normal')]}."
    rv = (f" Right ventricle: {_SIZE.get(d.get('rv_size', 'normal'))}, end-diastolic volume "
          f"{m.rv_edv_ml:.1f} mL{idx(m.rv_edv_ml_m2, 'mL')}, end-systolic volume {m.rv_esv_ml:.1f} mL; "
          f"ejection fraction {m.rv_ef_pct:.1f}%, {d.get('rv_function', 'normal')} function.")
    boundary = (" The LVEF lies close to a category cut-point; the category should be treated as provisional."
                if m.near_boundary else "")
    provenance = (f" Measured from {'the expert' if m.source == 'groundtruth' else 'an automated'} "
                  f"segmentation; reference: {m.reference}.")
    return lv + rv + boundary + provenance


def template_report(m: Measurements, cfg: Config) -> Report:
    fn = m.descriptors.get("lv_function", m.lvef_category)
    abnormal = [w for w, on in (("dilated left ventricle", m.descriptors.get("lv_size") == "dilated"),
                                ("increased left ventricular mass", m.descriptors.get("lv_mass") == "increased"),
                                ("dilated right ventricle", m.descriptors.get("rv_size") == "dilated"),
                                ("reduced right ventricular function", m.descriptors.get("rv_function") == "reduced"))
                if on]
    impression = (f"{fn.capitalize()} left ventricular systolic function (LVEF {m.lvef_pct:.1f}%)"
                  + (f", with {', '.join(abnormal)}" if abnormal else "") + ".")
    return Report(
        subject_id=m.subject_id,
        findings=_fmt(m),
        impression=impression,
        lvef_category=m.lvef_category,
        citations=[],  # no retriever; see the module docstring
        recommended_actions=list(_ACTIONS[fn]),
        conflicts=[],  # a template cannot detect conflicts
    )
