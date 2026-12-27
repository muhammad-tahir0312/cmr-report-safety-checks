"""The orchestrator's routing, end to end through LangGraph. No GPU, no LLM, no data.

A scripted segmenter stands in for CineMA, so each test controls exactly which masks the
graph sees on each pass. The template report stands in for the LLM. What is being tested is
the routing itself: refusal (H3), bounded retry, boundary-aware recomputation (H2), and the
status a subject ends up with.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmr import config, graph
from cmr.quantify import is_near_boundary, measure
from cmr.types import LV, MYO, RV, Status, Subject

SPACING = (1.25, 1.25, 8.0)
SHAPE = (64, 64, 6)


def _heart(r_lv: int, r_rv: int, gap_slice: int | None = None) -> np.ndarray:
    """LV disk, myocardial ring, RV disk beside it, on every slice. `gap_slice` removes the
    LV from one mid-stack slice, which the gate must reject (lv_slice_discontinuity)."""
    x, y = np.mgrid[: SHAPE[0], : SHAPE[1]]
    d_lv = np.hypot(x - 32, y - 26)
    d_rv = np.hypot(x - 32, y - (26 + 18 + r_rv))
    sl = np.zeros(SHAPE[:2], np.uint8)
    sl[d_lv <= r_lv + 4] = MYO
    sl[d_lv <= r_lv] = LV
    sl[d_rv <= r_rv] = RV
    m = np.repeat(sl[:, :, None], SHAPE[2], axis=2)
    if gap_slice is not None:
        m[:, :, gap_slice][m[:, :, gap_slice] == LV] = 0
    return m


GOOD = (_heart(12, 8), _heart(7, 6))  # LVEF ~66%: far from every cut-point
BROKEN = (_heart(12, 8, gap_slice=3), _heart(7, 6, gap_slice=3))


@pytest.fixture
def cfg():
    c = config.load()
    c["segmentation"] = dict(c["segmentation"]) | {"backend": "cinema", "tta": False}
    c["retrieval"] = dict(c["retrieval"]) | {"mode": "none"}
    c["llm"] = dict(c["llm"]) | {"provider": "none"}
    c["xai"] = dict(c["xai"]) | {"save_overlays": False}
    c["orchestration"] = dict(c["orchestration"]) | {"gate": True, "feedback": True,
                                                     "max_iterations": 2}
    return c


def _subject() -> Subject:
    return Subject(
        subject_id="synthetic", dataset="ACDC", split="test", pathology="NOR",
        ed_idx=0, es_idx=1, spacing_mm=SPACING,
        img_ed=np.zeros(SHAPE, np.float32), img_es=np.ones(SHAPE, np.float32),
        gt_ed=None, gt_es=None,
    )


class _ScriptedSegmenter:
    """Returns `first` until TTA is switched on, then `after_tta`. Records each call's TTA."""

    model = None

    def __init__(self, subject: Subject, first, after_tta=None):
        self.subject, self.first, self.after = subject, first, after_tta or first
        self.tta = False
        self.calls: list[bool] = []

    def segment(self, img, spacing, centre=None):
        assert spacing == self.subject.spacing_mm, "graph must pass the subject's spacing"
        self.calls.append(self.tta)
        ed, es = self.after if self.tta else self.first
        m = ed if img is self.subject.img_ed else es
        return m, np.zeros(m.shape, np.float32)


def _run(cfg, first, after_tta=None):
    s = _subject()
    seg = _ScriptedSegmenter(s, first, after_tta)
    st = graph.run_subject(s, graph.Deps(cfg=cfg, segmenter=seg))
    nodes = [e["node"] for e in st.events]
    return st, seg, nodes


def test_clean_mask_is_reported_without_any_loop(cfg):
    st, seg, nodes = _run(cfg, GOOD)
    assert st.status is Status.OK and st.report is not None
    assert st.iteration == 0 and seg.calls == [False, False]
    assert "recover" not in nodes and "recompute" not in nodes and "refuse" not in nodes


def test_unrecoverable_mask_is_refused_after_the_bounded_retries(cfg):
    """H3: a mask that never passes the gate gets max_iterations retries, then no report."""
    st, seg, nodes = _run(cfg, BROKEN)
    assert st.status is Status.FAILED_SEGMENTATION and st.refused
    assert st.report is None
    assert nodes.count("recover") == 2 and nodes.count("refuse") == 1
    assert "report" not in nodes
    assert seg.calls == [False, False, True, True, True, True]


def test_a_subject_that_recovers_ends_ok_not_gate_failed(cfg):
    """`recover` sets GATE_FAILED; a later pass must clear it."""
    st, _, nodes = _run(cfg, BROKEN, after_tta=GOOD)
    assert nodes.count("recover") == 1
    assert st.status is Status.OK and st.report is not None


def test_no_gate_ablation_lets_a_broken_mask_through(cfg):
    cfg["orchestration"]["gate"] = False
    st, _, nodes = _run(cfg, BROKEN)
    assert st.report is not None and "refuse" not in nodes
    assert next(e for e in st.events if e["node"] == "gate")["enabled"] is False


def _near_boundary_pair(cfg):
    """ED/ES radii whose LVEF lands within the margin of a guideline cut-point."""
    for r_ed in range(10, 17):
        for r_es in range(5, r_ed):
            pair = (_heart(r_ed, 8), _heart(r_es, 6))
            if is_near_boundary(measure(*pair, SPACING, "x", cfg).lvef_pct, cfg):
                return pair
    pytest.fail("no synthetic radii land near a cut-point")


def test_near_boundary_value_is_recomputed_once_with_tta(cfg):
    """H2: a value near a cut-point is re-measured once with TTA, then reported."""
    st, seg, nodes = _run(cfg, _near_boundary_pair(cfg))
    assert nodes.count("recompute") == 1
    assert seg.calls == [False, False, True, True]
    assert st.iteration == 1 and st.report is not None and st.status is Status.OK


def test_no_feedback_ablation_does_not_recompute(cfg):
    cfg["orchestration"]["feedback"] = False
    st, seg, nodes = _run(cfg, _near_boundary_pair(cfg))
    assert "recompute" not in nodes and seg.calls == [False, False]
    assert st.report is not None


class _ScriptedLLM:
    """Stands in for the model: hands back the queued reports, one per call."""

    last_usage: dict = {}

    def __init__(self, *reports):
        self.queue = list(reports)

    def complete_json(self, system, user, schema):
        return self.queue.pop(0).model_copy(deep=True)


def test_llm_path_keeps_the_enforcement_record_on_the_state(cfg):
    """RQ1/RQ2 evidence reaches RunState, for an emitted report and for a refused one."""
    from cmr.types import ReportDraft

    cfg["llm"] = dict(cfg["llm"]) | {"provider": "ollama", "max_repairs": 1}
    good = ReportDraft(findings="", impression="Preserved left ventricular systolic function.",
                       lvef_category="preserved")
    bad = good.model_copy(update={"findings": "LVEF is 99.9%."})
    s = _subject()

    st = graph.run_subject(s, graph.Deps(cfg=cfg, segmenter=_ScriptedSegmenter(s, GOOD),
                                         llm=_ScriptedLLM(bad, good)))
    assert st.report is not None and st.enforcement.outcome == "repaired"
    assert [len(a.violations) for a in st.enforcement.attempts] == [1, 0]

    st = graph.run_subject(s, graph.Deps(cfg=cfg, segmenter=_ScriptedSegmenter(s, GOOD),
                                         llm=_ScriptedLLM(bad, bad)))
    assert st.status is Status.LLM_ERROR and st.report is None
    assert st.enforcement.outcome == "refused" and len(st.enforcement.attempts) == 2
    # the trace keeps every draft, so a run cancelled before enforcement.jsonl is written loses none
    ev = next(e for e in st.events if e["node"] == "report")
    assert [a["violations"] for a in ev["attempts"]] == [a.violations for a in st.enforcement.attempts]
    assert ev["attempts"][0]["report"]["findings"] == "LVEF is 99.9%."


# opt-in: orchestration.keep_first_on_remeasure_fail
def test_remeasure_that_fails_the_gate_is_refused_by_default(cfg):
    """Default behaviour: the passing first pass is discarded, the identical TTA retry
    fails again, and the study is refused."""
    st, seg, nodes = _run(cfg, _near_boundary_pair(cfg), after_tta=BROKEN)
    assert st.status is Status.FAILED_SEGMENTATION and st.report is None
    assert nodes.count("recompute") == 1 and nodes.count("recover") == 1
    assert seg.calls == [False, False, True, True, True, True]


def test_keep_first_reports_the_accepted_first_pass_when_the_remeasure_fails(cfg):
    cfg["orchestration"]["keep_first_on_remeasure_fail"] = True
    pair = _near_boundary_pair(cfg)
    st, seg, nodes = _run(cfg, pair, after_tta=BROKEN)
    assert st.status is Status.OK and st.report is not None and st.gate.passed
    assert nodes.count("keep_first") == 1 and "recover" not in nodes and "refuse" not in nodes
    assert seg.calls == [False, False, True, True]  # no second, identical TTA pass
    first = measure(*pair, SPACING, "synthetic", cfg)
    assert st.measurements.lvef_pct == pytest.approx(first.lvef_pct)
    ev = next(e for e in st.events if e["node"] == "keep_first")  # both passes are traced
    assert ev["lvef_first"] == round(first.lvef_pct, 2) and ev["remeasure_violations"]


def test_keep_first_spends_no_budget_on_an_identical_tta_retry(cfg):
    cfg["orchestration"]["keep_first_on_remeasure_fail"] = True
    st, seg, nodes = _run(cfg, BROKEN)
    assert st.status is Status.FAILED_SEGMENTATION and st.report is None
    assert nodes.count("recover") == 1 and nodes.count("refuse") == 1
    assert seg.calls == [False, False, True, True]
    # a first-pass failure that TTA rescues is unaffected
    st, _, nodes = _run(cfg, BROKEN, after_tta=GOOD)
    assert nodes.count("recover") == 1 and st.status is Status.OK and st.report is not None


def test_keep_first_leaves_a_passing_remeasure_alone(cfg):
    cfg["orchestration"]["keep_first_on_remeasure_fail"] = True
    st, seg, nodes = _run(cfg, _near_boundary_pair(cfg))
    assert "keep_first" not in nodes and nodes.count("recompute") == 1
    assert seg.calls == [False, False, True, True] and st.report is not None
