"""RQ4's corruptions do what they claim, never touch the expert mask, and reach the gate."""

from __future__ import annotations

import numpy as np
import pytest
from test_graph import GOOD, SPACING, _subject

from cmr import config, corrupt, graph
from cmr.checks import n_components
from cmr.quantify import gate, measure
from cmr.types import LV, Status


@pytest.fixture
def cfg():
    return config.load_experiment("corruption", config.load())


def _gate(cfg, ed, es):
    m = measure(ed, es, SPACING, "x", cfg)
    return m, gate(m, ed, es, cfg)


@pytest.mark.parametrize("kind,sev", [(k, s) for k, ss in
                                      {"slice_drop": [1], "island": [5], "fragment": [3],
                                       "erode": [1], "dilate": [1]}.items() for s in ss])
def test_expert_masks_are_never_mutated(kind, sev):
    ed, es = (m.copy() for m in GOOD)
    corrupt.TYPES[kind](ed, es, sev, SPACING)
    assert np.array_equal(ed, GOOD[0]) and np.array_equal(es, GOOD[1])


def test_each_type_breaks_what_it_says(cfg):
    clean, _ = _gate(cfg, *GOOD)
    _, g = _gate(cfg, *corrupt.slice_drop(*GOOD, 1, SPACING))
    assert "lv_slice_discontinuity_ED" in g.violations
    _, g = _gate(cfg, *corrupt.fragment(*GOOD, 3, SPACING))
    assert "multiple_components_Myo_ED" in g.violations
    ed, _ = corrupt.island(*GOOD, 5, SPACING)
    assert n_components(ed, LV) == 2 and (ed == LV).sum() > (GOOD[0] == LV).sum()
    # The plausible ones: LVEF moves, the gate cannot tell. That is the reported boundary.
    for kind in ("erode", "dilate"):
        m, g = _gate(cfg, *corrupt.TYPES[kind](*GOOD, 1, SPACING))
        assert g.passed and abs(m.lvef_pct - clean.lvef_pct) > 1.0


def test_corruption_reaches_the_gate_inside_the_graph(cfg):
    s = _subject()
    s = type(s)(**{**s.__dict__, "gt_ed": GOOD[0], "gt_es": GOOD[1]})
    fn = lambda ed, es: corrupt.slice_drop(ed, es, 1, SPACING)  # noqa: E731
    st = graph.run_subject(s, graph.Deps(cfg=cfg, corrupt=fn))
    assert st.status is Status.FAILED_SEGMENTATION and st.report is None
    assert graph.run_subject(s, graph.Deps(cfg=cfg)).status is Status.OK


def test_the_grid_row_lists_only_known_types(cfg):
    vs = corrupt.variants(cfg)
    assert vs[0] == ("none", 0) and {k for k, _ in vs[1:]} == set(corrupt.TYPES)


def test_a_crashing_case_is_an_error_row_not_a_refusal(cfg, monkeypatch, tmp_path):
    """One bad case must not end an 11,000-run benchmark, nor be counted as a gate catch."""
    import importlib.util
    from pathlib import Path

    s = _subject()
    s = type(s)(**{**s.__dict__, "gt_ed": GOOD[0], "gt_es": GOOD[1]})
    monkeypatch.setattr(corrupt.data, "load_all", lambda cfg, ds: iter([s]))

    def boom(*a, **k):
        raise ValueError("synthetic failure")

    monkeypatch.setitem(corrupt.TYPES, "island", boom)
    cfg["paths"] = dict(cfg["paths"]) | {"artifacts": str(tmp_path)}
    df = corrupt.run(cfg, "c", ("ACDC",))
    assert len(df) == len(corrupt.variants(cfg)) and (df.status == "error").sum() == 3

    p = Path(__file__).resolve().parents[1] / "analysis" / "tools" / "results.py"
    spec = importlib.util.spec_from_file_location("paper_results", p)
    results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    num = results.Numbers(n_boot=50)
    results.corruption(num, tmp_path / "runs" / "c")
    assert num["corruption.errors"] == 3 and not any(k.startswith("corruption.island") for k in num)
    assert num["corruption.slice_drop.1.refused.n"] == 1  # the real catch is still counted
