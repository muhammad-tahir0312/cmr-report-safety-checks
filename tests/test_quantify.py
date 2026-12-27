"""Heart-failure category boundaries.

A naive rule (<40 reduced, 40-50 mildly reduced, >50 preserved) is wrong at exactly 40.0 and 50.0,
the values that boundary-aware recomputation (H2) targets. These tests fail if the comparisons are
changed back to strict inequalities.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmr import config
from cmr.quantify import gate, is_near_boundary, lvef_category, measure
from cmr.types import LV, MYO, RV


@pytest.fixture(scope="module")
def cfg():
    return config.load()


# category boundaries
@pytest.mark.parametrize(
    "lvef,expected",
    [
        (40.0, "reduced"),   # closed downward
        (50.0, "preserved"),   # closed upward
        (49.9, "mildly reduced"),
        (40.1, "mildly reduced"),
        (39.9, "reduced"),
        (50.1, "preserved"),
        (0.0, "reduced"),
        (100.0, "preserved"),
    ],
)
def test_lvef_category_boundaries(cfg, lvef, expected):
    assert lvef_category(lvef, cfg) == expected


def test_near_boundary_flag(cfg):
    m = cfg.quantification.boundary_margin_pct  # 2.0
    assert is_near_boundary(40.0, cfg)
    assert is_near_boundary(50.0, cfg)
    assert is_near_boundary(40.0 + m, cfg)
    assert is_near_boundary(50.0 - m, cfg)
    assert not is_near_boundary(40.0 + m + 0.01, cfg)
    assert not is_near_boundary(65.0, cfg)


# arithmetic
def _phantom(lv_vox: int, myo_vox: int = 0, rv_vox: int = 0, nz: int = 4) -> np.ndarray:
    """A crude 3-D phantom with an exact voxel count per label; only the arithmetic is tested."""
    m = np.zeros((100, 100, nz), np.uint8)
    flat = m.reshape(-1)
    flat[:lv_vox] = LV
    flat[lv_vox : lv_vox + myo_vox] = MYO
    flat[lv_vox + myo_vox : lv_vox + myo_vox + rv_vox] = RV
    return flat.reshape(m.shape)


def test_volumes_and_ef_are_exact(cfg):
    spacing = (1.0, 1.0, 10.0)  # voxel = 10 mm^3 = 0.01 mL
    ed = _phantom(lv_vox=10_000, myo_vox=5_000, rv_vox=8_000)
    es = _phantom(lv_vox=4_000, rv_vox=4_000)
    m = measure(ed, es, spacing, "phantom", cfg, source="groundtruth")

    assert m.edv_ml == pytest.approx(100.0)
    assert m.esv_ml == pytest.approx(40.0)
    assert m.sv_ml == pytest.approx(60.0)
    assert m.lvef_pct == pytest.approx(60.0)
    assert m.lv_mass_g == pytest.approx(50.0 * 1.05)  # 50 mL of myocardium at 1.05 g/mL
    assert m.rv_ef_pct == pytest.approx(50.0)
    assert m.lvef_category == "preserved"
    assert m.source == "groundtruth"
    assert m.bsa_m2 is None and m.edv_ml_m2 is None  # no height/weight -> nothing indexed


def _ring(r_in: float, r_out: float, rv: float = 0.0, n: int = 6) -> np.ndarray:
    """LV cavity of radius r_in px, myocardium out to r_out, an RV disc beside it."""
    yy, xx = np.mgrid[:120, :120]
    m = np.zeros((120, 120, n + 2), np.uint8)
    r = np.hypot(yy - 60, xx - 50)
    for z in range(1, n + 1):
        m[:, :, z][r < r_in] = LV
        m[:, :, z][(r >= r_in) & (r < r_out)] = MYO
        if rv:
            m[:, :, z][np.hypot(yy - 60, xx - 95) < rv] = RV
    return m


def test_indexing_and_descriptors_follow_the_reference_ranges(cfg):
    """SCMR 2025 limits (configs): LVEDV/BSA upper 102 (men) / 90 (women)."""
    ed, es = _ring(22, 30, rv=14), _ring(15, 24, rv=10)  # 1.5 mm px, 10 mm slices
    m_m = measure(ed, es, (1.5, 1.5, 10.0), "x", cfg, sex="M", bsa_m2=2.1)
    m_f = measure(ed, es, (1.5, 1.5, 10.0), "x", cfg, sex="F", bsa_m2=2.1)
    m_u = measure(ed, es, (1.5, 1.5, 10.0), "x", cfg, sex=None, bsa_m2=2.1)
    assert m_m.edv_ml_m2 == pytest.approx(m_m.edv_ml / 2.1)
    assert 90 < m_m.edv_ml_m2 < 102  # between the women's and the men's upper limit
    assert m_m.descriptors["lv_size"] == "normal" and m_f.descriptors["lv_size"] == "dilated"
    assert m_u.descriptors["lv_size"] == "normal"  # sex unknown: abnormal only if abnormal for both
    assert "both sexes" in m_u.reference and "indexed" in m_u.reference
    assert "absolute" in measure(ed, es, (1.5, 1.5, 10.0), "x", cfg).reference
    assert set(m_m.numeric_facts()) >= {"edv_ml_m2", "bsa_m2", "max_wall_mm"}


def test_max_wall_thickness_is_the_myocardial_width(cfg):
    ed = _ring(20, 32)  # 12 px of myocardium at 1.5 mm -> 18 mm
    m = measure(ed, _ring(14, 25), (1.5, 1.5, 10.0), "x", cfg, sex="M")
    assert m.max_wall_mm == pytest.approx(18.0, abs=1.6)  # within a pixel
    assert m.descriptors["lv_wall"] == "at or above the hypertrophic cardiomyopathy threshold"
    thin = measure(_ring(20, 27), _ring(14, 22), (1.5, 1.5, 10.0), "x", cfg, sex="M")
    assert thin.max_wall_mm < 15 and thin.descriptors["lv_wall"] == "normal"


def test_the_solid_apical_cap_is_not_a_wall(cfg):
    """At the apex the myocardium is a disc with no cavity; its diameter must not count as wall
    thickness."""
    ed = _ring(20, 27)
    yy, xx = np.mgrid[:120, :120]
    ed[:, :, -1][np.hypot(yy - 60, xx - 50) < 15] = MYO  # a 45 mm solid cap, no LV on that slice
    assert measure(ed, _ring(14, 22), (1.5, 1.5, 10.0), "x", cfg).max_wall_mm < 15


def test_severely_reduced_is_at_or_below_the_configured_cut(cfg):
    ed, es = _ring(22, 30), _ring(21, 29)  # a barely contracting ventricle
    m = measure(ed, es, (1.5, 1.5, 10.0), "x", cfg)
    assert m.lvef_pct <= cfg.quantification.severe_lvef_max
    assert m.lvef_category == "reduced" and m.descriptors["lv_function"] == "severely reduced"


def test_empty_lv_does_not_raise(cfg):
    m = measure(_phantom(0), _phantom(0), (1.0, 1.0, 10.0), "empty", cfg)
    assert m.lvef_pct == 0.0
    assert not gate(m, _phantom(0), _phantom(0), cfg).passed


# the gate
def test_gate_catches_esv_ge_edv(cfg):
    ed, es = _phantom(4_000), _phantom(5_000)
    m = measure(ed, es, (1.0, 1.0, 10.0), "backwards", cfg)
    g = gate(m, ed, es, cfg)
    assert not g.passed
    assert "esv_ge_edv" in g.violations


def test_gate_catches_lv_slice_gap(cfg):
    ed = np.zeros((40, 40, 5), np.uint8)
    ed[10:20, 10:20, 0] = LV
    ed[10:20, 10:20, 2] = LV  # slice 1 is empty, sandwiched -> a hole in the stack
    es = ed.copy()
    es[10:15, 10:20, :] = 0
    m = measure(ed, es, (1.0, 1.0, 10.0), "gap", cfg)
    assert "lv_slice_discontinuity_ED" in gate(m, ed, es, cfg).violations


def _stack(*blobs: tuple[slice, slice, slice], rv: int = 6) -> np.ndarray:
    """LV blobs, plus an RV block in the corner (the gate refuses a mask without a working RV)."""
    m = np.zeros((40, 40, 3), np.uint8)
    m[0:rv, 30:40, :] = RV
    for b in blobs:
        m[b] = LV
    return m


def test_gate_catches_a_detached_island(cfg):
    """A spurious blob is caught by the 3-D stray-fraction check; the per-slice component count is
    deliberately loose."""
    ed = _stack((slice(5, 15), slice(5, 15), slice(None)),
                (slice(28, 38), slice(28, 38), slice(1, 2)))  # 100 px, 25% of the LV
    es = _stack((slice(7, 13), slice(7, 13), slice(None)), rv=3)
    v = gate(measure(ed, es, (1.0, 1.0, 10.0), "island", cfg), ed, es, cfg).violations
    assert "disconnected_LV_ED" in v


def test_gate_ignores_an_annotation_speck(cfg):
    """Expert ground truth has many 1-2 px border islands. 819/830 GT subjects pass with the speck
    filter; 287/830 without it."""
    ed = _stack((slice(5, 15), slice(5, 15), slice(None)),
                (slice(30, 33), slice(30, 33), slice(1, 2)))  # 9 px < min_component_px
    es = _stack((slice(7, 13), slice(7, 13), slice(None)), rv=3)
    assert gate(measure(ed, es, (1.0, 1.0, 10.0), "speck", cfg), ed, es, cfg).passed


def test_gate_catches_a_second_lv_piece_on_one_slice(cfg):
    """LV is one piece on every slice of every expert mask (830/830), so two pieces is a defect.
    A single limit of 2 for every label lets a detached LV island pass."""
    ed = _stack((slice(2, 12), slice(2, 12), slice(None)),
                (slice(28, 32), slice(28, 32), slice(1, 2)))  # 16 px, 5% of the LV: not 'stray'
    es = _stack((slice(4, 10), slice(4, 10), slice(None)), rv=3)
    v = gate(measure(ed, es, (1.0, 1.0, 10.0), "islands", cfg), ed, es, cfg).violations
    assert v == ["multiple_components_LV_ED"]


def test_gate_catches_an_impossible_rv(cfg):
    """One M&Ms expert mask has RV ESV > RV EDV (RV EF -3.0%)."""
    ed, es = _phantom(4_000, rv_vox=3_000), _phantom(2_000, rv_vox=3_100)
    v = gate(measure(ed, es, (1.0, 1.0, 10.0), "rv", cfg), ed, es, cfg).violations
    assert "rv_esv_ge_edv" in v and "rvef_out_of_range" in v


def test_gate_catches_three_components_on_a_slice(cfg):
    ed = _stack((slice(2, 12), slice(2, 12), slice(None)),
                (slice(15, 25), slice(2, 12), slice(1, 2)),
                (slice(28, 38), slice(2, 12), slice(1, 2)))  # 3 real blobs on one slice
    es = _stack((slice(4, 10), slice(4, 10), slice(None)), rv=3)
    v = gate(measure(ed, es, (1.0, 1.0, 10.0), "islands", cfg), ed, es, cfg).violations
    assert "multiple_components_LV_ED" in v


def test_gate_passes_a_clean_mask(cfg):
    ed = np.zeros((40, 40, 3), np.uint8)
    es = np.zeros((40, 40, 3), np.uint8)
    for z in range(3):
        ed[14:26, 14:26, z] = LV
        es[17:23, 17:23, z] = LV
        ed[30:38, 14:26, z] = RV
        es[32:36, 14:26, z] = RV
    m = measure(ed, es, (1.5, 1.5, 8.0), "clean", cfg)
    assert gate(m, ed, es, cfg).passed


# the diagnosis normaliser (it feeds pathology_top1)
@pytest.mark.parametrize(
    "text,expected",
    [
        ("dilated cardiomyopathy", "DCM"),
        ("Tricuspid regurgitation, severe", "TRI"),
        ("ARVC", "ARV"),
        ("normal study", "NOR"),
        # "tri" is a substring of ven-TRI-cular. Whole-word matching or this returns TRI.
        ("left ventricular hypertrophy", None),
        ("pericardial effusion", None),
        ("", None),
        # the top-1 is the earliest non-negated mention, not whatever sits highest in a list
        ("DCM most likely; HCM less likely", "DCM"),
        ("Hypertrophic cardiomyopathy is less likely than dilated cardiomyopathy", "DCM"),
        ("Dilated cardiomyopathy, not hypertrophic cardiomyopathy", "DCM"),
        ("No evidence of hypertrophic cardiomyopathy", None),
        ("Neither DCM nor HCM", None),
        # "normal" only wins when no disease is named
        ("Normal LV size; findings consistent with dilated cardiomyopathy", "DCM"),
        ("Normal biventricular size and function", "NOR"),
    ],
)
def test_diagnosis_normaliser_does_not_match_substrings(text, expected):
    from cmr.eval import normalise_diagnosis

    assert normalise_diagnosis(text) == expected


# the real data
@pytest.mark.slow
def test_dcm_ef_below_nor(cfg):
    """A failure here most likely means the ACDC LV/RV remap is broken: swapped labels still give
    plausible volumes."""
    import pandas as pd

    from cmr.config import artifacts
    from cmr.quantify import run_groundtruth

    p = artifacts(cfg) / "gt_measurements.parquet"
    df = pd.read_parquet(p) if p.exists() else run_groundtruth(cfg)

    dcm = df[df.pathology == "DCM"].lvef_pct
    nor = df[df.pathology == "NOR"].lvef_pct
    assert len(dcm) and len(nor)
    assert dcm.mean() < nor.mean(), f"DCM {dcm.mean():.1f}% !< NOR {nor.mean():.1f}%"

    acdc = df[df.dataset == "ACDC"]
    assert acdc[acdc.pathology == "DCM"].lvef_pct.mean() < 30.0  # textbook DCM
    assert acdc[acdc.pathology == "NOR"].lvef_pct.mean() > 50.0
