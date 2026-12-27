"""RQ4 corruption benchmark: does the plausibility gate stop a broken mask?

Defects typical of segmentation models are injected into expert masks, the same at ED and ES.
Severities are set in the `corruption` row of configs/experiments.yaml (part of config_id).
slice_drop: s mid-ventricular slices erased; island: detached LV disc of radius s mm; fragment:
s radial 2 px cuts through the myocardium, mid third; erode/dilate: LV endocardium moved s px
in/out. erode/dilate change LVEF but stay anatomically plausible, so they are expected to pass the gate.

    cmr corrupt                  # every subject with ground truth, every type and severity
    cmr corrupt --limit 5        # smoke test
"""

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

from . import data, graph
from .config import Config, artifacts
from .types import LV, MYO

log = logging.getLogger("cmr.corrupt")

_CROSS_2D = ndimage.generate_binary_structure(2, 1)[:, :, None]  # in-plane only, never z


def _lv_span(mask: np.ndarray) -> list[int]:
    return [z for z in range(mask.shape[2]) if (mask[:, :, z] == LV).any()]


def _mid(span: list[int], k: int) -> list[int]:
    """k consecutive slices centred in the LV span."""
    if not span:
        raise ValueError("no LV on any slice: nothing to corrupt")
    start = max(span[0], span[len(span) // 2] - k // 2)
    return list(range(start, min(start + k, span[-1] + 1)))


def slice_drop(ed, es, s: int, spacing):
    z = _mid(_lv_span(ed), s)
    ed, es = ed.copy(), es.copy()
    ed[:, :, z] = es[:, :, z] = 0
    return ed, es


def island(ed, es, s: float, spacing):
    """A disc of radius `s` mm, labelled LV, on the mid slice, at the background pixel farthest
    from every label and the image edge."""
    z = _mid(_lv_span(ed), 1)[0]
    bg = (ed[:, :, z] == 0) & (es[:, :, z] == 0)
    bg[[0, -1], :] = bg[:, [0, -1]] = False
    dist = ndimage.distance_transform_edt(bg)
    cx, cy = np.unravel_index(int(np.argmax(dist)), dist.shape)
    x, y = np.mgrid[: ed.shape[0], : ed.shape[1]]
    disc = np.hypot((x - cx) * spacing[0], (y - cy) * spacing[1]) <= s
    if dist.max() * min(spacing[:2]) <= s:
        log.warning("island: no room for a detached %s mm disc; it touches the heart", s)
    out = []
    for m in (ed, es):
        m = m.copy()
        m[:, :, z][disc & (m[:, :, z] == 0)] = LV
        out.append(m)
    return tuple(out)


def fragment(ed, es, s: int, spacing):
    """s equally spaced radial cuts from the LV centre, on the middle third of the span.
    A 2 px band breaks both 4- and 8-connectivity."""
    out = []
    for m in (ed, es):
        m = m.copy()
        span = _lv_span(m)
        for z in _mid(span, max(1, len(span) // 3)):
            lv = np.argwhere(m[:, :, z] == LV)
            if not len(lv):
                continue
            c = lv.mean(axis=0)
            pts = np.argwhere(m[:, :, z] == MYO)
            d = pts - c
            for th in np.arange(s) * 2 * np.pi / s:
                along = d[:, 0] * np.cos(th) + d[:, 1] * np.sin(th)
                across = np.abs(d[:, 1] * np.cos(th) - d[:, 0] * np.sin(th))
                cut = pts[(along > 0) & (across <= 1.0)]
                m[cut[:, 0], cut[:, 1], z] = 0
        out.append(m)
    return tuple(out)


def _border(ed, es, s: int, grow: bool):
    out = []
    for m in (ed, es):
        m = m.copy()
        lv = m == LV
        if grow:
            m[ndimage.binary_dilation(lv, _CROSS_2D, iterations=s) & (m == MYO)] = LV
        else:
            m[lv & ~ndimage.binary_erosion(lv, _CROSS_2D, iterations=s)] = MYO
        out.append(m)
    return tuple(out)


TYPES = {
    "slice_drop": slice_drop,
    "island": island,
    "fragment": fragment,
    "erode": lambda ed, es, s, spacing: _border(ed, es, s, grow=False),
    "dilate": lambda ed, es, s, spacing: _border(ed, es, s, grow=True),
}


def variants(cfg: Config) -> list[tuple[str, float]]:
    """(kind, severity) pairs; the clean run ("none", 0) comes first as the false-refusal baseline
    and LVEF reference."""
    spec = cfg.get("corruptions") or {}
    unknown = set(spec) - set(TYPES)
    if unknown:
        raise KeyError(f"unknown corruption type(s) {sorted(unknown)}; known: {sorted(TYPES)}")
    return [("none", 0)] + [(k, s) for k, sev in spec.items() for s in sev]


def run(cfg: Config, config_id: str, datasets: tuple[str, ...], limit: int | None = None):
    """Every subject with ground truth x every variant, through the real graph."""
    assert cfg.segmentation.backend == "groundtruth", "the benchmark corrupts EXPERT masks"
    vs = variants(cfg)
    rows = []
    subs = (s for s in data.load_all(cfg, datasets) if s.has_gt)
    for i, s in enumerate(tqdm(subs, desc="corrupt")):
        if limit and i >= limit:
            break
        clean: dict = {}
        for kind, sev in vs:
            row = {"subject_id": s.subject_id, "dataset": s.dataset, "vendor": s.vendor,
                   "pathology": s.pathology, "corruption": kind, "severity": sev}
            fn = None if kind == "none" else partial(TYPES[kind], s=sev, spacing=s.spacing_mm)
            try:
                st = graph.run_subject(s, graph.Deps(cfg=cfg, corrupt=fn), config_id)
            except Exception as e:  # one bad case must not stop the benchmark
                log.error("[%s] %s/%s: %s: %s", s.subject_id, kind, sev, type(e).__name__, e)
                rows.append(row | {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]})
                continue
            m = st.measurements
            row |= {
                "status": st.status.value, "refused": st.refused, "iterations": st.iteration,
                "gate_violations": ";".join(st.gate.violations) if st.gate else "",
                "lvef_pct": m.lvef_pct, "lvef_category": m.lvef_category,
                "edv_ml": m.edv_ml, "esv_ml": m.esv_ml, "lv_mass_g": m.lv_mass_g,
            }
            if kind == "none":  # the reference; if it crashed, the subject has none (NaN below)
                clean = row
            rows.append(row | {"clean_lvef_pct": clean.get("lvef_pct"),
                               "clean_lvef_category": clean.get("lvef_category"),
                               "clean_refused": clean.get("refused")})
    df = pd.DataFrame(rows)
    out = artifacts(cfg, "runs", config_id) / "corruption.parquet"
    df.to_parquet(out, index=False)
    log.info("corruption benchmark: %d rows -> %s", len(df), out)
    return df
