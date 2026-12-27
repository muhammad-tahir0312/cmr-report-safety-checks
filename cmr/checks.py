"""Label-order and mask-plausibility checks. Canonical order is 1=LV, 2=Myo, 3=RV.

ACDC labels the RV 1 and the LV 3; M&Ms and M&Ms-2 do the opposite, and a mix-up gives plausible
but wrong results. Orientation is tested by anatomy: the myocardium centroid nearly coincides
with the LV cavity centroid (on 9 subjects across the three datasets, at most 4.2 px, against
25-42 px for the RV). Run on ground truth at load time and on every predicted mask, since each
CineMA checkpoint emits its own dataset's label order.
"""

from __future__ import annotations

import logging

import numpy as np

from .types import LV, MYO, RV

log = logging.getLogger("cmr.checks")


class LabelOrderError(AssertionError):
    """A mask is not in canonical label order."""


def centroids(mask: np.ndarray) -> dict[int, np.ndarray]:
    """In-plane (x, y) centroid of each label present."""
    out = {}
    for label in (LV, MYO, RV):
        idx = np.argwhere(mask == label)
        if len(idx):
            out[label] = idx.mean(axis=0)[:2]
    return out


def lv_label(mask: np.ndarray) -> int | None:
    """The label (1 or 3) that is the LV, or None if undecidable."""
    c = centroids(mask)
    if MYO not in c or LV not in c or RV not in c:
        return None
    d = {lab: float(np.linalg.norm(c[lab] - c[MYO])) for lab in (LV, RV)}
    return min(d, key=d.get)


def assert_canonical(mask: np.ndarray, who: str = "mask") -> None:
    """Raise LabelOrderError if the label order is inverted.

    Volumes missing a structure (apical slices, empty frames) are skipped.
    """
    c = centroids(mask)
    if not {LV, MYO, RV} <= set(c):
        return
    d_lv = float(np.linalg.norm(c[LV] - c[MYO]))
    d_rv = float(np.linalg.norm(c[RV] - c[MYO]))
    if d_lv >= d_rv:
        raise LabelOrderError(
            f"{who}: label order is INVERTED. "
            f"d(myo,label1)={d_lv:.1f}px  d(myo,label3)={d_rv:.1f}px. "
            f"Canonical requires 1=LV (myo is concentric with LV). "
            f"Did you forget to remap an ACDC-convention mask?"
        )


def canonicalise(mask: np.ndarray, native_order: str) -> np.ndarray:
    """Remap a mask into canonical order.

    native_order: "acdc" (1=RV, 3=LV: swapped) or "mnms" (already canonical).
    """
    if native_order == "mnms":
        return mask
    if native_order != "acdc":
        raise ValueError(f"unknown label convention {native_order!r}")
    out = mask.copy()
    out[mask == 1] = RV  # ACDC's 1 (RV) to canonical 3
    out[mask == 3] = LV  # ACDC's 3 (LV) to canonical 1
    return out


def assert_esv_lt_edv(edv_ml: float, esv_ml: float, who: str = "") -> bool:
    """Return False and log if ESV >= EDV. Does not raise: a few real subjects violate this, which
    is itself a data-quality finding.
    """
    if esv_ml >= edv_ml:
        log.warning("ESV >= EDV for %s: EDV=%.1f mL, ESV=%.1f mL", who, edv_ml, esv_ml)
        return False
    return True


def n_components(mask: np.ndarray, label: int, min_area_px: int = 10) -> int:
    """Max connected components of `label` on any slice, ignoring those under `min_area_px`.

    Expert annotations often contain 1-2 px islands at borders; counting them fires on 65% of the
    ground truth. On 180 ground-truth subjects from all three datasets, with specks under 10 px
    ignored, LV and RV have exactly 1 component per slice in all cases and the myocardium at most
    2 (a basal ring can split into arcs at the outflow tract). Thresholds: cmr/quantify.py::gate.
    """
    from scipy import ndimage

    worst = 0
    for z in range(mask.shape[2]):
        sl = mask[:, :, z] == label
        if not sl.any():
            continue
        lab, n = ndimage.label(sl)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())[1:]
        worst = max(worst, int((sizes >= min_area_px).sum()))
    return worst


def stray_fraction(mask: np.ndarray, label: int) -> float:
    """Fraction of a structure's voxels outside its largest 3-D connected component.

    LV cavity, myocardium and RV cavity are each one connected object from base to apex, so a
    detached blob is a segmentation failure. 0.0 when fully connected.
    """
    from scipy import ndimage

    b = mask == label
    total = int(b.sum())
    if total == 0:
        return 0.0
    lab, n = ndimage.label(b)
    if n <= 1:
        return 0.0
    largest = int(np.bincount(lab.ravel())[1:].max())
    return 1.0 - largest / total
