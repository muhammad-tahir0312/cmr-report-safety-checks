"""Agent 2: deterministic quantification; the only source of measured numbers in a report.

Myocardial density 1.05 g/mL (SCMR post-processing, Schulz-Menger 2020; repeated in Hundley 2022;
not stated in the Kawel-Boehm reference-range papers 2020/2025), set in
cfg.quantification.myocardial_density_g_per_ml.
LVEF categories (ESC 2021, AHA/ACC/HFSA 2022): <=40 reduced, 40-50 mildly reduced, >=50 preserved.
HFrEF/HFmrEF/HFpEF apply only to patients with heart failure, which also needs symptoms and signs
(ESC 2021 Table 3) that cine cannot show, so no HF type is reported.
"Dilated" or "hypertrophied" means outside the normal range for the method (SCMR reporting
guideline 2022). Reference ranges: SCMR 2025 adult values with papillary muscles in the blood pool, as all three
datasets are annotated; guardrails.py holds the model to the resulting words (`descriptors`).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .checks import n_components, stray_fraction
from .config import Config, artifacts
from .data import load_all
from .types import LV, MYO, RV, GateResult, Measurements

log = logging.getLogger("cmr.quantify")

__all__ = ["measure", "gate", "run_groundtruth", "lvef_category", "is_near_boundary"]


def _volume_ml(mask: np.ndarray, label: int, voxel_ml: float) -> float:
    return float(np.count_nonzero(mask == label) * voxel_ml)


def _ef_pct(edv_ml: float, esv_ml: float) -> float:
    """Ejection fraction in percent; an empty cavity gives 0.0 for the gate to reject."""
    return 100.0 * (edv_ml - esv_ml) / edv_ml if edv_ml > 0 else 0.0


def lvef_category(lvef_pct: float, cfg: Config) -> str:
    """Guideline LVEF category; both boundaries are closed."""
    t = cfg.quantification.lvef_categories
    if lvef_pct <= t.reduced_max:
        return "reduced"
    if lvef_pct >= t.preserved_min:
        return "preserved"
    return "mildly reduced"


def borderline_between(lvef_pct: float, cfg: Config) -> str | None:
    """The two categories an LVEF sits between when it is within measurement variability of a
    cut-point, else None. Opt-in: `quantification.borderline: {cov, k}`, absent from default.yaml.

    Rule fixed from Bhuva et al. 2019 (Circ Cardiovasc Imaging, doi 10.1161/CIRCIMAGING.119.009214),
    expert scan-rescan LVEF coefficient of variation 6.1%: within k SDs (SD = cov x cut) one CMR
    study cannot place the category with confidence. k = 1 gives +/-2.44 pp at 40% and +/-3.05 pp at
    50%, so the two bands never overlap. scripts/h2_h3_posthoc.py evaluates the same rule."""
    b = cfg.get_path("quantification.borderline")
    if not b:
        return None
    t = cfg.quantification.lvef_categories
    for cut, pair in ((t.reduced_max, "reduced and mildly reduced"),
                      (t.preserved_min, "mildly reduced and preserved")):
        if abs(lvef_pct - cut) < float(b["k"]) * float(b["cov"]) * cut:
            return pair
    return None


def is_near_boundary(lvef_pct: float, cfg: Config) -> bool:
    """Within `boundary_margin_pct` of a cut-point, which triggers the H2 feedback loop."""
    t = cfg.quantification.lvef_categories
    margin = cfg.quantification.boundary_margin_pct
    return any(abs(lvef_pct - cut) <= margin for cut in (t.reduced_max, t.preserved_min))


def _max_wall_mm(mask_ed: np.ndarray, spacing_mm: tuple[float, float, float]) -> float | None:
    """Maximal end-diastolic LV wall thickness, in-plane, in mm.

    Per slice, twice the largest distance from a myocardium pixel to the nearest non-myocardium pixel,
    minus half a pixel (the distance transform counts from pixel centres, so a wall n pixels wide
    reads n + 1 for n odd, n for n even); then the maximum over slices. Only slices whose LV cavity
    is at least a quarter of the largest count: at the apex the myocardium is a solid cap (with
    it, 17% of M&Ms-2 normal volunteers measured >= 15 mm).
    The ESC 2023 HCM criterion (>= 15 mm in any segment) is a maximal thickness on short-axis
    cine.
    Limitation: there is no 17-segment model, and the maximum over a ring reads above any one
    segment's normal limit, so only the 15 mm criterion is used to describe it.
    """
    from scipy import ndimage

    px = (spacing_mm[0] + spacing_mm[1]) / 2.0
    cavity = [(mask_ed[:, :, z] == LV).sum() for z in range(mask_ed.shape[2])]
    if not max(cavity, default=0):
        return None
    best = 0.0
    for z in range(mask_ed.shape[2]):
        myo = mask_ed[:, :, z] == MYO
        if cavity[z] < 0.25 * max(cavity) or myo.sum() < 10:
            continue
        d = ndimage.distance_transform_edt(myo, sampling=spacing_mm[:2])
        best = max(best, 2.0 * float(d.max()) - 0.5 * px)
    return round(best, 1) if best > 0 else None


def _limits(cfg: Config, sex: str | None) -> tuple[dict[str, tuple], str]:
    """({param: (lower, upper)}, a sentence naming the limits). Without sex, a value is abnormal
    only when outside the range for both sexes."""
    ref = cfg.quantification.reference
    if sex in ("M", "F"):
        lim = {k: tuple(v) for k, v in dict(ref[sex]).items()}
        return lim, f"SCMR 2025 adult reference ranges for {'men' if sex == 'M' else 'women'}"
    lim = {}
    for k in dict(ref["M"]):
        lo = [x for x in (ref["M"][k][0], ref["F"][k][0]) if x is not None]
        hi = [x for x in (ref["M"][k][1], ref["F"][k][1]) if x is not None]
        lim[k] = (min(lo) if lo else None, max(hi) if hi else None)
    return lim, ("SCMR 2025 adult reference ranges; sex not recorded, so a value is called "
                 "abnormal only when it is outside the range for both sexes")


def _descriptors(m: dict, cfg: Config, sex: str | None) -> tuple[dict[str, str], str]:
    """Agent 2's words for the numbers. Indexed values when BSA is known, absolute otherwise."""
    q = cfg.quantification
    lim, ref = _limits(cfg, sex)
    indexed = m["bsa_m2"] is not None
    ref += "; volumes and mass indexed to body surface area" if indexed else \
        "; absolute volumes and mass, because height or weight was not recorded"

    def above(key: str) -> bool:
        k = f"{key}_m2" if indexed else key
        return m[k] > lim[k][1]

    d = {"lv_function": "severely reduced" if m["lvef_pct"] <= q.severe_lvef_max else m["lvef_category"],
         "lv_size": "dilated" if above("edv_ml") else "normal",
         "lv_mass": "increased" if above("lv_mass_g") else "normal",
         "rv_size": "dilated" if above("rv_edv_ml") else "normal",
         "rv_function": "reduced" if m["rv_ef_pct"] < lim["rv_ef_pct"][0] else "normal"}
    w = m["max_wall_mm"]
    if w is not None:  # two levels only: see _max_wall_mm on why not the segmental normal limit
        d["lv_wall"] = "at or above the hypertrophic cardiomyopathy threshold" if w >= q.hcm_wall_mm else "normal"
    pair = borderline_between(m["lvef_pct"], cfg)
    if pair:  # opt-in; the key is absent otherwise, so every existing prompt and check is unchanged
        d["lvef_borderline"] = pair
    return d, ref


def measure(
    mask_ed: np.ndarray,
    mask_es: np.ndarray,
    spacing_mm: tuple[float, float, float],
    subject_id: str,
    cfg: Config,
    source: str = "predicted",
    sex: str | None = None,
    bsa_m2: float | None = None,
) -> Measurements:
    """Volumes by voxel counting, which for a contiguous short-axis stack equals disc summation."""
    voxel_ml = float(np.prod(spacing_mm)) / 1000.0

    edv = _volume_ml(mask_ed, LV, voxel_ml)
    esv = _volume_ml(mask_es, LV, voxel_ml)
    lvef = _ef_pct(edv, esv)
    rv_edv = _volume_ml(mask_ed, RV, voxel_ml)
    rv_esv = _volume_ml(mask_es, RV, voxel_ml)
    mass = _volume_ml(mask_ed, MYO, voxel_ml) * cfg.quantification.myocardial_density_g_per_ml

    m = {"subject_id": subject_id, "edv_ml": edv, "esv_ml": esv, "sv_ml": edv - esv, "lvef_pct": lvef,
         "lv_mass_g": mass, "rv_edv_ml": rv_edv, "rv_esv_ml": rv_esv, "rv_ef_pct": _ef_pct(rv_edv, rv_esv),
         "lvef_category": lvef_category(lvef, cfg), "max_wall_mm": _max_wall_mm(mask_ed, spacing_mm),
         "bsa_m2": round(bsa_m2, 2) if bsa_m2 else None,
         "near_boundary": is_near_boundary(lvef, cfg), "source": source}
    for k in ("edv_ml", "esv_ml", "sv_ml", "lv_mass_g", "rv_edv_ml", "rv_esv_ml"):
        m[f"{k}_m2"] = m[k] / m["bsa_m2"] if m["bsa_m2"] else None
    m["descriptors"], m["reference"] = _descriptors(m, cfg, sex)
    return Measurements(**m)


# Rule-based plausibility gate (H3).
def _lv_slice_gap(mask: np.ndarray) -> bool:
    """True if a slice without LV lies between slices with LV, which is a segmentation failure.
    Missing slices at either end are normal.
    """
    present = [bool((mask[:, :, z] == LV).any()) for z in range(mask.shape[2])]
    if not any(present):
        return False  # an empty LV is caught by the LVEF range check, not here
    first, last = present.index(True), len(present) - 1 - present[::-1].index(True)
    return not all(present[first : last + 1])


def gate(m: Measurements, mask_ed: np.ndarray, mask_es: np.ndarray, cfg: Config) -> GateResult:
    """Refuse a report when the masks are implausible.

    Thresholds are set on the expert masks of all 830 studies (specks < min_component_px ignored)
    so that at least 99% of expert annotations pass:
        per-slice components   LV 1 everywhere; RV 2 in 3 studies; Myo 3 in 3 (all refused anyway)
                               so LV 1, RV 2, Myo 2. A single limit of 2 for every label lets a
                               detached LV island through (819/819 studies).
        3-D stray fraction     99th pct <= 0.10       so threshold 0.15   (>99% GT pass)
        RV ESV < RV EDV        one expert mask (M&Ms) has RV EF -3.0% and is refused
    Counting 1-2 px annotation islands as components rejects 65% of the ground truth.

    The orchestrator routes on the violation names, and the H3 ablation counts them.
    """
    g = cfg.quantification.gate
    min_px = int(g.get("min_component_px", 10))
    max_stray = float(g.get("max_stray_fraction", 0.15))
    v: list[str] = []

    if not (g.lvef_min <= m.lvef_pct <= g.lvef_max):
        v.append("lvef_out_of_range")
    if not (g.rvef_min <= m.rv_ef_pct <= g.rvef_max):
        v.append("rvef_out_of_range")
    if g.require_esv_lt_edv and m.esv_ml >= m.edv_ml:
        v.append("esv_ge_edv")
    if g.require_esv_lt_edv and m.rv_esv_ml >= m.rv_edv_ml:
        v.append("rv_esv_ge_edv")

    max_parts = dict(g.max_components_per_slice)
    for phase, mask in (("ED", mask_ed), ("ES", mask_es)):
        for label, name in ((LV, "LV"), (MYO, "Myo"), (RV, "RV")):
            if n_components(mask, label, min_px) > max_parts[name]:
                v.append(f"multiple_components_{name}_{phase}")
            if stray_fraction(mask, label) > max_stray:
                v.append(f"disconnected_{name}_{phase}")
        if _lv_slice_gap(mask):
            v.append(f"lv_slice_discontinuity_{phase}")

    return GateResult(passed=not v, violations=v)


# Ground truth: the reference for every MAE in the study.
def run_groundtruth(cfg: Config) -> pd.DataFrame:
    """Measure every ground-truth subject and cache to artifacts/gt_measurements.parquet.

    Metadata comes from the live Subject, not manifest.parquet: a manifest built before
    data.normalise_vendor lists 'SIEMENS' and 'GE MEDICAL SYSTEMS' as distinct vendors, which
    splits the vendor strata.
    """
    rows = []
    for s in load_all(cfg):
        if not s.has_gt:
            continue
        m = measure(s.gt_ed, s.gt_es, s.spacing_mm, s.subject_id, cfg, source="groundtruth",
                    sex=s.sex, bsa_m2=s.bsa_m2)
        gr = gate(m, s.gt_ed, s.gt_es, cfg)
        rows.append(
            m.model_dump()
            | {
                "dataset": s.dataset,
                "split": s.split,
                "pathology": s.pathology,
                "vendor": s.vendor,
                "centre": s.centre,
                "field_strength": s.field_strength,
                "sex": s.sex,
                "spacing_mm": str(s.spacing_mm),
                "voxel_ml": s.voxel_ml,
                "gate_passed": gr.passed,
                "gate_violations": ";".join(gr.violations),
            }
        )
        if len(rows) % 100 == 0:
            log.info("  measured %d subjects", len(rows))

    df = pd.DataFrame(rows)
    out = artifacts(cfg) / "gt_measurements.parquet"
    df.to_parquet(out, index=False)
    log.info("ground truth: %d subjects -> %s", len(df), out)
    return df


# Printed summary for `python -m cmr.quantify`.
def _report(df: pd.DataFrame, cfg: Config) -> None:  # noqa: C901
    band = tuple(cfg.evaluation.boundary_band)
    pd.set_option("display.width", 120)

    print(f"\n{'=' * 78}\nGROUND-TRUTH MEASUREMENTS — {len(df)} subjects\n{'=' * 78}")
    print(df.groupby("dataset").size().to_string(), "\n")

    print("--- SANITY CHECK: DCM must eject less than NOR ---")
    for ds in ["ACDC", "MnMs"]:
        sub = df[df.dataset == ds]
        for path in ["DCM", "NOR"]:
            c = sub[sub.pathology == path]
            if len(c):
                print(f"  {ds:6s} {path:4s} n={len(c):3d}  mean LVEF = {c.lvef_pct.mean():5.2f}%")
    dcm = df[df.pathology == "DCM"].lvef_pct
    nor = df[df.pathology == "NOR"].lvef_pct
    ok = dcm.mean() < nor.mean()
    print(f"  POOLED DCM {dcm.mean():.2f}%  vs  NOR {nor.mean():.2f}%   -> {'PASS' if ok else 'FAIL'}")

    print(f"\n--- H2 SIZING: GT LVEF in [{band[0]}, {band[1]}]% ---")
    in_band = df[df.lvef_pct.between(*band)]
    for ds, n in in_band.groupby("dataset").size().items():
        tot = int((df.dataset == ds).sum())
        print(f"  {ds:6s} {n:4d} / {tot:4d}  ({100 * n / tot:4.1f}%)")
    print(f"  TOTAL  {len(in_band):4d} / {len(df):4d}  ({100 * len(in_band) / len(df):4.1f}%)")
    print(f"  of which near a cut-point (+/-{cfg.quantification.boundary_margin_pct}%): "
          f"{int(df.near_boundary.sum())}")

    print("\n--- DATA QUALITY: ESV >= EDV ---")
    bad = df[df.esv_ml >= df.edv_ml]
    print(f"  LV: {len(bad)} subject(s)")
    for _, r in bad.iterrows():
        print(f"    {r.dataset:6s} {r.subject_id:12s} EDV={r.edv_ml:7.2f} ESV={r.esv_ml:7.2f}")
    bad_rv = df[df.rv_esv_ml >= df.rv_edv_ml]
    print(f"  RV: {len(bad_rv)} subject(s)")
    for _, r in bad_rv.iterrows():
        print(f"    {r.dataset:6s} {r.subject_id:12s} "
              f"RV EDV={r.rv_edv_ml:7.2f} RV ESV={r.rv_esv_ml:7.2f}")

    print("\n--- GATE on GROUND TRUTH (these masks are the reference standard) ---")
    print(f"  passed: {int(df.gate_passed.sum())} / {len(df)}")
    viol = df[~df.gate_passed].gate_violations.str.split(";").explode().value_counts()
    print(viol.to_string() if len(viol) else "  (none)")

    print("\n--- LVEF by pathology ---")
    g = df.groupby(["dataset", "pathology"]).lvef_pct.agg(["count", "mean", "std", "min", "max"])
    print(g.round(1).to_string())

    print("\n--- LVEF category ---")
    print(pd.crosstab(df.dataset, df.lvef_category).to_string())
    print("\n  overall:", df.lvef_category.value_counts().to_dict())
    print()


def main() -> None:
    from . import config

    cfg = config.load()
    out = artifacts(cfg) / "gt_measurements.parquet"
    df = pd.read_parquet(out) if out.exists() else run_groundtruth(cfg)
    _report(df, cfg)


if __name__ == "__main__":
    main()
