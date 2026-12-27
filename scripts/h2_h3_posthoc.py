"""Post-hoc estimate of H2 and H3 from the traces of the `full` run (no new compute).

  H2  no_feedback differs from full only where a gate-passing first pass sat near an LVEF
      cut-point: full re-measured with TTA, no_feedback reports the first pass.
  H3  no_gate differs from full only where full refused: without the gate those are reported,
      with the first-pass value, or the TTA value when the first pass was near a cut-point.

Limitation: recorded measurements are replayed; segmentation and the LLM are not re-run, and the
non-TTA ensemble is assumed deterministic. The real no_feedback / no_gate runs are the check.

    .venv/bin/python scripts/h2_h3_posthoc.py [--run full_6a4ae6]
writes artifacts/eval/h2_h3_posthoc.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ART = Path(__file__).resolve().parents[1] / "artifacts"
LARGE_PP = 10.0  # |LVEF error| above this is "large" (about two SCMR inter-observer SDs)


def category(lvef: float) -> str:
    # ESC 2021 / AHA 2022 bands as in configs (reduced <= 40 < mildly reduced < 50 <= preserved)
    return "reduced" if lvef <= 40.0 else ("preserved" if lvef >= 50.0 else "mildly reduced")


def parse(trace: Path) -> dict:
    ev = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
    q = [e for e in ev if e["node"] == "quantify"]
    g = [e for e in ev if e["node"] == "gate"]
    nodes = [e["node"] for e in ev]
    first = q[0] if q else None
    second = q[1] if len(q) > 1 else None
    first_gate = g[0]["passed"] if g else False  # a label-order refusal never reaches the gate
    near0 = bool(first and first["near_boundary"])
    # what no_gate would report: the first pass, or its TTA re-measure when near a cut-point
    nogate = (second if (near0 and second) else first)
    return {
        "subject_id": trace.stem,
        "lvef0": first["lvef"] if first else np.nan,
        "lvef1": second["lvef"] if second else np.nan,
        "near0": near0,
        "gate0": bool(first_gate),
        "recompute": "recompute" in nodes,
        "recover": "recover" in nodes,
        "refused": "refuse" in nodes,
        "lvef_nogate": nogate["lvef"] if nogate else np.nan,
        # two consecutive TTA passes (recover after a TTA pass): did the second change anything?
        "tta_repeat": len(q) >= 3,
        "tta_repeat_same": len(q) >= 3 and q[-1]["lvef"] == q[-2]["lvef"]
        and q[-1]["descriptors"] == q[-2]["descriptors"],
    }


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """Exact McNemar on paired booleans (a = full correct, b = counterfactual correct)."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"full_only": only_a, "counterfactual_only": only_b,
            "p_exact": binomtest(only_a, n, 0.5).pvalue if n else 1.0}


def summarise(err: pd.Series, ok: pd.Series) -> dict:
    return {"n": int(len(err)), "lvef_mae": round(float(err.abs().mean()), 2),
            "lvef_median_ae": round(float(err.abs().median()), 2),
            "pct_large_error": round(100 * float((err.abs() > LARGE_PP).mean()), 1),
            "category_accuracy": round(100 * float(ok.mean()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full_6a4ae6")
    a = ap.parse_args()
    rd = ART / "runs" / a.run
    t = pd.DataFrame([parse(p) for p in sorted((rd / "traces").glob("*.jsonl"))])
    m = pd.read_parquet(rd / "measurements.parquet")[["subject_id", "dataset", "status", "lvef_pct"]]
    gt = pd.read_parquet(ART / "gt_measurements.parquet")[["subject_id", "lvef_pct"]]
    df = t.merge(m, on="subject_id").merge(gt.rename(columns={"lvef_pct": "gt_lvef"}), on="subject_id")
    df["gt_cat"] = df.gt_lvef.map(category)

    # self-checks: every study accounted for, and the trace replay agrees with the run's files
    assert len(df) == len(t) == len(m) == 830, (len(df), len(t), len(m))
    assert (df.refused == (df.status == "failed_segmentation")).all()
    assert np.allclose(df.lvef_pct.round(2), df.lvef1.fillna(df.lvef0).where(
        df.recompute | df.recover, df.lvef0), atol=0.011), "final LVEF != last quantify pass"
    assert set(df[df.recompute].gate0) == {True}  # recompute only follows a passing gate

    # H2: full (TTA re-measure) vs no_feedback (first pass), on the re-measured subjects
    r = df[df.recompute].copy()
    r["ok_full"] = r.lvef1.map(category) == r.gt_cat
    r["ok_nofb"] = r.lvef0.map(category) == r.gt_cat
    band = r[(r.gt_lvef >= 35) & (r.gt_lvef <= 55)]
    h2 = {
        "n_recomputed": int(len(r)),
        "recompute_then_refused": int(r.refused.sum()),  # passed first, failed after TTA
        "recompute_then_llm_error": int((r.status == "llm_error").sum()),
        "full_tta": summarise(r.lvef1 - r.gt_lvef, r.ok_full),
        "no_feedback_first_pass": summarise(r.lvef0 - r.gt_lvef, r.ok_nofb),
        "category_mcnemar": mcnemar(r.ok_full, r.ok_nofb),
        "category_changed_by_tta": int((r.lvef0.map(category) != r.lvef1.map(category)).sum()),
        "in_h2_band_35_55": {"n": int(len(band)),
                             "full_tta_acc": round(100 * float(band.ok_full.mean()), 1) if len(band) else None,
                             "no_feedback_acc": round(100 * float(band.ok_nofb.mean()), 1) if len(band) else None},
        "subjects_refused_only_because_of_tta": sorted(r[r.refused].subject_id.tolist()),
    }

    # H3: what the gate withheld. no_gate would report these values.
    f = df[df.refused].copy()
    acc = df[df.status == "ok"].copy()
    f["ok"] = f.lvef_nogate.map(category) == f.gt_cat
    acc["ok"] = acc.lvef_pct.map(category) == acc.gt_cat
    first_fail = df[~df.gate0]
    large0 = (df.lvef0 - df.gt_lvef).abs() > LARGE_PP
    wrong0 = df.lvef0.map(category) != df.gt_cat
    bad0 = large0 | wrong0
    caught = ~df.gate0
    h3 = {
        "n_refused": int(len(f)),
        "refused_failed_first_gate": int((~f.gate0).sum()),
        "refused_after_passing_first_gate": int(f.gate0.sum()),
        "refused_by_dataset": f.dataset.value_counts().to_dict(),
        "withheld_reports_as_no_gate_would_write_them": summarise(f.lvef_nogate - f.gt_lvef, f.ok),
        "emitted_reports_full": summarise(acc.lvef_pct - acc.gt_lvef, acc.ok),
        "first_pass_gate_as_detector": {
            "definition": f"bad = |LVEF error| > {LARGE_PP} pp OR wrong LVEF category, first pass",
            "n_bad": int(bad0.sum()), "n_flagged": int(caught.sum()),
            "sensitivity": round(100 * float((caught & bad0).sum() / max(bad0.sum(), 1)), 1),
            "specificity": round(100 * float((~caught & ~bad0).sum() / max((~bad0).sum(), 1)), 1),
            "ppv": round(100 * float((caught & bad0).sum() / max(caught.sum(), 1)), 1),
            "bad_rate_flagged": round(100 * float(bad0[caught].mean()), 1),
            "bad_rate_passed": round(100 * float(bad0[~caught].mean()), 1),
        },
        "first_gate_failures": int(len(first_fail)),
        # failed the first gate, passed after the TTA retry (`recover`) and were reported
        "rescued_by_tta_retry": int(((~df.gate0) & (df.status != "failed_segmentation")).sum()),
        "rescued_reported": summarise(*(lambda x: (x.lvef_pct - x.gt_lvef,
                                                    x.lvef_pct.map(category) == x.gt_cat))(
            df[(~df.gate0) & (df.status == "ok")])),
    }
    # study flow and the clinical-validity endpoint (LVEF category vs expert-mask category)
    df["path"] = np.select(
        [df.gate0 & ~df.recompute, ~df.gate0 & ~df.refused, df.recompute & ~df.refused,
         df.recompute & df.refused, ~df.gate0 & df.refused],
        ["accepted_first_pass", "rescued_by_tta_retry", "remeasured_reported",
         "remeasured_then_refused", "never_passed_refused"], "other")
    df["ok0"] = df.lvef0.map(category) == df.gt_cat
    df["okf"] = df.lvef_pct.map(category) == df.gt_cat
    flow = {k: {"n": int(len(g)), "correct_first_pass": int(g.ok0.sum()), "correct_final": int(g.okf.sum()),
                "median_abs_err_first_pass": round(float((g.lvef0 - g.gt_lvef).abs().median()), 1)}
            for k, g in df.groupby("path")}
    gen = df[~df.refused]  # reached report generation (includes the 7 report-level refusals)
    cats = ["reduced", "mildly reduced", "preserved"]
    pred, ref = gen.lvef_pct.map(category), gen.gt_cat
    conf = pd.crosstab(ref, pred).reindex(index=cats, columns=cats, fill_value=0)
    po = float(np.trace(conf.values)) / len(gen)
    pe = float((conf.sum(axis=1).values * conf.sum(axis=0).values).sum()) / len(gen) ** 2
    rep = df[df.tta_repeat]
    endpoint = {"reached_generation": int(len(gen)), "category_agree": int((pred == ref).sum()),
                "category_agree_pct": round(100 * po, 1), "cohen_kappa": round((po - pe) / (1 - pe), 2),
                "confusion_rows_expert_cols_reported": {r: conf.loc[r].to_dict() for r in cats},
                "first_pass_agree_all_830": int(df.ok0.sum()),
                "second_tta_retry_identical": f"{int(rep.tta_repeat_same.sum())}/{len(rep)}"}
    assert sum(v["n"] for v in flow.values()) == 830 and "other" not in flow

    # Borderline reporting (proposed v2 rule, pre-specified from the literature, not tuned).
    # Bhuva et al. 2019 (Circ Cardiovasc Imaging, doi 10.1161/CIRCIMAGING.119.009214): expert
    # scan-rescan LVEF coefficient of variation 6.1%. A value within k scan-rescan SDs of a cut-point
    # (SD = 0.061 x cut) cannot be assigned a category with confidence, so it is reported as borderline.
    def borderline_stats(k: float) -> dict:
        lv = gen.lvef_pct
        bl = ((lv - 40).abs() < k * 0.061 * 40) | ((lv - 50).abs() < k * 0.061 * 50)
        ok = pred == ref
        per = {ds: {"definite": int((~bl & (gen.dataset == ds)).sum()),
                    "definite_correct": int((~bl & ok & (gen.dataset == ds)).sum())}
               for ds in ("ACDC", "MnMs", "MnMs2")}
        return {"k_sd": k, "borderline": int(bl.sum()), "borderline_pct": round(100 * float(bl.mean()), 1),
                "errors_in_borderline": int((bl & ~ok).sum()), "definite": int((~bl).sum()),
                "definite_correct": int((~bl & ok).sum()),
                "definite_accuracy_pct": round(100 * float(ok[~bl].mean()), 1), "by_dataset": per}
    endpoint["by_dataset"] = {ds: {"n": int((gen.dataset == ds).sum()),
                                   "agree": int(((pred == ref) & (gen.dataset == ds)).sum())}
                              for ds in ("ACDC", "MnMs", "MnMs2")}
    endpoint["borderline_1sd"] = borderline_stats(1.0)
    endpoint["borderline_1p96sd"] = borderline_stats(1.96)

    # the real ablation rows, when pulled: does the replay predict them?
    def confirm(run: str, predicted: str, subset: pd.Series) -> dict | None:
        p = ART / "runs" / run / "measurements.parquet"
        if not p.exists():
            return None
        real = pd.read_parquet(p)[["subject_id", "lvef_pct", "status"]].rename(
            columns={"lvef_pct": "real_lvef", "status": "real_status"})
        x = df.merge(real, on="subject_id")
        assert len(x) == 830, len(x)
        diff = (x.real_lvef - x[predicted]).abs()
        s = x[subset.values]
        ok = s.real_lvef.map(category) == s.gt_cat
        return {"run": run, "replay_max_abs_diff_pp": round(float(diff.max()), 4),
                "replay_match_within_0p01": f"{int((diff < 0.01).sum())}/830",
                "status_counts": x.real_status.value_counts().to_dict(),
                "subset": summarise(s.real_lvef - s.gt_lvef, ok)}
    # no_feedback differs from full only where full re-measured near a cut-point (first pass kept);
    # the TTA retry after a failed gate is still on in that row, so elsewhere it equals full.
    df["lvef_nofb"] = df.lvef0.where(df.recompute, df.lvef_pct)
    real_rows = {"no_gate": confirm("no_gate_9e8a69", "lvef_nogate", df.refused),
                 "no_feedback": confirm("no_feedback_30bd50", "lvef_nofb", df.recompute)}

    out = {"run": a.run, "large_error_pp": LARGE_PP, "H2_feedback": h2, "H3_gate": h3,
           "study_flow": flow, "clinical_validity_endpoint": endpoint, "real_rows": real_rows,
           "note": "Replayed from recorded traces; `real_rows` checks the replay against the real "
                   "ablation runs (HPC jobs 495245 no_gate, 495246 no_feedback) once pulled."}
    dest = ART / "eval" / "h2_h3_posthoc.json"
    dest.write_text(json.dumps(out, indent=2, default=int))
    # per-study table for the figures
    df.rename(columns={"lvef_pct": "lvef_final"})[[
        "subject_id", "dataset", "status", "gate0", "near0", "recompute", "recover", "refused",
        "lvef0", "lvef1", "lvef_nogate", "lvef_final", "gt_lvef"]].to_parquet(
        dest.with_name("h2_h3_posthoc_subjects.parquet"), index=False)
    print(json.dumps(out, indent=2, default=int))


if __name__ == "__main__":
    main()
