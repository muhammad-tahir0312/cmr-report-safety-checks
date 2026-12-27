"""Cross-dataset intervals, sex metadata, cited-passage counts and the saved gate analysis.

    python analysis/tools/transfer.py --config-file configs/hpc.yaml

The EF mean absolute error by dataset gets percentile bootstrap intervals (10,000 study resamples,
seed 0), and every mean is asserted equal to the one results.py wrote. Writes
generated/corrected_rule/transfer.{json,tex}.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import results as R

from cmr import config

ART = R.REPO / "artifacts"
OUT = R.PAPER / "generated" / "corrected_rule"
MEASURES = ["edv_ml", "esv_ml", "sv_ml", "lvef_pct", "lv_mass_g", "max_wall_mm", "rv_edv_ml", "rv_esv_ml", "rv_ef_pct",
            "bsa_m2", "edv_ml_m2", "esv_ml_m2", "sv_ml_m2", "lv_mass_g_m2", "rv_edv_ml_m2", "rv_esv_ml_m2"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config-file")
    base = config.load(ap.parse_args().config_file)
    numbers = json.loads((OUT / "numbers.json").read_text())["numbers"]
    num: dict[str, object] = {}

    df = pd.read_parquet(ART / "eval/segmentation_twopass.parquet")
    df["cohort"] = np.where(df.dataset == "ACDC", "ACDC-" + df.split, df.dataset)
    for name, g in df[df.status == "ok"].groupby("cohort"):
        for chamber in ("lv", "rv"):
            err = g[f"{chamber}ef_err"].abs().to_numpy()
            key = f"transfer.{name}.{chamber}ef"
            assert np.isfinite(err).all()
            assert f"{err.mean():.2f}" == numbers[f"segmentation.{name}.{chamber}ef.mae"]
            idx = np.random.default_rng(0).integers(0, len(err), size=(10_000, len(err)))
            lo, hi = np.quantile(err[idx].mean(axis=1), [0.025, 0.975])
            num[f"{key}.mae"], num[f"{key}.lo"], num[f"{key}.hi"] = (f"{v:.1f}" for v in (err.mean(), lo, hi))

    sex = pd.read_parquet(ART / "manifest.parquet").sex
    num["cohort.sex.F"], num["cohort.sex.M"] = int((sex == "F").sum()), int((sex == "M").sum())
    num["cohort.sex.missing"] = int(sex.isna().sum())

    # Measurement summary by dataset, and scan spacing (supplement, checklist items 6 and 9).
    gt = pd.read_parquet(ART / "gt_measurements.parquet")
    for ds, g in gt.groupby("dataset"):
        for m in MEASURES:
            v, d = g[m].dropna(), 2 if m == "bsa_m2" else 1
            num[f"measure.{ds}.{m}.n"] = len(v)
            if len(v):
                num |= {f"measure.{ds}.{m}.{s}": f"{x:.{d}f}" for s, x in
                        (("mean", v.mean()), ("sd", v.std()), ("min", v.min()), ("max", v.max()))}
    extreme = gt[(gt.rv_ef_pct < 0) | (gt.rv_esv_ml > 400)]
    assert not extreme.gate_passed.any()
    num["measure.extreme.n"] = len(extreme)
    for ds, g in pd.read_parquet(ART / "manifest.parquet").groupby("dataset"):
        num |= {f"scan.{ds}.{c}.{s}": f"{getattr(g[c], s)():.1f}" for c in ("sx", "sz") for s in ("mean", "min", "max")}

    # Age: only the M&Ms release file has it.
    info = pd.read_csv(ART / "metadata/mnms.csv").set_index("External code")
    age = info.loc[gt[gt.dataset == "MnMs"].subject_id, "Age"].dropna()
    num |= {"cohort.age.n": len(age), "cohort.age.mean": f"{age.mean():.1f}", "cohort.age.sd": f"{age.std():.1f}",
            "cohort.age.min": f"{age.min():.0f}", "cohort.age.max": f"{age.max():.0f}", "cohort.age.minors": int((age < 18).sum())}

    # Writing time over all runs: every draft and repair of a report, not retrieval or grading.
    seconds = [e["latency_s"] for pair in R.PAIRS for x in pair
               for e in R._jsonl(ART / "runs" / config.load_experiment(x, base).config_id / "enforcement.jsonl")]
    num["compute.reports"], num["compute.hours"] = f"{len(seconds):,}", f"{sum(seconds) / 3600:.1f}"

    passages, sources = set(), set()
    for a, _ in R.PAIRS:
        for r in R._jsonl(ART / "runs" / config.load_experiment(a, base).config_id / "reports.jsonl"):
            passages |= {c["chunk_id"] for c in r["citations"]}
            sources |= {c["source"] for c in r["citations"]}
    num["cited.passages"], num["cited.documents"] = len(passages), len(sources)

    h = json.loads((ART / "eval/h2_h3_posthoc.json").read_text())
    assert h["run"] == config.load_experiment("full", base).config_id
    g, c = h["H3_gate"], h["clinical_validity_endpoint"]
    d = g["first_pass_gate_as_detector"]
    assert g["n_refused"] == numbers["full.refused.gate"] and c["reached_generation"] == numbers["full.raw.any.of"]
    num |= {
        "gatecheck.withheld.mae": f"{g['withheld_reports_as_no_gate_would_write_them']['lvef_mae']:.1f}",
        "gatecheck.emitted.mae": f"{g['emitted_reports_full']['lvef_mae']:.1f}",
        "gatecheck.sensitivity": d["sensitivity"], "gatecheck.specificity": d["specificity"],
        "gatecheck.bad.n": d["n_bad"], "gatecheck.flagged.n": d["n_flagged"],
        "gatecheck.agree.n": c["category_agree"], "gatecheck.agree.of": c["reached_generation"],
        "gatecheck.wrong.n": c["reached_generation"] - c["category_agree"],
    }
    lo, hi = R.clopper_pearson(c["category_agree"], c["reached_generation"])
    num["gatecheck.agree.pct"], num["gatecheck.agree.lo"], num["gatecheck.agree.hi"] = (
        f"{100 * v:.1f}" for v in (c["category_agree"] / c["reached_generation"], lo, hi))

    (OUT / "transfer.json").write_text(json.dumps(num, indent=2) + "\n")
    (OUT / "transfer.tex").write_text("% GENERATED by analysis/tools/transfer.py\n" + "\n".join(
        rf"\expandafter\def\csname cmr@res@{k}\endcsname{{{v}}}" for k, v in sorted(num.items())) + "\n")
    print(json.dumps(num, indent=1))


if __name__ == "__main__":
    main()
