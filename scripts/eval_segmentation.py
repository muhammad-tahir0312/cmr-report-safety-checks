"""Evaluate saved CineMA masks on both phases; report ACDC training and test separately.

Run on a Slurm CPU node after all batch segmentation jobs finish:
    python scripts/eval_segmentation.py --config-file configs/hpc.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmr import config, data, seg  # noqa: E402
from cmr.checks import assert_canonical  # noqa: E402
from cmr.cli import _git_sha  # noqa: E402
from cmr.eval import segmentation_metrics  # noqa: E402
from cmr.quantify import gate, measure  # noqa: E402

DATASETS = ("ACDC", "MnMs", "MnMs2")


def evaluate(cfg: config.Config, development: set[tuple[str, str]] | None = None,
             datasets: tuple[str, ...] = DATASETS) -> pd.DataFrame:
    rows = []
    for s in data.load_all(cfg, datasets):
        if not s.has_gt:
            continue
        row = {"subject_id": s.subject_id, "dataset": s.dataset, "split": s.split,
               "pathology": s.pathology, "vendor": s.vendor, "centre": s.centre,
               "crop_development": None if development is None else
                   (s.dataset, s.subject_id) in development}
        try:
            ed, es = seg.load_mask(cfg, s.dataset, s.subject_id, cfg.segmentation.checkpoint)
        except FileNotFoundError:
            rows.append(row | {"status": "missing"})
            continue
        try:
            for phase, pred, truth in (("ED", ed, s.gt_ed), ("ES", es, s.gt_es)):
                if pred.shape != truth.shape:
                    raise ValueError(f"{phase}: predicted {pred.shape}, reference {truth.shape}")
                assert_canonical(pred, f"{s.dataset}/{s.subject_id}/{phase}")
                row.update({f"{k}_{phase}": v for k, v in
                            segmentation_metrics(pred, truth, s.spacing_mm).items()})
            args = (s.spacing_mm, s.subject_id, cfg)
            kwargs = {"sex": s.sex, "bsa_m2": s.bsa_m2}
            truth = measure(s.gt_ed, s.gt_es, *args, source="groundtruth", **kwargs)
            pred = measure(ed, es, *args, source="predicted", **kwargs)
            verdict = gate(pred, ed, es, cfg)
            row |= {"status": "ok", "gate_passed": verdict.passed,
                    "gate_violations": ";".join(verdict.violations),
                    "lvef_err": pred.lvef_pct - truth.lvef_pct,
                    "rvef_err": pred.rv_ef_pct - truth.rv_ef_pct,
                    "category_agrees": pred.lvef_category == truth.lvef_category}
        except Exception as e:  # noqa: BLE001 — preserve every failed study in the denominator
            row |= {"status": "error", "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"evaluated {len(rows)} studies", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-file")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = ap.parse_args()
    cfg = config.load(args.config_file)
    datasets = tuple(sorted(set(args.datasets)))
    suffix = "" if set(datasets) == set(DATASETS) else "_" + "_".join(datasets)
    out = config.artifacts(cfg, "eval") / f"segmentation_twopass{suffix}.parquet"
    diagnostic = Path(cfg.paths.artifacts) / "eval" / "diag_cinema_input.parquet"
    development = None
    if diagnostic.exists():
        diagnostic_rows = pd.read_parquet(diagnostic)
        development = set(zip(diagnostic_rows.dataset, diagnostic_rows.subject_id, strict=True))
    df = evaluate(cfg, development, datasets)
    df.to_parquet(out, index=False)
    provenance = {"git_sha": _git_sha(), "completed_at": datetime.now().astimezone().isoformat(),
                  "segmentation": dict(cfg.segmentation), "datasets": list(datasets), "n_studies": len(df),
                  "status_counts": df.status.value_counts().to_dict(),
                  "crop_development_source": str(diagnostic) if development is not None else None,
                  "crop_development_studies": len(development) if development is not None else None,
                  "crop_development_evaluated_studies": int(df.crop_development.sum()) if development is not None else None}
    out.with_suffix(".json").write_text(json.dumps(provenance, indent=2))
    df["cohort"] = np.where(df.dataset == "ACDC", "ACDC-" + df.split, df.dataset)
    valid = df[df.status == "ok"]
    cols = [c for c in valid if c.startswith(("dice_", "hd95_"))]
    print(json.dumps(provenance, indent=2))
    if len(valid):
        print(valid.groupby("cohort")[cols].mean().round(4).to_string())
        if development is not None:
            print(valid.groupby(["cohort", "crop_development"])[cols].mean().round(4).to_string())
        print(valid.groupby("cohort").agg(n=("subject_id", "size"),
              lvef_mae=("lvef_err", lambda x: x.abs().mean()),
              rvef_mae=("rvef_err", lambda x: x.abs().mean()),
              category_agreement=("category_agrees", "mean"), gate_pass=("gate_passed", "mean")))
    print(out)


if __name__ == "__main__":
    main()
