"""Post-hoc cohort-overlap and source-ARV sensitivity, protocol 20261021-v1.

Writes only inside analysis/. Reads frozen artifacts only: no model calls, production remapping, or primary
result replacement. Cohort restrictions avoid documented reuse groups; they do
not establish participant identity. Run from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
PAPER = Path(__file__).resolve().parents[1]
import results as R  # noqa: E402
from results import (  # noqa: E402
    INVARIANTS,
    PAIRS,
    Numbers,
    _jsonl,
    _raw,
    complete_cohort,
    mcnemar,
)

from cmr import config  # noqa: E402
from cmr.eval import canonical_pathology, normalise_diagnosis  # noqa: E402

VERSION = "20261021-v1"


def cohort_subsets(gt: pd.DataFrame) -> dict[str, set[str]]:
    """Drop the source-documented reuse categories; no identity links are asserted."""
    overlap = (gt.dataset == "MnMs2") & gt.pathology.isin(["LV", "HCM", "NOR"])
    return {
        "all": set(gt.subject_id),
        "exclude_reuse_groups": set(gt.loc[~overlap, "subject_id"]),
        "exclude_mnms2": set(gt.loc[gt.dataset != "MnMs2", "subject_id"]),
        "exclude_mnms": set(gt.loc[gt.dataset != "MnMs", "subject_id"]),
    }


def pathology_score(gt: pd.DataFrame, predictions: dict, protocol: str) -> dict:
    if protocol not in {"legacy", "source_arv", "exclude_arv"}:
        raise ValueError(protocol)
    rows = gt.copy()
    target = (rows.dataset == "MnMs") & (rows.pathology == "ARV")
    rows["truth"] = [
        canonical_pathology(ds, label)
        for ds, label in zip(rows.dataset, rows.pathology, strict=True)
    ]
    if protocol == "source_arv":
        # Only source-label meaning changes. Explicit ARVC predictions remain ARV:
        # a specific disease claim is not silently credited as generic RV abnormality.
        rows.loc[target, "truth"] = "RV_ABN"
    if protocol == "exclude_arv":
        rows = rows.loc[~target]
    scored = rows.loc[rows.truth.notna() & (rows.truth != "OTHER")].copy()
    emitted = scored.subject_id.isin(predictions)
    correct = emitted & (scored.subject_id.map(predictions) == scored.truth)
    return {
        "scored": len(scored),
        "emitted": int(emitted.sum()),
        "correct": int(correct.sum()),
        "emitted_agreement_pct": float(100 * correct.sum() / emitted.sum())
        if emitted.any()
        else None,
        "correct_and_emitted_pct": float(100 * correct.mean()) if len(scored) else None,
    }


def ratio_ci(values, n_boot=10_000) -> dict:
    x = np.asarray(values, float)
    if not len(x):
        return {"reports": 0}
    assert np.all(x[:, 1] > 0)
    rng = np.random.default_rng(0)
    samples = []
    # Batched to limit memory. The bootstrap resamples studies; it is not clustered by participant.
    for start in range(0, n_boot, 250):
        idx = rng.integers(0, len(x), size=(min(250, n_boot - start), len(x)))
        totals = x[idx].sum(axis=1)
        samples.extend(totals[:, 0] / totals[:, 1])
    total = x.sum(axis=0)
    bounds = 100 * np.quantile(samples, [0.025, 0.975])
    return {
        "reports": len(x),
        "supported_sentences": int(total[0]),
        "cited_sentences": int(total[1]),
        "pct": float(100 * total[0] / total[1]),
        "ci_pct": bounds.tolist(),
    }


def analyze(art: Path, base: config.Config) -> tuple[dict, dict]:
    paths = [
        art / "manifest.parquet",
        art / "gt_measurements.parquet",
        ROOT / "cmr/eval.py",
        PAPER / "tools/results.py",
        PAPER / "tools/rule.py",
        Path(__file__),
    ]
    gt = pd.read_parquet(art / "gt_measurements.parquet")
    manifest = pd.read_parquet(art / "manifest.parquet")
    assert len(gt) == 830 and gt.subject_id.is_unique
    assert set(gt.subject_id) == set(manifest.subject_id)
    groups = cohort_subsets(gt)
    assert {k: len(v) for k, v in groups.items()} == {
        "all": 830,
        "exclude_reuse_groups": 635,
        "exclude_mnms2": 470,
        "exclude_mnms": 510,
    }
    inputs = {}
    for name in dict.fromkeys(name for pair in PAIRS for name in pair):
        rd = art / "runs" / config.load_experiment(name, base).config_id
        assert complete_cohort(rd, groups["all"]), f"Incomplete run: {rd}"
        paths.extend(
            rd / f
            for f in [
                "measurements.parquet",
                "enforcement.jsonl",
                "reports.jsonl",
                "attribution.jsonl",
                "failures.jsonl",
            ]
            if (rd / f).exists()
        )
        records = R.enforcement(rd, R.RULE)
        reports = _jsonl(rd / "reports.jsonl")
        predictions = {
            r["subject_id"]: normalise_diagnosis(r.get("impression") or r.get("findings", ""))
            for r in reports
        }
        assert len(predictions) == len(reports)
        raw = {r["subject_id"]: bool(_raw(r) & set(INVARIANTS)) for r in records if r["attempts"]}
        assert set(raw) <= groups["all"]
        # Same joint sentence grouping as the primary support endpoint.
        sentences = {}
        for r in _jsonl(rd / "attribution.jsonl"):
            key = (r["subject_id"], r["sentence"])
            assert key not in sentences or sentences[key] == r["joint"]
            sentences[key] = r["joint"]
        by_report = {}
        for (sid, _), grade in sentences.items():
            total = by_report.setdefault(sid, [0, 0])
            total[0] += grade == "full"
            total[1] += 1
        inputs[name] = {
            "run": rd.name,
            "raw": raw,
            "predictions": predictions,
            "support": by_report,
        }
    results = {}
    macros = {}
    baseline = json.loads((PAPER / f"generated/{R.RULE}_rule/numbers.json").read_text())["numbers"]
    for cohort, ids in groups.items():
        num = Numbers()
        pathology = {}
        support = {}
        selected = gt.loc[gt.subject_id.isin(ids)]
        for name, data in inputs.items():
            raw = {s: v for s, v in data["raw"].items() if s in ids}
            num.prop(f"{name}.raw.any", list(raw.values()))
            pathology[name] = {
                mode: pathology_score(selected, data["predictions"], mode)
                for mode in ("legacy", "source_arv", "exclude_arv")
            }
            pathology[name]["arv_only"] = {
                mode: pathology_score(
                    selected.loc[(selected.dataset == "MnMs") & (selected.pathology == "ARV")],
                    data["predictions"],
                    mode,
                )
                for mode in ("legacy", "source_arv")
            }
            support[name] = ratio_ci(
                [v for sid, v in sorted(data["support"].items()) if sid in ids]
            )
        for a, b in PAIRS:
            ra = {s: v for s, v in inputs[a]["raw"].items() if s in ids}
            rb = {s: v for s, v in inputs[b]["raw"].items() if s in ids}
            mcnemar(num, a, b, ra, rb)
        if cohort == "all":
            for key, value in num.items():
                assert str(value) == str(baseline[key]), f"Primary replay mismatch: {key}"
            for name, scores in pathology.items():
                for key, value in [
                    ("n", scores["legacy"]["correct"]),
                    ("of", scores["legacy"]["scored"]),
                ]:
                    assert int(baseline[f"{name}.pathology.correct_and_emitted.{key}"]) == value
            for name, score in support.items():
                if score["reports"]:
                    assert score["supported_sentences"] == int(baseline[f"{name}.support.full.n"])
                    assert score["cited_sentences"] == int(baseline[f"{name}.support.full.of"])
        results[cohort] = {
            "records": len(ids),
            "counts_by_dataset": selected.dataset.value_counts().to_dict(),
            "numbers": num,
            "pathology": pathology,
            "full_support": support,
        }
        macros[f"sensitivity.{cohort}.n"] = len(ids)
        macros.update({f"sensitivity.{cohort}.{k}": v for k, v in num.items()})
        gt_support = [
            score["pct"]
            for name, score in support.items()
            if name.startswith("gt_rag") and score["reports"]
        ]
        macros[f"sensitivity.{cohort}.support.min.pct"] = f"{min(gt_support):.1f}"
        macros[f"sensitivity.{cohort}.support.max.pct"] = f"{max(gt_support):.1f}"
    # Exact derived-measurement equality is candidate evidence only, never an ID key.
    features = ["edv_ml", "esv_ml", "rv_edv_ml", "rv_esv_ml", "lv_mass_g"]
    candidates = gt[gt.dataset == "MnMs"].merge(
        gt[gt.dataset == "MnMs2"], on=features, suffixes=("_a", "_b")
    )
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result = {
        "protocol": VERSION,
        "post_hoc": True,
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": 0,
        "identity_linkage_verified": False,
        "raw_dataset_roots_available": {
            k: Path(base.paths[k]).exists() for k in ("mnms", "mnms2")
        },
        "scope": "Paired first-draft flags, full cited-sentence support and secondary pathology label agreement; not every published endpoint.",
        "source": "https://academic.oup.com/ehjdh/article/4/5/370/7223886#Table1",
        "source_arv_rule": "Only truth for MnMs/ARV becomes RV_ABN. Keep the frozen text matcher and explicit arrhythmogenic predictions distinct. A second variant excludes all 15 MnMs/ARV records.",
        "measurement_match_candidates_not_verified_identities": len(candidates),
        "input_sha256": hashes,
        "runs": {k: v["run"] for k, v in inputs.items()},
        "cohorts": results,
    }
    for name, scores in results["all"]["pathology"].items():
        for mode, score in scores.items():
            if mode == "arv_only":
                continue
            for key, value in score.items():
                if value is not None:
                    macros[f"sensitivity.arv.{name}.{mode}.{key}"] = (
                        f"{value:.1f}" if key.endswith("pct") else value
                    )
    gains = [
        scores["source_arv"]["correct"] - scores["legacy"]["correct"]
        for scores in results["all"]["pathology"].values()
    ]
    macros["sensitivity.arv.records"] = int(
        ((gt.dataset == "MnMs") & (gt.pathology == "ARV")).sum()
    )
    macros["sensitivity.arv.gain.min"] = min(gains)
    macros["sensitivity.arv.gain.max"] = max(gains)
    macros["sensitivity.overlap.excluded"] = len(groups["all"] - groups["exclude_reuse_groups"])
    return result, macros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--config-file")
    parser.add_argument("--rule", choices=R.RULES, default="corrected")
    args = parser.parse_args()
    R.RULE = args.rule
    result, macros = analyze(args.artifacts, config.load(args.config_file))
    result["hypertrophy_rule"] = args.rule
    out = PAPER / "generated" / f"{args.rule}_rule"
    (out / "sensitivity.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "sensitivity.tex").write_text(
        f"% GENERATED by analysis/tools/sensitivity.py --rule {args.rule}; post-hoc {VERSION}\n"
        + "\n".join(rf"\expandafter\def\csname cmr@res@{key}\endcsname{{{value}}}"
                    for key, value in sorted(macros.items())) + "\n")
    print(f"{args.rule}: replay of numbers.json verified; {len(macros)} values -> {out}")


if __name__ == "__main__":
    main()
