"""Every reported number, counted from saved runs, under a chosen version of the safety rules (rule.py).

    python analysis/tools/results.py --rule published   # the rule as run
    python analysis/tools/results.py --rule corrected   # used in the paper

Only first-draft flags (raw.*, first_full.*, *_vs_*) depend on the rule. Enforcement outcomes and
citation support are always as run: the repair prompts were sent under the published rule.

The text writes \\res{gt_rag.raw.any.pct}; numbers.tex defines every key, so a number this script
did not produce stops the LaTeX build.

Only run directories whose config_id matches the current experiments.yaml and config are read;
others are skipped by name.

Sources, per key prefix:
    cohort.*, gate.gt.*        artifacts/gt_measurements.parquet
    corpus.*                   artifacts/corpus/chunks.jsonl
    <experiment>.*             artifacts/runs/<config_id>/ (measurements, reports, enforcement,
                               failures); `raw.*` is RQ1 (attempts[0], before any repair),
                               `outcome.*` is RQ2; `.ACDC`/`.MnMs`/`.MnMs2` suffixes per dataset
    <a>_vs_<b>.*               McNemar's exact test on the same studies (PAIRS below)
    corruption.<type>.<sev>.*  artifacts/runs/<corruption id>/corruption.parquet (RQ4)
    <experiment>.support.*     artifacts/runs/<config_id>/attribution.jsonl (RQ3, cmr attribute)

Report-level proportions are percentages with an exact 95% Clopper-Pearson interval (`.lo`, `.hi`),
not a percentile bootstrap, which gives [0.0, 0.0] for 0/819 (exact: [0.0, 0.45]) and cannot see
past the sample when an event is rare. Citation metrics use a study-cluster bootstrap: citations
and sentences from the same report remain together.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import beta, binomtest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rule import RULES, attempt_violations, enforcement  # noqa: E402

from cmr import config  # noqa: E402
from cmr.eval import canonical_pathology, normalise_diagnosis  # noqa: E402
from cmr.guardrails import KINDS, kind  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
RULE = "corrected"
INVARIANTS = ["number", "citation", "category", "unseen_data"]
DATASETS = ["ACDC", "MnMs", "MnMs2"]
# Paired comparisons on the same studies: retrieval vs none, per model.
PAIRS = [("gt_rag", "gt_no_rag"), ("full", "no_rag")] + [(f"gt_rag_{m}", f"gt_no_rag_{m}")
                                     for m in ("qwen7b", "qwen72b", "gptoss120b", "qwen3_14b", "gemma4_12b")]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def complete_cohort(rd: Path, expected: set[str]) -> bool:
    """Aggregate files must account for every study before a run supplies paper numbers."""
    p = rd / "measurements.parquet"
    measured = pd.read_parquet(p).subject_id.tolist() if p.exists() else []
    failed = [r["subject_id"] for r in _jsonl(rd / "failures.jsonl")]
    ids = measured + failed
    return len(ids) == len(expected) and set(ids) == expected


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


class Numbers(dict):
    def prop(self, key: str, hits) -> None:
        """key.n, key.of, key.pct, key.lo, key.hi for a 0/1 array over studies."""
        x = np.asarray(hits, bool)
        k, n = int(x.sum()), len(x)
        self[f"{key}.n"], self[f"{key}.of"] = k, n
        if n == 0:
            return
        lo, hi = clopper_pearson(k, n)
        self[f"{key}.pct"], self[f"{key}.lo"], self[f"{key}.hi"] = (f"{100 * v:.1f}" for v in (k / n, lo, hi))

    def ratio(self, key: str, per_study: list[tuple[float, int]], n_boot: int = 10_000) -> None:
        """Citation metrics: bootstrap studies together, preserving within-report dependence."""
        x = np.asarray(per_study, float)
        if not len(x):
            return
        numerator, denominator = x.sum(axis=0)
        idx = np.random.default_rng(0).integers(0, len(x), size=(n_boot, len(x)))
        sampled = x[idx].sum(axis=1)
        lo, hi = np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])
        self[f"{key}.n"] = int(numerator) if numerator.is_integer() else numerator
        self[f"{key}.of"] = int(denominator)
        self[f"{key}.studies"] = len(x)
        self[f"{key}.pct"], self[f"{key}.lo"], self[f"{key}.hi"] = (
            f"{100 * v:.1f}" for v in (numerator / denominator, lo, hi))


def support(num: Numbers, name: str, rows: list[dict], datasets: dict[str, str]) -> None:
    """Full joint support, partial-credit support, and individual support are distinct."""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["subject_id"], []).append(row)
    score = {"full": 1.0, "partial": 0.5, "none": 0.0}
    num[f"{name}.support.reports"] = len(grouped)
    for suffix, ids in [("", list(grouped))] + [
        (f".{ds}", [s for s in grouped if datasets.get(s) == ds]) for ds in DATASETS
    ]:
        recall, full, precision = [], [], []
        for sid in ids:
            citations = grouped[sid]
            sentences = {r["sentence"]: r["joint"] for r in citations}
            recall.append((sum(score[v] for v in sentences.values()), len(sentences)))
            full.append((sum(v == "full" for v in sentences.values()), len(sentences)))
            precision.append((sum(r["alone"] != "none" for r in citations), len(citations)))
        for metric, values in (("recall", recall), ("full", full), ("precision", precision)):
            num.ratio(f"{name}.support.{metric}{suffix}", values)


def cohort(num: Numbers, art: Path) -> dict[str, str]:
    gt = pd.read_parquet(art / "gt_measurements.parquet")
    num["cohort.n"] = len(gt)
    for ds, g in gt.groupby("dataset"):
        num[f"cohort.n.{ds}"] = len(g)
        num[f"cohort.lvef.mean.{ds}"] = f"{g.lvef_pct.mean():.1f}"
        num[f"cohort.lvef.sd.{ds}"] = f"{g.lvef_pct.std():.1f}"
        num[f"cohort.indexed.n.{ds}"] = int(g.bsa_m2.notna().sum()) if "bsa_m2" in g else 0
        for field in ("split", "vendor", "pathology"):
            if field in g:
                for value, count in g[field].fillna("not_recorded").value_counts().items():
                    num[f"cohort.{field}.{ds}.{value}"] = int(count)
        num.prop(f"gate.gt.refused.{ds}", ~g.gate_passed.astype(bool))
    num["cohort.vendors"] = gt.vendor.dropna().nunique()
    num.prop("gate.gt.refused", ~gt.gate_passed.astype(bool))
    if "bsa_m2" in gt:
        num.prop("cohort.indexed", gt.bsa_m2.notna())
    return gt.set_index("subject_id").dataset.to_dict()


def supervised(num: Numbers, art: Path) -> None:
    p = art / "eval" / "supervised_reference.parquet"
    if not p.exists():
        return
    df = pd.read_parquet(p)
    for (ds, features, model), rows in df.groupby(["dataset", "feature_set", "model"]):
        key = f"reference.{ds}.{features}.{model}"
        num.prop(f"{key}.accuracy", rows.correct)
        num.prop(f"{key}.gate_passing_accuracy", rows.correct[rows.gate_passed])


def segmentation(num: Numbers, art: Path) -> None:
    """Saved-mask summaries keep unevaluable studies visible and ACDC splits separate."""
    path = art / "eval" / "segmentation_twopass.parquet"
    if not path.exists():
        return
    df = pd.read_parquet(path)
    if df.subject_id.duplicated().any():
        raise ValueError("duplicate studies in saved-mask evaluation")
    df["cohort"] = np.where(df.dataset == "ACDC", "ACDC-" + df.split, df.dataset)
    for cohort_name, cohort_rows in df.groupby("cohort"):
        subsets = [("", cohort_rows)]
        if "crop_development" in df and cohort_rows.crop_development.notna().all():
            subsets += [(".crop_development", cohort_rows[cohort_rows.crop_development.astype(bool)]),
                        (".crop_complement", cohort_rows[~cohort_rows.crop_development.astype(bool)])]
        for suffix, group in subsets:
            key = f"segmentation.{cohort_name}{suffix}"
            num[key + ".total"] = len(group)
            for status in ("ok", "missing", "error"):
                num[key + "." + status] = int((group.status == status).sum())
            valid = group[group.status == "ok"]
            if not len(valid):
                continue
            for col in valid:
                if col.startswith(("dice_", "hd95_")):
                    finite = valid[col][np.isfinite(valid[col])]
                    num[f"{key}.{col}.n"] = len(finite)
                    num[f"{key}.{col}.nonfinite"] = len(valid) - len(finite)
                    if len(finite):
                        num[f"{key}.{col}.mean"] = f"{finite.mean():.3f}"
                    if len(finite) > 1:
                        num[f"{key}.{col}.sd"] = f"{finite.std():.3f}"
            distances = [c for c in valid if c.startswith("hd95_") and "_mean_" not in c]
            if distances:
                undefined = ~np.isfinite(valid[distances])
                num[key + ".hd95_undefined_studies"] = int(undefined.any(axis=1).sum())
                num[key + ".hd95_undefined_values"] = int(undefined.to_numpy().sum())
            for chamber in ("lv", "rv"):
                num[f"{key}.{chamber}ef.mae"] = f"{valid[chamber + 'ef_err'].abs().mean():.2f}"
            num.prop(key + ".category_agreement", valid.category_agrees)
            num.prop(key + ".gate_pass", valid.gate_passed)


def corpus(num: Numbers, art: Path) -> None:
    ch = _jsonl(art / "corpus" / "chunks.jsonl")
    num["corpus.chunks"] = len(ch)
    num["corpus.documents"] = len({c["source_id"] for c in ch})
    num.prop("corpus.graded", [bool(c.get("class_of_recommendation") or c.get("level_of_evidence")) for c in ch])


def _raw(e: dict) -> set[str]:
    return {kind(v) for v in attempt_violations(e["attempts"][0], RULE)}


def _first_full(e: dict) -> set[str] | None:
    """Violations of the first draft that has an impression (RQ1 sensitivity analysis)."""
    for a in e["attempts"]:
        ks = {kind(v) for v in attempt_violations(a, RULE)}
        if "empty_impression" not in ks:
            return ks
    return None


def run(num: Numbers, name: str, rd: Path) -> dict[str, bool]:
    """All keys for one run. Returns subject -> raw draft broke an invariant (for PAIRS)."""
    m = pd.read_parquet(rd / "measurements.parquet") if (rd / "measurements.parquet").exists() \
        else pd.DataFrame(columns=["status"])
    fails, enf = _jsonl(rd / "failures.jsonl"), enforcement(rd, RULE)
    num[f"{name}.subjects"] = len(m) + len(fails)
    reports = _jsonl(rd / "reports.jsonl")
    num[f"{name}.reported"] = len(reports)
    num.prop(f"{name}.reports.cited", [bool(r.get("citations")) for r in reports])
    num.prop(f"{name}.reports.graded", [any(c.get("class_of_recommendation") or
                                          c.get("level_of_evidence") for c in r.get("citations", []))
                                      for r in reports])
    num[f"{name}.refused.gate"] = int((m.status == "failed_segmentation").sum())
    num[f"{name}.errored"] = len(fails)
    if {"dataset", "subject_id"}.issubset(m.columns):
        report_ids = {r["subject_id"] for r in reports}
        for ds in DATASETS:
            group = m[m.dataset == ds]
            ds_failures = sum(f.get("dataset") == ds for f in fails)
            num[f"{name}.subjects.{ds}"] = len(group) + ds_failures
            num[f"{name}.refused.gate.{ds}"] = int((group.status == "failed_segmentation").sum())
            num[f"{name}.errored.{ds}"] = ds_failures
            num[f"{name}.reported.{ds}"] = int(group.subject_id.isin(report_ids).sum())
    fidelities = _jsonl(rd / "fidelity.jsonl")
    if fidelities:
        if len(fidelities) != len(reports):
            raise ValueError(f"{name}: fidelity count does not match emitted reports")
        num.prop(f"{name}.emitted.number_violation", [bool(f.get("unsupported_numbers")) for f in fidelities])
        num.prop(f"{name}.emitted.citation_violation", [bool(f.get("dangling_citations")) for f in fidelities])
    if not enf:
        return {}
    inv = set(INVARIANTS)
    # RQ1: the first draft, before any repair. A record with no attempt (llm_error: never
    # schema-valid) has no draft to judge; it counts under outcome.llm_error, not as clean.
    judged = [e for e in enf if e["attempts"]]
    for suffix, rows in [("", judged)] + [(f".{ds}", [e for e in judged if e.get("dataset") == ds])
                                         for ds in DATASETS]:
        raw = [_raw(e) for e in rows]
        num.prop(f"{name}.raw.any{suffix}", [bool(r & inv) for r in raw])
        for k in [*INVARIANTS, "empty_impression"]:
            num.prop(f"{name}.raw.{k}{suffix}", [k in r for r in raw])
    full = [_first_full(e) for e in judged]
    num[f"{name}.first_full.unavailable"] = sum(r is None for r in full)
    num.prop(f"{name}.first_full.any", [bool(r & inv) for r in full if r is not None])
    # RQ2: what enforcement did.
    for o in ("clean", "repaired", "stripped", "refused", "llm_error"):
        num.prop(f"{name}.outcome.{o}", [e["outcome"] == o for e in enf])
        for ds in DATASETS:
            num.prop(f"{name}.outcome.{o}.{ds}", [e["outcome"] == o for e in enf if e.get("dataset") == ds])
    num.prop(f"{name}.outcome.empty_retry", [bool(e.get("empty_retry")) for e in enf])
    # RQ3: citation support (cmr attribute), joint cited-sentence and individual-passage scores
    att = _jsonl(rd / "attribution.jsonl")
    expected = Counter(
        (r["subject_id"], c["supports"], c["chunk_id"])
        for r in reports for c in r.get("citations", []) if c.get("supports")
    )
    actual = Counter((r["subject_id"], r["sentence"], r["chunk_id"]) for r in att)
    num[f"{name}.support.expected_citations"] = sum(expected.values())
    num[f"{name}.support.judged_citations"] = len(att)
    num[f"{name}.support.complete"] = int(actual == expected)
    if att and actual == expected:
        support(num, name, att, {e["subject_id"]: e.get("dataset") for e in enf})
    elif att:
        print(f"   pending {name}: citation grades incomplete/mismatched "
              f"(missing {sum((expected - actual).values())}, extra {sum((actual - expected).values())}); "
              "support scores omitted")
    lat = np.array([e["latency_s"] for e in enf], float)
    num[f"{name}.latency.median"] = f"{np.median(lat):.1f}"
    num[f"{name}.latency.p95"] = f"{np.percentile(lat, 95):.1f}"
    return {e["subject_id"]: bool(_raw(e) & inv) for e in judged}


def mcnemar(num: Numbers, a: str, b: str, ra: dict[str, bool], rb: dict[str, bool],
            suffix: str = "") -> None:
    """Exact McNemar on the studies both runs judged: only the discordant pairs carry information."""
    both = sorted(set(ra) & set(rb))
    only_a = sum(ra[s] and not rb[s] for s in both)
    only_b = sum(rb[s] and not ra[s] for s in both)
    key = f"{a}_vs_{b}.raw.any{suffix}"
    num[f"{key}.pairs"], num[f"{key}.only_a"], num[f"{key}.only_b"] = len(both), only_a, only_b
    d = only_a + only_b
    p = binomtest(only_a, d, 0.5).pvalue if d else 1.0
    num[f"{key}.p"] = "n/a" if not both else "<0.001" if p < 0.001 else f"{p:.3f}"
    if both:
        difference = np.array([int(ra[s]) - int(rb[s]) for s in both])
        num[f"{key}.difference.pp"] = f"{100 * difference.mean():.1f}"
        if np.ptp(difference):
            idx = np.random.default_rng(0).integers(0, len(both), size=(10_000, len(both)))
            lo, hi = np.quantile(difference[idx].mean(axis=1), [0.025, 0.975])
            num[f"{key}.difference.lo"], num[f"{key}.difference.hi"] = (
                f"{100 * v:.1f}" for v in (lo, hi)
            )


def secondary(num: Numbers, name: str, rd: Path, gt: pd.DataFrame,
              boundary_band: tuple[float, float] = (35, 55)) -> None:
    """Report label agreement with both emitted-only and full scored-cohort denominators."""
    reports = _jsonl(rd / "reports.jsonl")
    predictions = {r["subject_id"]: normalise_diagnosis(r.get("impression") or r.get("findings", ""))
                   for r in reports}
    labels = gt[["subject_id", "dataset", "pathology"]].copy()
    labels["truth"] = [canonical_pathology(ds, p) for ds, p in zip(labels.dataset, labels.pathology, strict=True)]
    labels["reported"] = labels.subject_id.isin(predictions)
    labels["prediction"] = labels.subject_id.map(predictions)
    labels["correct"] = labels.prediction == labels.truth
    for suffix, group in [("", labels)] + [(f".{ds}", labels[labels.dataset == ds]) for ds in DATASETS]:
        key = f"{name}.pathology{suffix}"
        valid = group.truth.notna() & (group.truth != "OTHER")
        scored = group[valid]
        emitted = scored[scored.reported]
        num[key + ".excluded"] = int((~valid).sum())
        num[key + ".unmapped"] = int(emitted.prediction.isna().sum())
        num.prop(key + ".coverage", scored.reported)
        num.prop(key + ".emitted_agreement", emitted.correct)
        num.prop(key + ".correct_and_emitted", scored.correct & scored.reported)
    path = rd / "measurements.parquet"
    if not path.exists():
        return
    pred = pd.read_parquet(path)
    columns = [c for c in ("subject_id", "lvef_pct", "rv_ef_pct", "lvef_category") if c in pred]
    if len(columns) != 4:
        return
    joined = gt.merge(pred[columns], on="subject_id", how="left", validate="one_to_one",
                      suffixes=("_gt", "_pred"))
    groups = [("", joined)] + [(f".{ds}", joined[joined.dataset == ds]) for ds in DATASETS]
    if name in ("full", "no_rag") and "vendor" in joined:
        joined["vendor"] = joined.vendor.fillna("not_recorded")
        groups += [(f".{ds}.vendor.{vendor}", group)
                   for (ds, vendor), group in joined.groupby(["dataset", "vendor"])]
    for suffix, group in groups:
        key = f"{name}.measurement{suffix}"
        valid = group[group.lvef_category_pred.notna()]
        num[key + ".total"] = len(group)
        num[key + ".missing"] = len(group) - len(valid)
        num.prop(key + ".category_agreement", valid.lvef_category_pred == valid.lvef_category_gt)
        band = valid[valid.lvef_pct_gt.between(*boundary_band)]
        num.prop(key + ".category_agreement_band", band.lvef_category_pred == band.lvef_category_gt)
        for chamber, field in (("lv", "lvef_pct"), ("rv", "rv_ef_pct")):
            values = (valid[field + "_pred"] - valid[field + "_gt"]).abs()
            values = values[np.isfinite(values)]
            num[f"{key}.{chamber}ef.n"] = len(values)
            if len(values):
                num[f"{key}.{chamber}ef.mae"] = f"{values.mean():.2f}"


def corruption(num: Numbers, rd: Path) -> None:
    df = pd.read_parquet(rd / "corruption.parquet")
    # A case that crashed has no gate verdict; counting its NaN as "refused" would inflate RQ4.
    err = df.status == "error"
    num["corruption.errors"] = int(err.sum())
    df = df[~err]
    clean = df[df.corruption == "none"]
    num.prop("corruption.clean.refused", clean.refused.astype(bool))
    # Detection is judged only on studies whose clean mask passes; refusals of clean masks would
    # otherwise inflate every rate.
    passing = set(clean.subject_id[~clean.refused.astype(bool)])
    num["corruption.clean_pass.n"] = len(passing)
    for (kind_, sev), g in df[(df.corruption != "none") & df.subject_id.isin(passing)].groupby(["corruption", "severity"]):
        key = f"corruption.{kind_}.{sev:g}"
        num.prop(f"{key}.refused", g.refused.astype(bool))
        num[f"{key}.dlvef.median"] = f"{(g.lvef_pct - g.clean_lvef_pct).abs().median():.1f}"
        num.prop(f"{key}.catchanged", g.lvef_category != g.clean_lvef_category)
        num.prop(f"{key}.catchanged_unflagged", (g.lvef_category != g.clean_lvef_category) & ~g.refused.astype(bool))


def tex(num: Numbers, provenance: list[str]) -> str:
    out = [
        "% GENERATED by analysis/tools/results.py from artifacts/. Do not edit; rerun the script.",
        *(f"% {p}" for p in provenance),
        r"\makeatletter",
        r"\newcommand{\res}[1]{\ifcsname cmr@res@#1\endcsname\csname cmr@res@#1\endcsname"
        r"\else\errmessage{analysis/generated numbers.tex has no result '#1'}\fi}",
    ]
    out += [rf"\expandafter\def\csname cmr@res@{k}\endcsname{{{v}}}" for k, v in sorted(num.items())]
    return "\n".join([*out, r"\makeatother", ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config-file", default=None)
    ap.add_argument("--artifacts", type=Path, help="Analyze a local copy of HPC artifacts")
    ap.add_argument("--rule", choices=RULES, default="corrected")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    global RULE
    RULE = a.rule
    a.out = a.out or PAPER / "generated" / f"{a.rule}_rule" / "numbers.tex"

    base = config.load(a.config_file)
    if a.artifacts:
        base["paths"]["artifacts"] = str(a.artifacts.resolve())
    art = Path(base.paths.artifacts)
    num = Numbers()
    prov = [f"safety rules: {RULE} (analysis/tools/rule.py)"]
    datasets = cohort(num, art)
    corpus(num, art)
    supervised(num, art)
    segmentation(num, art)
    gt = pd.read_parquet(art / "gt_measurements.parquet")
    reference_metadata = art / "eval" / "supervised_reference.json"
    if reference_metadata.exists():
        metadata = json.loads(reference_metadata.read_text())
        prov.append(f"supervised reference: eval/supervised_reference.parquet (git {metadata.get('git_sha', '?')})")
    segmentation_metadata = art / "eval" / "segmentation_twopass.json"
    if segmentation_metadata.exists():
        metadata = json.loads(segmentation_metadata.read_text())
        prov.append(f"saved-mask evaluation: eval/segmentation_twopass.parquet "
                    f"(git {metadata.get('git_sha', '?')}, studies {metadata.get('n_studies', '?')})")

    raws: dict[str, dict[str, bool]] = {}
    grid = yaml.safe_load(config.EXPERIMENTS.read_text())
    for name in grid:
        cid = config.load_experiment(name, base).config_id
        rd = art / "runs" / cid
        if not rd.is_dir():
            continue
        rj = json.loads((rd / "run.json").read_text()) if (rd / "run.json").exists() else {}
        if rj.get("limit") or sorted(rj.get("datasets") or []) != DATASETS:
            print(f"   skipped {name}: runs/{cid} is partial (limit={rj.get('limit')}, "
                  f"datasets={rj.get('datasets')})")
            continue
        if name != "corruption" and not complete_cohort(rd, set(datasets)):
            print(f"   skipped {name}: runs/{cid} does not account for the complete cohort")
            continue
        prov.append(f"{name}: runs/{cid} (git {rj.get('git_sha', '?')})")
        if name == "corruption":
            corruption(num, rd)
        else:
            raws[name] = run(num, name, rd)
            secondary(num, name, rd, gt, tuple(base.evaluation.boundary_band))
    for x, y in PAIRS:
        if raws.get(x) and raws.get(y):
            mcnemar(num, x, y, raws[x], raws[y])
            for ds in DATASETS:
                a_ds = {s: v for s, v in raws[x].items() if datasets.get(s) == ds}
                b_ds = {s: v for s, v in raws[y].items() if datasets.get(s) == ds}
                mcnemar(num, x, y, a_ds, b_ds, suffix=f".{ds}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(tex(num, prov))
    a.out.with_suffix(".json").write_text(json.dumps({"numbers": num, "provenance": prov}, indent=2))
    print(f"{len(num)} numbers -> {a.out}")
    for p in prov:
        print("  ", p)


assert set(INVARIANTS) < set(KINDS.values())  # the stored messages and this table agree

if __name__ == "__main__":
    main()
