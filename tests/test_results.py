"""analysis/tools/results.py counts RQ1 on the raw attempt and RQ2 on the outcome."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_p = Path(__file__).resolve().parents[1] / "analysis" / "tools" / "results.py"
_spec = importlib.util.spec_from_file_location("paper_results", _p)
results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(results)


def _enf(sid: str, ds: str, raw: list[str], outcome: str, empty_retry: bool = False) -> dict:
    later = [] if outcome in ("repaired", "clean") else raw
    return {"subject_id": sid, "dataset": ds, "attempts": [{"report": {}, "violations": raw},
                                                          {"report": {}, "violations": later}],
            "outcome": outcome, "latency_s": 2.0, "stripped_citations": 0, "empty_retry": empty_retry}


def test_raw_rates_and_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RULE", "published")  # invented messages: count them as stored
    pd.DataFrame({"status": ["ok", "ok", "ok", "failed_segmentation"]}).to_parquet(
        tmp_path / "measurements.parquet")
    rows = [
        _enf("a", "ACDC", ["UNSUPPORTED NUMBER: 99.9 ...", "FABRICATED CITATION: 'x' ..."], "repaired"),
        _enf("b", "MnMs", [], "clean"),
        _enf("c", "MnMs2", ["EMPTY IMPRESSION: ...", "CATEGORY CONTRADICTION: ..."], "refused", True),
        {"subject_id": "d", "dataset": "ACDC", "attempts": [], "outcome": "llm_error", "latency_s": 9.0,
         "stripped_citations": 0},
    ]
    (tmp_path / "enforcement.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "reports.jsonl").write_text("{}\n{}")
    num = results.Numbers()
    raw = results.run(num, "x", tmp_path)
    assert num["x.subjects"] == 4 and num["x.reported"] == 2 and num["x.refused.gate"] == 1
    assert num["x.raw.any.n"] == 2 and num["x.raw.any.of"] == 3  # an empty impression alone is not an invariant
    assert num["x.raw.number.n"] == 1 and num["x.raw.category.n"] == 1
    assert num["x.raw.number.ACDC.n"] == 1 and num["x.raw.category.MnMs2.n"] == 1
    assert num["x.raw.empty_impression.n"] == 1 and num["x.outcome.empty_retry.n"] == 1
    assert num["x.raw.any.ACDC.n"] == 1 and num["x.raw.any.ACDC.of"] == 1  # per dataset, never pooled
    assert num["x.outcome.repaired.n"] == 1 and num["x.outcome.refused.n"] == 1
    assert num["x.outcome.llm_error.n"] == 1 and num["x.outcome.llm_error.of"] == 4
    assert num["x.raw.any.pct"] == "66.7"
    assert raw == {"a": True, "b": False, "c": True}
    assert "csname cmr@res@x.raw.any.pct\\endcsname{66.7}" in results.tex(num, [])


@pytest.mark.parametrize("k,n,lo,hi", [(0, 819, "0.0", "0.4"), (1, 819, "0.0", "0.7"), (138, 819, "14.3", "19.6")])
def test_intervals_are_exact_not_bootstrap(k, n, lo, hi):
    """A percentile bootstrap would give a zero-width interval for 0/819."""
    num = results.Numbers()
    num.prop("p", [True] * k + [False] * (n - k))
    assert (num["p.lo"], num["p.hi"]) == (lo, hi)


def test_mcnemar_uses_only_discordant_pairs():
    num = results.Numbers()
    a = {str(i): i < 3 for i in range(100)}       # 3 violations
    b = {str(i): i < 40 for i in range(100)}      # 40 violations, including a's 3
    results.mcnemar(num, "rag", "norag", a, b)
    assert (num["rag_vs_norag.raw.any.only_a"], num["rag_vs_norag.raw.any.only_b"]) == (0, 37)
    assert num["rag_vs_norag.raw.any.p"] == "<0.001"


def test_paired_difference_preserves_within_study_agreement():
    num = results.Numbers()
    flags = {str(i): i < 50 for i in range(100)}
    results.mcnemar(num, "rag", "norag", flags, flags)
    key = "rag_vs_norag.raw.any"
    assert num[key + ".difference.pp"] == "0.0"
    assert key + ".difference.lo" not in num and key + ".difference.hi" not in num
    assert num[key + ".p"] == "1.000"
    missing = results.Numbers()
    results.mcnemar(missing, "rag", "norag", {"a": True}, {"b": False})
    assert missing[key + ".pairs"] == 0 and missing[key + ".p"] == "n/a"
    assert key + ".difference.pp" not in missing


def test_first_full_excludes_reports_that_never_have_an_impression():
    row = _enf("a", "ACDC", ["EMPTY IMPRESSION: ..."], "refused")
    assert results._first_full(row) is None
    row["attempts"].append({"report": {}, "violations": ["CATEGORY CONTRADICTION: ..."]})
    assert results._first_full(row) == {"category"}


def test_incomplete_or_duplicate_subjects_cannot_supply_paper_numbers(tmp_path):
    expected = {"a", "b", "c"}
    assert not results.complete_cohort(tmp_path, expected)
    pd.DataFrame({"subject_id": ["a", "b"]}).to_parquet(tmp_path / "measurements.parquet")
    assert not results.complete_cohort(tmp_path, expected)
    (tmp_path / "failures.jsonl").write_text(json.dumps({"subject_id": "c"}))
    assert results.complete_cohort(tmp_path, expected)
    (tmp_path / "failures.jsonl").write_text(json.dumps({"subject_id": "b"}))
    assert not results.complete_cohort(tmp_path, expected)
    (tmp_path / "failures.jsonl").write_text(json.dumps({"subject_id": "wrong_cohort"}))
    assert not results.complete_cohort(tmp_path, expected)


def test_citation_recall_keeps_partial_credit_and_bootstraps_reports():
    rows = [
        {"subject_id": "a", "sentence": "one", "joint": "partial", "alone": "partial"},
        {"subject_id": "a", "sentence": "one", "joint": "partial", "alone": "none"},
        {"subject_id": "b", "sentence": "two", "joint": "full", "alone": "full"},
    ]
    num = results.Numbers()
    results.support(num, "x", rows, {"a": "ACDC", "b": "MnMs"})
    assert num["x.support.recall.pct"] == "75.0"  # one partial sentence + one full
    assert num["x.support.full.pct"] == "50.0"
    assert num["x.support.precision.pct"] == "66.7"  # two supported of three citations
    assert num["x.support.precision.studies"] == 2  # never bootstrap citations independently
    assert (num["x.support.precision.lo"], num["x.support.precision.hi"]) == ("50.0", "100.0")
    assert num["x.support.recall.ACDC.pct"] == "50.0"
    assert num["x.support.recall.MnMs.pct"] == "100.0"


@pytest.mark.parametrize("incomplete", ["missing", "wrong_same_count"])
def test_citation_scores_wait_for_exact_grade_coverage(tmp_path, incomplete):
    pd.DataFrame([{"subject_id": "a", "dataset": "ACDC", "status": "ok"}]).to_parquet(
        tmp_path / "measurements.parquet")
    reports = [{"subject_id": "a", "citations": [
        {"chunk_id": "c1", "supports": "one"}, {"chunk_id": "c2", "supports": "two"},
        {"chunk_id": "c3", "supports": ""},  # no sentence to judge
    ]}]
    (tmp_path / "reports.jsonl").write_text(json.dumps(reports[0]))
    (tmp_path / "enforcement.jsonl").write_text(json.dumps(_enf("a", "ACDC", [], "clean")))
    one = {"subject_id": "a", "sentence": "one", "chunk_id": "c1", "alone": "full", "joint": "full"}
    two = {"subject_id": "a", "sentence": "two", "chunk_id": "c2", "alone": "partial", "joint": "partial"}
    path = tmp_path / "attribution.jsonl"
    partial = [one] if incomplete == "missing" else [one, one]
    path.write_text("\n".join(json.dumps(r) for r in partial))
    num = results.Numbers()
    results.run(num, "x", tmp_path)
    assert num["x.support.complete"] == 0
    assert num["x.support.expected_citations"] == 2
    assert "x.support.full.pct" not in num and "x.support.recall.pct" not in num
    path.write_text("\n".join(json.dumps(r) for r in (one, two)))
    complete = results.Numbers()
    results.run(complete, "x", tmp_path)
    assert complete["x.support.complete"] == 1
    assert complete["x.support.full.pct"] == "50.0"
    assert complete["x.support.recall.pct"] == "75.0"


def test_corruption_rates_exclude_studies_refused_when_clean(tmp_path):
    rows = []
    for sid, clean_refused in (("s1", False), ("s2", True)):
        rows.append({"subject_id": sid, "corruption": "none", "severity": 0, "status": "ok",
                     "refused": clean_refused, "lvef_pct": 60.0, "clean_lvef_pct": 60.0,
                     "lvef_category": "preserved", "clean_lvef_category": "preserved"})
        rows.append({"subject_id": sid, "corruption": "island", "severity": 5, "status": "ok",
                     "refused": clean_refused, "lvef_pct": 61.0, "clean_lvef_pct": 60.0,
                     "lvef_category": "preserved", "clean_lvef_category": "preserved"})
    pd.DataFrame(rows).to_parquet(tmp_path / "corruption.parquet")
    num = results.Numbers()
    results.corruption(num, tmp_path)
    assert num["corruption.clean.refused.n"] == 1  # the false-refusal rate keeps every study
    assert (num["corruption.island.5.refused.n"], num["corruption.island.5.refused.of"]) == (0, 1)


def test_saved_mask_summary_keeps_coverage_and_development_membership(tmp_path):
    directory = tmp_path / "eval"
    directory.mkdir()
    pd.DataFrame([
        {"subject_id": "a", "dataset": "ACDC", "split": "test", "status": "ok",
         "crop_development": True, "dice_LV_ED": 0.9, "dice_LV_ES": 0.8,
         "lvef_err": -2, "rvef_err": 3, "category_agrees": True, "gate_passed": False},
        {"subject_id": "b", "dataset": "ACDC", "split": "test", "status": "missing",
         "crop_development": False},
    ]).to_parquet(directory / "segmentation_twopass.parquet")
    num = results.Numbers()
    results.segmentation(num, tmp_path)
    assert num["segmentation.ACDC-test.total"] == 2
    assert num["segmentation.ACDC-test.ok"] == num["segmentation.ACDC-test.missing"] == 1
    assert num["segmentation.ACDC-test.lvef.mae"] == "2.00"
    assert num["segmentation.ACDC-test.dice_LV_ES.mean"] == "0.800"
    assert num["segmentation.ACDC-test.gate_pass.of"] == 1
    assert num["segmentation.ACDC-test.crop_complement.missing"] == 1
    assert "segmentation.ACDC-test.crop_complement.gate_pass.pct" not in num


def test_saved_mask_undefined_distances_keep_zero_dice_and_measurements(tmp_path):
    directory = tmp_path / "eval"
    directory.mkdir()
    rows = []
    for sid, dice, distance in (("a", 0.8, 4.), ("b", 0., float("nan")), ("c", 0., float("inf"))):
        rows.append({"subject_id": sid, "dataset": "MnMs2", "split": "all", "status": "ok",
                     "dice_RV_ES": dice, "hd95_RV_ES": distance,
                     "hd95_LV_ES": float("nan"), "lvef_err": 3., "rvef_err": 6.,
                     "category_agrees": True, "gate_passed": sid == "a"})
    pd.DataFrame(rows).to_parquet(directory / "segmentation_twopass.parquet")
    num = results.Numbers()
    results.segmentation(num, tmp_path)
    key = "segmentation.MnMs2"
    assert num[key + ".ok"] == num[key + ".dice_RV_ES.n"] == 3
    assert num[key + ".dice_RV_ES.mean"] == "0.267"
    assert num[key + ".hd95_RV_ES.n"] == 1
    assert num[key + ".hd95_RV_ES.nonfinite"] == 2
    assert num[key + ".hd95_RV_ES.mean"] == "4.000"
    assert key + ".hd95_RV_ES.sd" not in num  # SD needs at least two finite values
    assert key + ".hd95_LV_ES.mean" not in num
    assert num[key + ".hd95_undefined_studies"] == 3
    assert num[key + ".hd95_undefined_values"] == 5
    assert num[key + ".rvef.mae"] == "6.00"
    assert num[key + ".gate_pass.of"] == 3


def test_vendor_measurement_summary_keeps_missing_subjects_and_chamber_denominators(tmp_path):
    gt = pd.DataFrame([
        {"subject_id": sid, "dataset": "MnMs", "vendor": vendor, "pathology": "NOR",
         "lvef_pct": 60., "rv_ef_pct": 60., "lvef_category": "preserved"}
        for sid, vendor in (("a", "GE"), ("b", "GE"), ("c", "Siemens"))
    ])
    pd.DataFrame([
        {"subject_id": "a", "lvef_pct": 57., "rv_ef_pct": float("nan"), "lvef_category": "preserved"},
        {"subject_id": "c", "lvef_pct": 59., "rv_ef_pct": 56., "lvef_category": "preserved"},
    ]).to_parquet(tmp_path / "measurements.parquet")
    num = results.Numbers()
    results.secondary(num, "full", tmp_path, gt)
    key = "full.measurement.MnMs.vendor.GE"
    assert num[key + ".total"] == 2 and num[key + ".missing"] == 1
    assert num[key + ".lvef.n"] == 1 and num[key + ".rvef.n"] == 0
    assert num[key + ".lvef.mae"] == "3.00"
    assert key + ".rvef.mae" not in num
    assert num["full.measurement.MnMs.lvef.n"] == 2
    assert num["full.measurement.MnMs.rvef.n"] == 1


def test_secondary_agreement_does_not_hide_refused_or_unmapped_cases(tmp_path):
    gt = pd.DataFrame([
        {"subject_id": "a", "dataset": "ACDC", "pathology": "DCM", "lvef_pct": 30.,
         "rv_ef_pct": 60., "lvef_category": "reduced"},
        {"subject_id": "b", "dataset": "ACDC", "pathology": "NOR", "lvef_pct": 60.,
         "rv_ef_pct": 65., "lvef_category": "preserved"},
        {"subject_id": "c", "dataset": "ACDC", "pathology": "HCM", "lvef_pct": 50.,
         "rv_ef_pct": 65., "lvef_category": "preserved"},
    ])
    reports = [{"subject_id": "a", "impression": "Dilated cardiomyopathy"},
               {"subject_id": "b", "impression": "Further assessment is needed"}]
    (tmp_path / "reports.jsonl").write_text("\n".join(json.dumps(r) for r in reports))
    gt.iloc[:2].drop(columns=["pathology", "dataset"]).to_parquet(tmp_path / "measurements.parquet")
    num = results.Numbers()
    results.secondary(num, "x", tmp_path, gt)
    assert num["x.pathology.emitted_agreement.n"] == 1
    assert num["x.pathology.emitted_agreement.of"] == 2
    assert num["x.pathology.correct_and_emitted.of"] == 3
    assert num["x.pathology.coverage.pct"] == "66.7"
    assert num["x.pathology.unmapped"] == 1
    assert num["x.measurement.category_agreement.of"] == 2
    assert num["x.measurement.lvef.mae"] == "0.00"


def test_plot_legend_includes_series_missing_from_first_model(monkeypatch):
    import assets

    num = {name + ".raw.any" + suffix: value
           for name in ("gt_rag_gemma4_12b", "gt_rag", "gt_no_rag")
           for suffix, value in ((".pct", "10.0"), (".lo", "5.0"), (".hi", "15.0"))}
    figures = []
    monkeypatch.setattr(assets, "save", lambda figure, name: figures.append(figure))
    assets.violations_plot(num)
    try:
        assert figures[0].axes[0].get_legend_handles_labels()[1] == ["RAG", "No retrieval"]
    finally:
        assets.plt.close(figures[0])
