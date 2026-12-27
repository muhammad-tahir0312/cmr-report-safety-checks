"""Minimal post-hoc scoring tests; no experiments or model calls."""

import pandas as pd
from sensitivity import cohort_subsets, pathology_score, ratio_ci


def test_source_arv_is_not_arrhythmogenic_diagnosis():
    gt = pd.DataFrame(
        {"subject_id": ["a", "b", "c"], "dataset": ["MnMs"] * 3, "pathology": ["ARV", "ARV", "NOR"]}
    )
    pred = {"a": "RV_ABN", "b": "ARV", "c": "NOR"}
    assert pathology_score(gt, pred, "legacy")["correct"] == 2
    assert pathology_score(gt, pred, "source_arv")["correct"] == 2
    assert pathology_score(gt, pred, "exclude_arv")["scored"] == 1
    assert pathology_score(gt.iloc[:1], {}, "source_arv")["correct_and_emitted_pct"] == 0


def test_overlap_restriction_and_single_report_bootstrap():
    gt = pd.DataFrame(
        {
            "subject_id": ["a", "b", "c", "d"],
            "dataset": ["ACDC", "MnMs", "MnMs2", "MnMs2"],
            "pathology": ["NOR", "HCM", "HCM", "TRI"],
        }
    )
    assert cohort_subsets(gt)["exclude_reuse_groups"] == {"a", "b", "d"}
    assert cohort_subsets(gt)["exclude_mnms"] == {"a", "c", "d"}
    result = ratio_ci([[1, 2]], n_boot=100)
    assert result["pct"] == 50 and result["ci_pct"] == [50, 50]
