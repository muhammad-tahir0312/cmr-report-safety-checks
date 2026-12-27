"""Saved-mask evaluation must account for missing and malformed predictions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_segmentation.py"
_spec = importlib.util.spec_from_file_location("segmentation_eval", _path)
evaluation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluation)


def test_missing_and_wrong_shape_predictions_remain_in_cohort(monkeypatch):
    mask = np.zeros((8, 8, 2), dtype=np.uint8)
    subjects = [SimpleNamespace(subject_id=sid, dataset="ACDC", split="test", pathology="NOR",
                               vendor=None, centre=None, has_gt=True, gt_ed=mask, gt_es=mask)
                for sid in ("missing", "bad_shape")]
    requested = []

    def load(cfg, datasets):
        requested.append(datasets)
        return iter(subjects)

    monkeypatch.setattr(evaluation.data, "load_all", load)

    def masks(cfg, dataset, sid, checkpoint):
        if sid == "missing":
            raise FileNotFoundError(sid)
        return mask[..., :1], mask

    monkeypatch.setattr(evaluation.seg, "load_mask", masks)
    cfg = SimpleNamespace(segmentation=SimpleNamespace(checkpoint="acdc_sax"))
    df = evaluation.evaluate(cfg, {("ACDC", "bad_shape")}, ("ACDC",))
    assert requested == [("ACDC",)]
    assert df.subject_id.tolist() == ["missing", "bad_shape"]
    assert df.status.tolist() == ["missing", "error"]
    assert df.crop_development.tolist() == [False, True]
    assert "predicted (8, 8, 1), reference (8, 8, 2)" in df.iloc[1].error
