"""Agent 1 label order on a real ACDC subject with the real checkpoint.

A swapped label order silently inverts every ejection fraction, so the prediction must be
canonical and accurate.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from cmr import config, data, seg
from cmr.checks import assert_canonical
from cmr.types import LABEL_NAMES


def dice(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
    p, g = pred == label, gt == label
    denom = p.sum() + g.sum()
    return float("nan") if denom == 0 else 2.0 * float((p & g).sum()) / float(denom)


@pytest.mark.slow
def test_acdc_prediction_is_canonical_and_accurate():
    cfg = config.load()
    subject = next(itertools.islice(data.load_acdc(cfg), 1))

    cfg["segmentation"] = dict(cfg.segmentation) | {"backend": "cinema", "checkpoint": "acdc_sax"}
    mask, entropy = seg.Segmenter(cfg).segment(subject.img_ed, subject.spacing_mm)

    assert mask.shape == subject.img_ed.shape
    assert entropy.shape == subject.img_ed.shape
    assert set(np.unique(mask)) <= {0, 1, 2, 3}
    assert 0.0 <= entropy.min() and entropy.max() <= np.log(4) + 1e-5

    # The guard: myocardium must be concentric with label 1, not label 3.
    assert_canonical(mask, "acdc_sax prediction")

    # the inverted mask must fail the guard
    swapped = mask.copy()
    swapped[mask == 1], swapped[mask == 3] = 3, 1
    with pytest.raises(AssertionError):
        assert_canonical(swapped, "deliberately inverted")

    for label, name in LABEL_NAMES.items():
        d = dice(mask, subject.gt_ed, label)
        assert d > 0.8, f"{name} Dice {d:.3f} <= 0.8 — check the label order"


def test_two_pass_crop_lands_on_the_lv_and_maps_back():
    """The coordinate round trip of the two-pass crop, without CineMA: a fake network calls
    every bright voxel 'LV'. Pass 1 sees two bright blobs; the window must centre on the larger
    one, and the LV of pass 2 must come back at the same native pixels."""
    import torch

    from cmr.checks import canonicalise

    s = seg.Segmenter.__new__(seg.Segmenter)
    s.native, s.tta, s.crop, s.centre, s.device = "acdc", False, "two_pass", "lcc", torch.device("cpu")
    s.last_centre = None
    calls = []

    def fake_forward(x, tta):  # (1,1,X,Y,Z) -> (1,4,X,Y,Z); acdc order, so channel 3 is LV
        calls.append(tuple(x.shape))
        p = torch.zeros((1, 4, *x.shape[2:]))
        lv = x[0, 0] > 0.5
        p[0, 3][lv], p[0, 0][~lv] = 1.0, 1.0
        return p

    s._forward = fake_forward
    img = np.zeros((300, 260, 4), np.float32)  # 1.25 mm pixels: a 375 x 325 mm field of view
    yy, xx = np.mgrid[:300, :260]
    heart = np.hypot(yy - 200, xx - 70) < 20  # the real LV, off-centre
    img[heart] = 1.0
    img[np.hypot(yy - 40, xx - 220) < 6] = 1.0  # a small bright blob elsewhere
    mask = canonicalise(s._probs(img, (1.25, 1.25, 10.0)).argmax(0).numpy().astype(np.uint8), "acdc")
    assert calls[1][2:4] == (192, 192)  # pass 2 saw exactly CineMA's training crop
    lv = mask[:, :, 0] == 1
    assert (lv & heart).sum() / heart.sum() > 0.95
    assert not lv[np.hypot(yy - 40, xx - 220) < 6].any()  # the far blob is outside the window
