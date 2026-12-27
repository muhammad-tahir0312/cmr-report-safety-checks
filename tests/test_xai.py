"""Agent 4 test: the CAM for class c must be hotter inside structure c than outside it.

A wrong Grad-CAM does not crash and still looks plausible. The model is a small U-Net overfitted to
a synthetic heart phantom, not CineMA, so no checkpoint is needed.
`test_cam_points_at_the_anatomy_on_real_acdc` (marked slow) repeats the check on real MRI.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

from cmr.types import LV, MYO, RV
from cmr.xai import MAX_ENTROPY, ensemble_seg_grad_cam, map_claim, seg_grad_cam, uncertainty_map

SHAPE = (64, 64, 4)


def phantom(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A cartoon short-axis heart (LV cavity, myocardial ring, RV crescent) on a textured background.

    The texture is needed: a flat background gives constant activations that can survive the ReLU
    and make the whole background glow."""
    rng = np.random.default_rng(seed)
    x, y = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]

    # a slowly-varying background field: the thorax, standing in for anatomy we don't model
    field = gaussian_filter(rng.normal(0, 1, SHAPE[:2]), sigma=6)
    field = 0.18 * (field - field.min()) / (np.ptp(field) + 1e-8)
    chest = (np.hypot(x - 32, y - 32) > 27) & (np.hypot(x - 32, y - 32) < 30)

    gt = np.zeros(SHAPE, np.uint8)
    img = np.zeros(SHAPE, np.float32)
    for z in range(SHAPE[2]):
        r_lv, r_rv = np.hypot(x - 26, y - 32), np.hypot(x - 46, y - 32)
        sl = np.zeros(SHAPE[:2], np.uint8)
        sl[r_lv < 13] = MYO  # the ring...
        sl[r_lv < 8] = LV  # ...with the cavity punched out of it
        sl[r_rv < 9] = RV
        gt[:, :, z] = sl

        im = 0.08 + field + 0.25 * chest  # background: textured, with a chest wall
        im[sl == LV] = 0.85  # blood pool: bright
        im[sl == MYO] = 0.40  # muscle: mid grey
        im[sl == RV] = 0.80
        img[:, :, z] = im

    return (img + rng.normal(0, 0.03, SHAPE)).astype(np.float32), gt


class TinyUNet(nn.Module):
    """A small U-Net: encoder, bottleneck, skip, decoder, head.

    Do not simplify to a flat conv stack: without a bottleneck the last conv layer still encodes
    intensity, and the myocardium CAM lights up the background."""

    def __init__(self, k: int = 16) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, k, 3, padding=1), nn.ReLU(),
            nn.Conv2d(k, k, 3, padding=1), nn.ReLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(k, 2 * k, 3, padding=1), nn.ReLU(),
            nn.Conv2d(2 * k, 2 * k, 3, padding=1), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(3 * k, k, 3, padding=1), nn.ReLU(),
            nn.Conv2d(k, k, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Conv2d(k, 4, 1)  # 4 classes: bg, LV, Myo, RV
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        b = nn.functional.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.dec(torch.cat([a, b], dim=1)))


def _overfit(seed: int) -> tuple[nn.Module, float]:
    """Overfit the stand-in to the phantom. ~3 s on CPU; no checkpoint, no network."""
    img, gt = phantom()
    torch.manual_seed(seed)
    model = TinyUNet()
    # min-max, matching xai.seg_grad_cam and seg.py._preprocess (MONAI ScaleIntensityd)
    x = torch.as_tensor((img - img.min()) / np.ptp(img)).permute(2, 0, 1)[:, None]
    y = torch.as_tensor(gt.astype(np.int64)).permute(2, 0, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(1500):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model, float((model(x).argmax(1) == y).float().mean())


@pytest.fixture(scope="module")
def trained() -> tuple[nn.Module, np.ndarray, np.ndarray]:
    img, gt = phantom()
    model, acc = _overfit(0)
    # The stand-in only has to segment well enough for meaningful gradients; the assertion is
    # about where the CAM points.
    assert acc > 0.90, f"the stand-in never learned the phantom (acc {acc:.3f})"
    return model, img, gt


# Margins differ by structure. LV and RV are compact blood pools. The myocardium is the CAM's
# known weak case: a thin ring around a bright cavity, and the coarse activation grid smears a
# 5-px ring across the 8-px cavity. This comes from the phantom's scale: on real ACDC the same
# code scores Myo 1.9-2.6x (slow test below). So direction is asserted for all three, and a
# strong margin only for LV and RV.
MIN_RATIO = {LV: 1.5, MYO: 1.0, RV: 1.5}


@pytest.mark.parametrize("label", [LV, MYO, RV])
def test_cam_is_hotter_inside_the_target_than_outside(trained, label):
    """The CAM must point at the anatomy."""
    model, img, gt = trained
    region = gt == label
    cam = seg_grad_cam(model, img, target_class=label, region=region)

    inside = float(cam[region].mean())
    outside = float(cam[~region].mean())
    ratio = inside / (outside + 1e-8)
    assert inside > outside, (
        f"class {label}: CAM mean inside {inside:.4f} <= outside {outside:.4f}. "
        "The heatmap is not pointing at the structure it claims to explain."
    )
    assert ratio > MIN_RATIO[label], f"class {label}: ratio {ratio:.2f}x is too weak"


@pytest.fixture(scope="module")
def ensemble() -> list[nn.Module]:
    """Seeds 3-5, where single-model CAMs fail (Myo 0.48x at seed 3, RV 1.21x at 4)."""
    return [_overfit(s)[0] for s in (3, 4, 5)]


@pytest.mark.parametrize("label", [LV, MYO, RV])
def test_the_ensemble_cam_holds_where_single_seeds_fail(ensemble, label):
    """The pipeline explains the 3-seed ensemble that made the mask (xai.ensemble_seg_grad_cam),
    with the same margins as the single-model test above."""
    img, gt = phantom()
    region = gt == label
    cam = ensemble_seg_grad_cam(ensemble, img, target_class=label, region=region)
    ratio = float(cam[region].mean()) / (float(cam[~region].mean()) + 1e-8)
    assert ratio > MIN_RATIO[label], f"class {label}: ensemble ratio {ratio:.2f}x"


def test_an_untrained_network_explains_nothing():
    """Model-randomisation check (Adebayo et al., 2018): a map from random weights must not point at
    the anatomy. Element-wise HiResCAM fails this with a region-summed score."""
    img, gt = phantom()
    for seed in range(3):
        torch.manual_seed(seed)
        model = TinyUNet()
        for label in (LV, MYO, RV):
            region = gt == label
            cam = seg_grad_cam(model, img, target_class=label, region=region)
            assert cam[region].mean() <= 1.5 * cam[~region].mean() + 1e-8, f"seed {seed}, class {label}"


def test_cam_shape_range_and_variation(trained):
    model, img, gt = trained
    cam = seg_grad_cam(model, img, target_class=LV, region=gt == LV)
    assert cam.shape == img.shape  # upsampled back to the image grid
    assert cam.dtype == np.float32
    assert 0.0 <= cam.min() and cam.max() <= 1.0  # normalised
    assert np.isclose(cam.max(), 1.0)  # ...and actually reaches the top
    assert cam.std() > 0.0  # not a uniform slab pretending to be an explanation


def test_region_is_what_makes_it_seg_grad_cam(trained):
    """Different regions must give different CAMs, or `region` is ignored (plain Grad-CAM)."""
    model, img, gt = trained
    lv = seg_grad_cam(model, img, target_class=LV, region=gt == LV)
    rv = seg_grad_cam(model, img, target_class=LV, region=gt == RV)
    assert not np.allclose(lv, rv)


def test_uncertainty_is_normalised_by_the_theoretical_max_not_by_the_subject():
    """No min-max scaling: a confident subject must look confident."""
    confident = np.full((4, 4, 2), 0.01, np.float32)
    guessing = np.full((4, 4, 2), MAX_ENTROPY, np.float32)
    assert uncertainty_map(confident).max() < 0.02
    assert np.isclose(uncertainty_map(guessing).max(), 1.0)
    assert uncertainty_map(np.array([[[9.0]]], np.float32)).max() == 1.0  # clipped


@pytest.mark.parametrize(
    ("sentence", "expect"),
    [
        # basic cases
        ("Left ventricular ejection fraction is 32%, consistent with HFrEF.", LV),
        ("The right ventricular ejection fraction is preserved at 55%.", RV),
        ("The left ventricle is dilated (EDV 260 mL).", LV),
        ("RV dilatation is present.", RV),  # side must beat topic: not the LV
        ("Ejection fraction is 32%.", LV),  # unqualified EF is the LV's, by convention
        # wall beats cavity: the claim's subject is the muscle, not the blood pool
        ("There is marked left ventricular hypertrophy, maximal wall thickness 19 mm.", MYO),
        ("LV mass is elevated at 180 g.", MYO),
        ("Increased wall thickness with preserved ejection fraction.", MYO),
        ("Asymmetric septal hypertrophy.", MYO),
        # claims with no matching structure
        ("There is right ventricular hypertrophy.", None),  # no RV wall label in this cohort
        ("The patient tolerated the scan well.", None),
        ("", None),
    ],
)
def test_claim_to_structure_table(sentence, expect):
    assert map_claim(sentence) == expect


@pytest.mark.slow
def test_cam_points_at_the_anatomy_on_real_acdc():
    """The same assertion on real cardiac MRI: the stub trains on 12 ACDC subjects and is tested on 2
    unseen ones. About 2 minutes on CPU (`pytest -m slow`).

    Measured: LV 11.3x / 12.2x, Myo 1.9x / 2.6x, RV 1.7x / 3.1x."""
    from cmr import config, data

    cfg = config.load()
    subs = []
    for s in data.load_acdc(cfg, splits=("training",)):
        subs.append(s)
        if len(subs) >= 14:
            break

    crop = 128

    def prep(s):
        x0, y0 = max(0, s.img_ed.shape[0] // 2 - crop // 2), max(0, s.img_ed.shape[1] // 2 - crop // 2)
        im, g = s.img_ed[x0 : x0 + crop, y0 : y0 + crop], s.gt_ed[x0 : x0 + crop, y0 : y0 + crop]
        pad = ((0, crop - im.shape[0]), (0, crop - im.shape[1]), (0, 0))
        im, g = np.pad(im, pad), np.pad(g, pad)
        return ((im - im.min()) / (np.ptp(im) + 1e-8)).astype(np.float32), g.astype(np.uint8)

    train = [prep(s) for s in subs[:12]]
    x = torch.cat([torch.as_tensor(i).permute(2, 0, 1)[:, None] for i, _ in train])
    y = torch.cat([torch.as_tensor(g.astype(np.int64)).permute(2, 0, 1) for _, g in train])

    torch.manual_seed(0)
    model = TinyUNet(k=24)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    w = torch.tensor([0.2, 1.0, 1.0, 1.0])  # background is 95% of the pixels
    for _ in range(1000):
        idx = torch.randperm(len(x))[:16]
        opt.zero_grad()
        nn.functional.cross_entropy(model(x[idx]), y[idx], weight=w).backward()
        opt.step()

    for s in subs[12:]:
        img, gt = prep(s)
        for label in (LV, MYO, RV):
            region = gt == label
            cam = seg_grad_cam(model, img, target_class=label, region=region)
            inside, outside = float(cam[region].mean()), float(cam[~region].mean())
            assert cam.shape == img.shape
            assert 0.0 <= cam.min() and cam.max() <= 1.0
            assert cam.std() > 0
            assert inside > outside, (
                f"{s.subject_id} class {label}: CAM inside {inside:.4f} <= outside {outside:.4f}"
            )
