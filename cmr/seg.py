"""Agent 1: segmentation with CineMA (Fu et al., 2025), a 3-seed ensemble with entropy.

Install with --no-deps, as CineMA's pins would downgrade numpy, pandas and monai:
    pip install --no-deps git+https://github.com/mathpluscode/CineMA
    pip install einops timm omegaconf

Label order: every CineMA checkpoint, the M&Ms ones included, emits RV=1, Myo=2, LV=3,
because CineMA puts all training sets on that convention before fine-tuning.
Everything written to disk is canonical (1=LV, 2=Myo, 3=RV).
"""

from __future__ import annotations

import logging
import zlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import data
from .checks import LabelOrderError, assert_canonical, canonicalise
from .config import Config, artifacts, device
from .types import Subject

log = logging.getLogger("cmr.seg")

REPO = "mathpluscode/CineMA"

# Native label order of each fine-tuned checkpoint (argument to checks.canonicalise);
# "acdc" means 1=RV, 3=LV. Verified on ACDC, M&Ms and M&Ms-2 subjects: lv_label() on the
# raw prediction returned 3 for every checkpoint, and Dice against ground truth for
# labels 1 and 3 was 0.00 raw and above 0.95 after swapping. Check any new checkpoint
# with tests/test_seg.py.
_CKPT_NATIVE_ORDER = {
    "acdc_sax": "acdc",
    "mnms_sax": "acdc",
    "mnms2_sax": "acdc",
    "mnms2_lax_4c": "acdc",
}

# Permutation from native to canonical logit channels.
_CANON_PERM = {"acdc": [0, 3, 2, 1], "mnms": [0, 1, 2, 3]}

_PATCH = (192, 192, 16)  # from the checkpoints' config.yaml, not this project's config
_SPACING = (1.0, 1.0)  # in-plane mm/px CineMA was fine-tuned at


# Preprocessing follows CineMA's evaluation pipeline without the ground-truth parts.
# CineMA was trained and evaluated on 1x1x10 mm images cropped to 192x192 around the
# ground-truth LV centre (cinema/data/acdc/preprocess.py). All 830 studies here are
# wider than 192 mm, and sliding windows over the full view labelled myocardium in the
# chest wall and abdomen (67/830 failed the label-order check). So segmentation is
# two-pass (`segmentation.crop: two_pass`): find the LV on the full view, then segment
# a 192x192 window around it. Z stays native: the encoder never downsamples it
# (enc_patch_size=(4,4,1), enc_scale_factor=(2,2,1)).
def _preprocess(img: np.ndarray, spacing: tuple[float, float, float]) -> tuple[torch.Tensor, tuple]:
    x, y, z = img.shape
    nx = max(1, round(x * spacing[0] / _SPACING[0]))
    ny = max(1, round(y * spacing[1] / _SPACING[1]))

    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
    if (nx, ny) != (x, y):
        t = F.interpolate(t.permute(2, 0, 1)[:, None], size=(nx, ny), mode="bilinear")
        t = t[:, 0].permute(1, 2, 0)

    t = (t - t.min()) / (t.max() - t.min() + 1e-8)  # MONAI ScaleIntensityd
    pad = [0, max(0, _PATCH[2] - z), 0, max(0, _PATCH[1] - ny), 0, max(0, _PATCH[0] - nx)]
    return F.pad(t, pad), (nx, ny, z)  # SpatialPadd(method="end")


def _postprocess(probs: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """(4, nx, ny, z) on the 1 mm grid to (4, X, Y, Z) on the subject's grid."""
    p = probs.permute(3, 0, 1, 2)  # (z, 4, nx, ny)
    p = F.interpolate(p, size=shape[:2], mode="bilinear")
    p = p.permute(1, 2, 3, 0)  # (4, X, Y, Z)
    return p / p.sum(0, keepdim=True).clamp_min(1e-8)


def _resample(img: np.ndarray, spacing: tuple[float, float, float]) -> torch.Tensor:
    """(X, Y, Z) to (nx, ny, Z) on the 1 mm in-plane grid, not normalised or padded."""
    x, y, _ = img.shape
    nx = max(1, round(x * spacing[0] / _SPACING[0]))
    ny = max(1, round(y * spacing[1] / _SPACING[1]))
    t = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))
    if (nx, ny) != (x, y):
        t = F.interpolate(t.permute(2, 0, 1)[:, None], size=(nx, ny), mode="bilinear")[:, 0].permute(1, 2, 0)
    return t


def lv_centre(mask: np.ndarray, how: str = "ring") -> np.ndarray | None:
    """In-plane (x, y) centre of the predicted LV in mask pixels, or None.

    "mean": all LV voxels. "lcc": the largest 3-D connected LV component. "ring": the LV
    component with the most myocardium in a 3-px ring around it. On 134 diagnostic studies,
    the window missed the heart (LV Dice < 0.3) in: "lcc" 28 volumes, "mean" per phase 17,
    "mean" from ED 11, "ring" from ED 6, expert centre 0.
    """
    from scipy import ndimage

    lv = mask == 1  # canonical LV
    if not lv.any():
        return None
    if how == "mean":
        return np.argwhere(lv).mean(axis=0)[:2]
    lab, n = ndimage.label(lv)
    if how == "lcc":
        big = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
        return np.argwhere(lab == big).mean(axis=0)[:2]
    if how != "ring":
        raise ValueError(f"unknown crop_centre {how!r} (mean | lcc | ring)")
    myo, best, score = mask == 2, 1, -1
    for k in range(1, n + 1):
        comp = lab == k
        ring = ndimage.binary_dilation(comp, structure=np.ones((3, 3, 1), bool), iterations=3) & ~comp
        if (sc := int((ring & myo).sum())) > score:
            best, score = k, sc
    return np.argwhere(lab == best).mean(axis=0)[:2]


class _Canonical(nn.Module):
    """CineMA with a plain tensor in and canonical logits out, as xai.py expects.

    ConvUNetR takes {"sax": t} and returns logits with LV on channel 3.
    """

    def __init__(self, net: nn.Module, native: str, view: str = "sax") -> None:
        super().__init__()
        self.net, self.view = net, view
        self.perm = _CANON_PERM[native]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The raw image from xai.py may not fit the encoder's patch grid: pad, then crop
        # the logits back to the image grid.
        _, _, sx, sy, sz = x.shape
        px, py = (-sx) % 32, (-sy) % 32
        pz = max(0, _PATCH[2] - sz)
        x = F.pad(x, (0, pz, 0, py, 0, px))
        out = self.net({self.view: x})[self.view]
        return out[:, self.perm, :sx, :sy, :sz]


class Segmenter:
    """Ensemble segmenter returning a mask and an entropy map; loaded once per run."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.backend = cfg.segmentation.backend
        self.ckpt = cfg.segmentation.checkpoint
        self.tta = bool(cfg.segmentation.tta)  # graph.py turns this on for retries
        self.crop = cfg.get_path("segmentation.crop", "two_pass")  # two_pass | none
        self.centre = cfg.get_path("segmentation.crop_centre", "ring")  # ring | mean | lcc
        self.last_centre: np.ndarray | None = None  # window centre of the last two_pass call
        self.device = torch.device(device(cfg))
        self.nets: list[nn.Module] = []
        self.model: nn.Module | None = None
        self.models: list[nn.Module] = []  # what xai.py hooks its CAM onto
        self._gt: dict[str, tuple] | None = None

        if self.backend == "groundtruth":
            self.native = "mnms"  # ground truth is already canonical
            return
        if self.backend != "cinema":
            raise ValueError(f"unknown segmentation backend {self.backend!r}")
        if self.ckpt not in _CKPT_NATIVE_ORDER:
            raise ValueError(f"unknown checkpoint {self.ckpt!r}. Known: {sorted(_CKPT_NATIVE_ORDER)}")
        if self.ckpt.endswith("lax_4c"):
            raise NotImplementedError("only the SAX checkpoints are wired up; LAX is a 2-D pipeline")

        self.native = _CKPT_NATIVE_ORDER[self.ckpt]
        seeds = list(cfg.compute.seeds) if cfg.segmentation.ensemble else [cfg.compute.seeds[0]]
        for s in seeds:
            self.nets.append(self._load(s))
        # xai.py explains every seed, as the mask is the ensemble's. `model` (seed 0) is for
        # single-model callers.
        self.models = [_Canonical(n, self.native) for n in self.nets]
        self.model = self.models[0]
        log.info(
            "CineMA %s: %d seed(s) on %s, tta=%s, native order=%s",
            self.ckpt, len(self.nets), self.device, self.tta, self.native,
        )

    def _load(self, seed: int) -> nn.Module:
        from cinema import ConvUNetR

        net = ConvUNetR.from_finetuned(
            repo_id=self.cfg.segmentation.cinema_repo,
            model_filename=f"finetuned/segmentation/{self.ckpt}/{self.ckpt}_{seed}.safetensors",
            config_filename=f"finetuned/segmentation/{self.ckpt}/config.yaml",
        )
        return net.eval().to(self.device)

    def segment(
        self, img: np.ndarray, spacing: tuple[float, float, float], centre: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """(X, Y, Z) float32 and spacing in mm to (canonical uint8 mask, float32 entropy map).

        `spacing` has no default because CineMA must be fed the 1 mm grid it was fine-tuned on.
        """
        if self.backend == "groundtruth":
            return self._groundtruth(img)

        probs = self._probs(img, spacing, centre)
        mask = probs.argmax(0).to(torch.uint8).cpu().numpy()
        entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(0)

        mask = canonicalise(mask, self.native)
        assert_canonical(mask, f"{self.ckpt} prediction")
        return mask, entropy.cpu().numpy().astype(np.float32)

    def _forward(self, x: torch.Tensor, tta: bool) -> torch.Tensor:
        """Mean softmax over seeds (and in-plane flips) of a (1, 1, X, Y, Z) input."""
        from cinema.segmentation.train import segmentation_forward

        # Identity plus in-plane flips. Fine-tuning used affine augmentation but no flips, so a
        # flip perturbs the model and not the anatomy. On 20 studies there was no LV/RV
        # confusion and the 4-flip mean beat no flip by 0.02-0.04 Dice.
        flips: list[tuple[int, ...]] = [(), (2,), (3,), (2, 3)] if tta else [()]
        total = None
        for net in self.nets:
            for f in flips:
                xf = torch.flip(x, f) if f else x
                p = torch.softmax(segmentation_forward(net, {"sax": xf}, {"sax": _PATCH}, torch.float32)["sax"], dim=1)
                if f:
                    p = torch.flip(p, f)  # undo the flip before averaging
                total = p if total is None else total + p
        return total / (len(self.nets) * len(flips))

    @torch.no_grad()
    def _probs(self, img: np.ndarray, spacing: tuple[float, float, float],
               centre: np.ndarray | None = None) -> torch.Tensor:
        """Mean softmax on the subject's grid, still in the checkpoint's native label order.

        two_pass: pass 1 on the full field of view locates the LV; pass 2 segments a 192x192
        window around it, normalised on the window as CineMA's training crops were. Outside the
        window is background. A given `centre` (the ED window, reused for ES) skips pass 1.
        """
        if self.crop == "none":
            centre = None
        if centre is None:
            t, (nx, ny, z) = _preprocess(img, spacing)
            full = self._forward(t[None, None].to(self.device), self.tta if self.crop == "none" else False)
            full = _postprocess(full[0, :, :nx, :ny, :z].cpu(), img.shape)
            if self.crop == "none":
                return full
            centre = lv_centre(canonicalise(full.argmax(0).numpy().astype(np.uint8), self.native), self.centre)
            if centre is None:  # no LV found: keep the full-field result
                self.last_centre = None
                return full
        self.last_centre = c = centre
        z = img.shape[2]
        nx = max(1, round(img.shape[0] * spacing[0] / _SPACING[0]))
        ny = max(1, round(img.shape[1] * spacing[1] / _SPACING[1]))

        r = _resample(img, spacing)  # (nx, ny, z) on the 1 mm grid
        px, py = _PATCH[0], _PATCH[1]
        cx, cy = (round(cc * s / sp) for cc, s, sp in zip(c, spacing[:2], _SPACING, strict=True))
        big = F.pad(r, (0, 0, py, py, px, px))  # room for a window near the image edge
        x0, y0 = cx + px - px // 2, cy + py - py // 2
        win = big[x0 : x0 + px, y0 : y0 + py]
        win = (win - win.min()) / (win.max() - win.min() + 1e-8)  # MONAI ScaleIntensityd, on the crop
        win = F.pad(win, (0, max(0, _PATCH[2] - z)))
        p = self._forward(win[None, None].to(self.device), self.tta)[0, :, :, :, :z].cpu()

        canvas = torch.zeros((p.shape[0], nx + 2 * px, ny + 2 * py, z))
        canvas[0] = 1.0  # background outside the window
        canvas[:, x0 : x0 + px, y0 : y0 + py] = p
        return _postprocess(canvas[:, px : px + nx, py : py + ny], img.shape)

    def _groundtruth(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the subject's ground truth, for direct callers of Segmenter.

        Volumes are indexed by a hash of the image bytes, masks kept zlib-compressed. Limit the
        scan with `segmentation.groundtruth_datasets`.
        """
        if self._gt is None:
            self._gt = {}
            sets = self.cfg.get_path("segmentation.groundtruth_datasets", ("ACDC", "MnMs", "MnMs2"))
            for s in data.load_all(self.cfg, tuple(sets)):
                if not s.has_gt:
                    continue
                for im, gt in ((s.img_ed, s.gt_ed), (s.img_es, s.gt_es)):
                    self._gt[_fingerprint(im)] = (zlib.compress(gt.tobytes()), gt.shape)
            log.info("groundtruth backend: indexed %d volumes", len(self._gt))

        hit = self._gt.get(_fingerprint(img))
        if hit is None:
            raise KeyError("groundtruth backend: this image is not in the dataset")
        blob, shape = hit
        mask = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(shape)
        return mask.copy(), np.zeros(shape, dtype=np.float32)  # ground truth has no uncertainty


def _fingerprint(img: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(img, dtype=np.float32).tobytes()).hexdigest()


# Disk layout, one directory per checkpoint:
# artifacts/{masks,entropy}/{ckpt}/{dataset}/{sid}_{ed,es}.{nii.gz,npy}
def _paths(cfg: Config, dataset: str, sid: str, ckpt: str) -> dict[str, Path]:
    m = artifacts(cfg, "masks", ckpt, dataset)
    e = artifacts(cfg, "entropy", ckpt, dataset)
    return {
        "mask_ed": m / f"{sid}_ed.nii.gz",
        "mask_es": m / f"{sid}_es.nii.gz",
        "ent_ed": e / f"{sid}_ed.npy",
        "ent_es": e / f"{sid}_es.npy",
    }


def run_dataset(cfg: Config, dataset: str, checkpoint: str | None = None) -> None:
    """Segment every subject of `dataset`, skipping those already on disk."""
    ckpt = checkpoint or cfg.segmentation.checkpoint
    cfg = Config(dict(cfg) | {"segmentation": dict(cfg.segmentation) | {"checkpoint": ckpt}})

    seg = Segmenter(cfg)
    loader = {"ACDC": data.load_acdc, "MnMs": data.load_mnms, "MnMs2": data.load_mnms2}[dataset]

    done = skipped = failed = 0
    for s in loader(cfg):
        p = _paths(cfg, dataset, s.subject_id, ckpt)
        if all(f.exists() for f in p.values()):
            skipped += 1
            continue
        try:
            for phase, img, gt in (("ed", s.img_ed, s.gt_ed), ("es", s.img_es, s.gt_es)):
                if seg.backend == "groundtruth":
                    # The Subject is at hand, so no image lookup is needed.
                    mask, ent = gt, np.zeros(gt.shape, dtype=np.float32)
                else:
                    # As in graph.py: with crop_from: ed, the ES window is the ED one.
                    reuse = phase == "es" and cfg.get_path("segmentation.crop_from") == "ed"
                    mask, ent = seg.segment(img, s.spacing_mm, centre=seg.last_centre if reuse else None)
                _save_mask(mask, s, p[f"mask_{phase}"])
                np.save(p[f"ent_{phase}"], ent)
        except LabelOrderError as e:
            # An unusable mask is not written and does not stop the run; a missing file means
            # Status.FAILED_SEGMENTATION.
            failed += 1
            log.error("%s: %s", s.subject_id, e)
            for f in p.values():
                f.unlink(missing_ok=True)
            continue
        done += 1
        if done % 10 == 0:
            log.info("%s/%s: %d segmented, %d already on disk", ckpt, dataset, done, skipped)

    log.info("%s/%s: done. %d segmented, %d skipped, %d failed", ckpt, dataset, done, skipped, failed)


def _save_mask(mask: np.ndarray, s: Subject, path: Path) -> None:
    assert_canonical(mask, f"{s.dataset}/{s.subject_id} -> {path.name}")
    affine = np.diag([*s.spacing_mm, 1.0])
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(path))


def load_mask(cfg: Config, dataset: str, sid: str, ckpt: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (mask_ed, mask_es), canonical uint8."""
    p = _paths(cfg, dataset, sid, ckpt)
    out = []
    for k in ("mask_ed", "mask_es"):
        if not p[k].exists():
            raise FileNotFoundError(f"{p[k]} — run `cmr segment --dataset {dataset} --ckpt {ckpt}`")
        out.append(np.asanyarray(nib.load(str(p[k])).dataobj).astype(np.uint8))
    return out[0], out[1]


def load_entropy(cfg: Config, dataset: str, sid: str, ckpt: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (entropy_ed, entropy_es), float32 in nats; the maximum is ln(4)."""
    p = _paths(cfg, dataset, sid, ckpt)
    out = []
    for k in ("ent_ed", "ent_es"):
        if not p[k].exists():
            raise FileNotFoundError(f"{p[k]} — run `cmr segment --dataset {dataset} --ckpt {ckpt}`")
        out.append(np.load(p[k]).astype(np.float32))
    return out[0], out[1]
