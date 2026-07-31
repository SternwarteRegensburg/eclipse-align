"""Lunar disk detection and mask construction.

During totality the Moon is a dark circle surrounded by the bright inner
corona. We locate that circle so it (and a margin covering the limb,
prominences, and diamond-ring artefacts) can be excluded from alignment.

The detector is deliberately simple and robust: it finds the dark central
blob, takes its centroid, then estimates the radius from the radial profile of
the corona brightness (which rises sharply just outside the limb). For frames
where the disk is not detectable (very short exposures showing only
prominences, or very long exposures that wash out the limb) the caller should
borrow a disk from the nearest well-exposed frame in the same time-cycle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)


@dataclass
class Disk:
    """A detected lunar disk in image pixel coordinates."""

    cx: float
    cy: float
    radius: float
    confidence: float = 0.0

    def valid(self) -> bool:
        return self.radius > 0 and np.isfinite([self.cx, self.cy, self.radius]).all()


def detect_disk(linear: np.ndarray, sat_thresh: float = 0.98) -> Disk:
    """Estimate the lunar disk from a linear greyscale frame.

    Strategy:

    1. Smooth the image and threshold the dark central region (the Moon plus
       deep sky). The Moon is the large dark blob nearest the frame centre.
    2. Use the centroid of that blob as the disk centre.
    3. Sweep the azimuthally-averaged radial profile outward from the centre;
       the limb is where brightness first climbs through a fraction of the
       inner-corona peak.
    """
    img = linear.astype(np.float32)
    h, w = img.shape
    smooth = ndimage.gaussian_filter(img, sigma=max(h, w) / 400.0 + 1.0)

    # --- centre: darkest connected blob near the middle -------------------
    lo = np.percentile(smooth, 20)
    dark = smooth < lo
    labels, n = ndimage.label(dark)
    if n == 0:
        return Disk(w / 2, h / 2, 0.0, confidence=0.0)

    cy0, cx0 = h / 2, w / 2
    best_lbl, best_score = 0, -np.inf
    for lbl in range(1, n + 1):
        ys, xs = np.where(labels == lbl)
        area = len(xs)
        if area < (h * w) * 1e-4:
            continue
        cy, cx = ys.mean(), xs.mean()
        dist = np.hypot(cx - cx0, cy - cy0)
        score = area - dist * dist  # large + central wins
        if score > best_score:
            best_score, best_lbl = score, lbl
    ys, xs = np.where(labels == best_lbl)
    cx, cy = float(xs.mean()), float(ys.mean())

    # --- radius: radial brightness profile from the centre ----------------
    radius, conf = _radius_from_profile(smooth, cx, cy)
    return Disk(cx, cy, radius, confidence=conf)


def _radius_from_profile(img: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    """Find the limb radius as the steepest brightness rise near the centre."""
    h, w = img.shape
    max_r = int(min(cx, cy, w - cx, h - cy))
    if max_r < 4:
        return 0.0, 0.0

    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(xx - cx, yy - cy).astype(np.int32)
    r_flat = r.ravel()
    v_flat = img.ravel()
    nbins = max_r
    sums = np.bincount(r_flat, weights=v_flat, minlength=nbins + 1)[: nbins]
    counts = np.bincount(r_flat, minlength=nbins + 1)[: nbins]
    profile = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

    if profile.size < 6:
        return 0.0, 0.0
    grad = np.gradient(ndimage.gaussian_filter1d(profile, 2.0))
    # the limb is the strongest positive gradient in the inner third
    inner = slice(2, max(6, max_r // 2))
    seg = grad[inner]
    if seg.size == 0 or seg.max() <= 0:
        return float(max_r * 0.3), 0.1
    limb = int(np.argmax(seg)) + inner.start
    peak = profile[limb:].max() if limb < profile.size else profile.max()
    conf = float(seg.max() / (peak + 1e-6))
    return float(limb), min(conf, 1.0)


def build_mask(
    shape: tuple[int, int],
    disk: Disk,
    linear: np.ndarray | None = None,
    margin: float = 1.12,
    sat_thresh: float = 0.98,
    outer_radius: float | None = None,
) -> np.ndarray:
    """Return a float32 weight mask in [0, 1] for alignment.

    Zero inside the lunar disk scaled by *margin* (covers limb, prominences,
    diamond ring), zero on saturated pixels, and zero beyond *outer_radius*
    (deep sky). One elsewhere, with a soft cosine rolloff at the disk edge to
    avoid hard ringing in correlation.
    """
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - disk.cx, yy - disk.cy)

    inner = disk.radius * margin
    feather = max(disk.radius * 0.06, 2.0)
    mask = np.clip((rr - inner) / feather, 0.0, 1.0).astype(np.float32)

    if outer_radius is not None:
        outer_feather = max(outer_radius * 0.05, 4.0)
        outer = np.clip((outer_radius - rr) / outer_feather, 0.0, 1.0)
        mask *= outer.astype(np.float32)

    if linear is not None:
        mask[linear >= sat_thresh] = 0.0

    return mask
