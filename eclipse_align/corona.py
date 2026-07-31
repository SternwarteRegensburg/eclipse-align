"""Turn a linear frame into an exposure-independent corona feature image.

The corona's brightness falls off steeply with radius and scales with exposure
time, so raw pixels from different brackets are not directly comparable. We:

1. divide by exposure time to recover (approximately) comparable radiance;
2. remove the steep radial falloff with a high-pass that subtracts an
   azimuthally-smooth background, so faint outer streamers stand out as much as
   the bright inner corona; and
3. normalise locally and apply the alignment mask.

The result emphasises radial streamer structure that is shared across all
exposures, which is what ECC then locks onto.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)


def radial_highpass(image: np.ndarray, cx: float, cy: float, n_radial: int = 0) -> np.ndarray:
    """Subtract the azimuthal-mean radial background from *image*.

    For each pixel we estimate the mean brightness at its radius and subtract
    it, flattening the corona's steep radial gradient while preserving angular
    (streamer) structure.
    """
    h, w = image.shape
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(xx - cx, yy - cy)
    r_int = r.astype(np.int32)
    nbins = int(r_int.max()) + 1
    sums = np.bincount(r_int.ravel(), weights=image.ravel(), minlength=nbins)
    counts = np.bincount(r_int.ravel(), minlength=nbins)
    profile = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    profile = ndimage.gaussian_filter1d(profile, 2.0)
    background = profile[r_int]
    return image - background


def corona_feature(
    linear: np.ndarray,
    cx: float,
    cy: float,
    exposure_time: float | None,
    mask: np.ndarray | None = None,
    log_compress: bool = True,
) -> np.ndarray:
    """Produce the exposure-independent corona feature image.

    Returns a float32 image centred near zero, masked to the corona region.
    """
    img = linear.astype(np.float32)

    if exposure_time and exposure_time > 0:
        img = img / float(exposure_time)

    if log_compress:
        img = np.log1p(np.clip(img, 0.0, None))

    hp = radial_highpass(img, cx, cy)

    # local contrast normalisation to equalise inner vs outer streamers
    local_std = ndimage.gaussian_filter(hp * hp, sigma=8.0)
    local_std = np.sqrt(np.clip(local_std, 1e-12, None))
    feat = hp / (local_std + 1e-6)

    # emphasise edges/streamers, which are exposure-robust
    feat = np.clip(feat, -6.0, 6.0)

    if mask is not None:
        feat = feat * mask
        nz = mask > 0
        if nz.any():
            feat[nz] -= feat[nz].mean()
            feat = feat * mask

    return feat.astype(np.float32)


def detail_score(feature: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Score how much usable corona structure a feature image carries.

    Used for reference-frame selection: higher means more sharp streamer
    detail spread over the masked region.
    """
    if mask is not None:
        sel = mask > 0
        if not sel.any():
            return 0.0
        vals = feature[sel]
    else:
        vals = feature.ravel()
    grad = np.gradient(feature)
    gmag = np.hypot(grad[0], grad[1])
    if mask is not None:
        gmag = gmag[mask > 0]
    return float(np.std(vals) * 0.5 + np.mean(np.abs(gmag)))
