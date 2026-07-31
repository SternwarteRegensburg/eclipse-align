"""Automatic selection of the global alignment reference frame.

We want the reference to be a mid-range exposure whose corona is well exposed
across a wide radius: the inner core not clipped to white, the outer streamers
above the noise floor. The chosen frame anchors every transform, so it should
also be sharp.
"""

from __future__ import annotations

import logging

import numpy as np

from . import corona, moon
from .index import Frame

log = logging.getLogger(__name__)


def _exposure_quality(linear: np.ndarray, disk: moon.Disk) -> float:
    """Penalise clipping and emptiness; reward a broad usable tonal range."""
    h, w = linear.shape
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - disk.cx, yy - disk.cy)
    corona_region = (rr > disk.radius * 1.15) & (rr < disk.radius * 4.0)
    if not corona_region.any():
        return 0.0
    vals = linear[corona_region]
    clipped = float(np.mean(vals > 0.98))
    empty = float(np.mean(vals < 0.002))
    usable = 1.0 - clipped - empty
    return max(usable, 0.0)


def choose_reference(
    frames: list[Frame],
    load_linear,
    bracket_size: int,
    explicit_path=None,
) -> tuple[Frame, dict]:
    """Return (reference_frame, info).

    If *explicit_path* is given, that frame is used directly. Otherwise we
    sample frames from each exposure group, score them, and pick the highest
    combined exposure-quality and corona-detail score.

    *load_linear* is a callable ``frame -> linear greyscale ndarray``.
    """
    if explicit_path is not None:
        from pathlib import Path

        target = Path(explicit_path)
        for f in frames:
            if f.path == target or f.path.name == target.name:
                log.info("Using explicit reference frame %s", f.path.name)
                return f, {"reason": "explicit"}
        raise FileNotFoundError(f"Reference frame {explicit_path} not in input set")

    # sample a handful of cycles to keep this cheap on huge sets
    cycles = sorted({f.cycle for f in frames})
    sample_cycles = set(cycles[:: max(1, len(cycles) // 8)]) or set(cycles[:1])

    best_frame, best_score, scored = None, -np.inf, 0
    for f in frames:
        if f.cycle not in sample_cycles:
            continue
        # favour middle exposure groups
        mid = (bracket_size - 1) / 2.0
        group_bias = 1.0 - abs(f.exposure_group - mid) / (mid + 1e-6)
        linear = load_linear(f)
        disk = moon.detect_disk(linear)
        if not disk.valid():
            continue
        mask = moon.build_mask(linear.shape, disk, linear=linear)
        feat = corona.corona_feature(linear, disk.cx, disk.cy, f.exposure_time, mask)
        detail = corona.detail_score(feat, mask)
        quality = _exposure_quality(linear, disk)
        score = (0.5 + 0.5 * group_bias) * (quality * 2.0 + detail)
        scored += 1
        if score > best_score:
            best_score, best_frame = score, f

    if best_frame is None:
        log.warning("Reference scoring failed; defaulting to first frame")
        best_frame = frames[0]

    log.info(
        "Selected reference %s (group %d, score %.3f, from %d candidates)",
        best_frame.path.name, best_frame.exposure_group, best_score, scored,
    )
    return best_frame, {"score": best_score, "candidates": scored}
