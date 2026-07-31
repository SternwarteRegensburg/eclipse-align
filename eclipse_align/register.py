"""Estimate the rigid transform that maps each frame onto the reference.

Pipeline per frame:

1. **Phase correlation** on the masked corona feature gives a robust initial
   translation estimate, immune to the large brightness differences between
   exposures.
2. **ECC refinement** (OpenCV ``findTransformECC`` with a Euclidean model:
   translation + small rotation) polishes the estimate to sub-pixel accuracy.

Transforms are expressed as 2x3 affine matrices that map reference coordinates
to frame coordinates at the *alignment* (downscaled) resolution, plus a helper
to rescale them to full resolution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Transform:
    """Rigid transform result for one frame."""

    matrix: np.ndarray            # 2x3 affine at alignment resolution
    score: float = 0.0            # ECC correlation coefficient in [0, 1]
    converged: bool = False
    dx: float = 0.0
    dy: float = 0.0
    angle: float = 0.0            # degrees

    @staticmethod
    def identity() -> "Transform":
        return Transform(matrix=np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "opencv-python(-headless) is required for registration."
        ) from exc
    return cv2


def phase_translation(ref_feat: np.ndarray, mov_feat: np.ndarray) -> tuple[float, float]:
    """Return (dx, dy) translating *mov_feat* onto *ref_feat* via phase corr."""
    cv2 = _require_cv2()
    win = cv2.createHanningWindow(ref_feat.shape[::-1], cv2.CV_32F)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(
        np.ascontiguousarray(ref_feat, np.float32),
        np.ascontiguousarray(mov_feat, np.float32),
        win,
    )
    return float(shift_x), float(shift_y)


def register_pair(
    ref_feat: np.ndarray,
    mov_feat: np.ndarray,
    init: np.ndarray | None = None,
    motion: str = "euclidean",
    iters: int = 100,
    eps: float = 1e-5,
) -> Transform:
    """Register *mov_feat* to *ref_feat*.

    *init* is an optional 2x3 seed matrix (e.g. a neighbour's transform). The
    returned matrix maps reference pixels to moving-frame pixels.
    """
    cv2 = _require_cv2()
    mode = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }[motion]

    warp = (init.astype(np.float32).copy() if init is not None
            else np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))

    if init is None:
        dx, dy = phase_translation(ref_feat, mov_feat)
        warp[0, 2], warp[1, 2] = dx, dy

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    converged, score = True, 0.0
    try:
        score, warp = cv2.findTransformECC(
            ref_feat, mov_feat, warp, mode, criteria, None, 5,
        )
    except cv2.error as exc:
        log.debug("ECC failed to converge: %s", exc)
        converged = False

    angle = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
    return Transform(
        matrix=warp.astype(np.float32),
        score=float(score),
        converged=converged,
        dx=float(warp[0, 2]),
        dy=float(warp[1, 2]),
        angle=angle,
    )


def rescale_matrix(matrix: np.ndarray, factor: int) -> np.ndarray:
    """Rescale a 2x3 transform from alignment resolution to full resolution.

    Rotation is scale-invariant; only the translation column scales by
    *factor*.
    """
    if factor <= 1:
        return matrix.copy()
    out = matrix.copy()
    out[0, 2] *= factor
    out[1, 2] *= factor
    return out


def invert_matrix(matrix: np.ndarray) -> np.ndarray:
    """Invert a 2x3 affine (ref->frame becomes frame->ref) for warping output."""
    cv2 = _require_cv2()
    return cv2.invertAffineTransform(matrix)
