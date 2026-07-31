"""Apply an estimated transform to a full-resolution frame and write the
aligned 16-bit TIFF.

The registration matrix maps **reference -> frame** coordinates. To resample
the moving frame into reference space we warp with the inverse, which OpenCV's
``warpAffine`` does directly when given ``WARP_INVERSE_MAP``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _require_cv2():
    import cv2

    return cv2


def warp_to_reference(
    image: np.ndarray,
    matrix_full: np.ndarray,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """Resample *image* (H, W, C) into reference space.

    *matrix_full* maps reference->frame at full resolution; we apply it with
    ``WARP_INVERSE_MAP`` so each output (reference) pixel samples the frame.
    """
    cv2 = _require_cv2()
    h, w = out_shape
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(
        image, matrix_full, (w, h),
        flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return warped


def write_tiff(path: Path, image: np.ndarray) -> None:
    """Write *image* as a lossless 16-bit TIFF.

    Accepts uint16 or float; floats are assumed normalised in [0, 1].
    """
    try:
        import tifffile
    except ImportError as exc:  # pragma: no cover
        raise ImportError("tifffile is required to write output TIFFs.") from exc

    if image.dtype != np.uint16:
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0.0, 1.0)
            image = (image * 65535.0 + 0.5).astype(np.uint16)
        else:
            image = image.astype(np.uint16)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), image, compression="deflate")


def output_name(frame, out_dir: Path) -> Path:
    """Build the output TIFF path, preserving the source stem and exposure."""
    stem = frame.path.stem
    return Path(out_dir) / f"{stem}_aligned.tif"
