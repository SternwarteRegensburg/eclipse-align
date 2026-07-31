"""RAW decoding helpers.

Two products are derived from each RAW file:

* a **linear** single-channel image (camera-native, demosaiced to greyscale,
  no gamma, no white balance) used for alignment maths; and
* a **developed** RGB image (white-balanced, 16-bit) used for the final
  aligned TIFF output.

Alignment runs on a downscaled copy of the linear image for speed; the
resulting transform is rescaled before being applied to the full-resolution
developed image.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def _require_rawpy():
    try:
        import rawpy
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "rawpy is required to decode RAW files. Install with "
            "`pip install rawpy`."
        ) from exc
    return rawpy


def decode_linear(path) -> np.ndarray:
    """Decode *path* to a float32 linear greyscale image in [0, 1].

    Uses a no-white-balance, no-gamma, half-size demosaic. Half-size keeps the
    Bayer pattern from introducing alignment artefacts and is plenty for
    registration. Returns shape (H, W).
    """
    rawpy = _require_rawpy()
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            use_camera_wb=False,
            use_auto_wb=False,
            user_wb=(1.0, 1.0, 1.0, 1.0),
            half_size=True,
            output_color=rawpy.ColorSpace.raw,
        )
    grey = rgb.astype(np.float32).mean(axis=2) / 65535.0
    return grey


def decode_developed(path, output_bps: int = 16) -> np.ndarray:
    """Decode *path* to a white-balanced linear RGB image for output.

    Camera white balance is applied; gamma is left linear so downstream HDR
    work sees scene-linear data. Returns uint16 (H, W, 3) when ``output_bps``
    is 16, else uint8.
    """
    rawpy = _require_rawpy()
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=output_bps,
            use_camera_wb=True,
        )
    return rgb


def downscale(image: np.ndarray, factor: int) -> np.ndarray:
    """Downscale a greyscale image by an integer *factor* using area averaging.

    Falls back to returning the input unchanged when ``factor <= 1``.
    """
    if factor <= 1:
        return image
    try:
        import cv2

        h, w = image.shape[:2]
        return cv2.resize(
            image, (w // factor, h // factor), interpolation=cv2.INTER_AREA
        )
    except ImportError:
        h, w = image.shape[:2]
        h2, w2 = h // factor, w // factor
        trimmed = image[: h2 * factor, : w2 * factor]
        return trimmed.reshape(h2, factor, w2, factor).mean(axis=(1, 3))


def median_brightness(path, factor: int = 8) -> float:
    """Cheap brightness proxy for EXIF-less exposure grouping."""
    return float(np.median(downscale(decode_linear(path), factor)))
