"""Scan the input directory, read capture metadata, and group frames into
exposure brackets.

Each captured frame becomes a :class:`Frame`. Frames are sorted by capture
time and tagged with a ``bracket_index`` (which slot of the repeating
N-exposure cycle they belong to) and an ``exposure_group`` (which distinct
shutter speed they share). When EXIF is unavailable we fall back to
clustering the per-frame median brightness into ``bracket_size`` levels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RAW_SUFFIXES = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".rw2", ".orf", ".pef"}


@dataclass
class Frame:
    """A single captured RAW frame and its derived metadata."""

    path: Path
    index: int = -1                       # position in time-sorted sequence
    exposure_time: float | None = None    # seconds
    timestamp: float | None = None        # epoch seconds, for ordering
    exposure_group: int = -1              # 0..bracket_size-1, slowest->fastest
    bracket_index: int = -1               # slot within the repeating cycle
    cycle: int = -1                       # which repetition of the cycle
    extras: dict = field(default_factory=dict)


def find_raw_files(input_dir: Path) -> list[Path]:
    """Return all RAW files under *input_dir*, sorted by name."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in RAW_SUFFIXES
    ]
    if not files:
        raise FileNotFoundError(f"No RAW files found in {input_dir}")
    log.info("Found %d RAW files in %s", len(files), input_dir)
    return files


def _read_exif(path: Path) -> tuple[float | None, float | None]:
    """Return (exposure_time_seconds, timestamp_epoch) from EXIF, or Nones."""
    try:
        import exifread
    except ImportError:
        return None, None

    try:
        with open(path, "rb") as fh:
            tags = exifread.process_file(fh, details=False)
    except Exception as exc:  # pragma: no cover - corrupt files
        log.warning("EXIF read failed for %s: %s", path.name, exc)
        return None, None

    exposure = None
    exp_tag = tags.get("EXIF ExposureTime") or tags.get("Image ExposureTime")
    if exp_tag is not None:
        try:
            exposure = float(Fraction(str(exp_tag.values[0])))
        except (ValueError, ZeroDivisionError, IndexError, TypeError):
            exposure = None

    timestamp = None
    dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
    subsec = tags.get("EXIF SubSecTimeOriginal")
    if dt_tag is not None:
        from datetime import datetime

        try:
            dt = datetime.strptime(str(dt_tag.values), "%Y:%m:%d %H:%M:%S")
            timestamp = dt.timestamp()
            if subsec is not None:
                timestamp += float(f"0.{subsec.values}")
        except (ValueError, TypeError):
            timestamp = None

    return exposure, timestamp


def _quantize_to_groups(values: np.ndarray, n_groups: int) -> np.ndarray:
    """Assign each value to one of *n_groups* ordered bins via 1-D k-means.

    Returns group ids in 0..n_groups-1 ordered by ascending value (so group 0
    is the longest exposure / brightest, depending on caller's value choice).
    """
    values = np.asarray(values, dtype=float)
    n_groups = min(n_groups, len(np.unique(values))) or 1
    # initialise centres at evenly spaced quantiles
    centres = np.quantile(values, np.linspace(0, 1, n_groups))
    for _ in range(50):
        labels = np.argmin(np.abs(values[:, None] - centres[None, :]), axis=1)
        new = centres.copy()
        for k in range(n_groups):
            sel = values[labels == k]
            if len(sel):
                new[k] = sel.mean()
        if np.allclose(new, centres):
            break
        centres = new
    order = np.argsort(centres)
    remap = np.empty(n_groups, dtype=int)
    remap[order] = np.arange(n_groups)
    return remap[labels]


def assign_exposure_groups(
    frames: list[Frame],
    bracket_size: int,
    brightness_fn=None,
) -> None:
    """Populate ``exposure_group`` for each frame.

    Uses EXIF exposure times when available for every frame; otherwise falls
    back to clustering a brightness proxy from *brightness_fn(frame) -> float*.
    Group 0 is the **longest** exposure (most outer corona), group
    ``bracket_size-1`` the shortest.
    """
    exposures = [f.exposure_time for f in frames]
    if all(e is not None for e in exposures):
        uniq = sorted(set(exposures))
        if len(uniq) <= bracket_size:
            # exposures map cleanly onto distinct shutter speeds
            longest_first = sorted(uniq, reverse=True)
            lut = {v: i for i, v in enumerate(longest_first)}
            for f in frames:
                f.exposure_group = lut[f.exposure_time]
            log.info("Exposure groups from EXIF shutter speeds: %s", longest_first)
            return
        # more distinct values than slots: quantise the (log) exposures
        labels = _quantize_to_groups(np.log(np.array(exposures)), bracket_size)
        # label 0 == shortest here; invert so 0 == longest
        for f, lab in zip(frames, labels):
            f.exposure_group = bracket_size - 1 - int(lab)
        log.info("Exposure groups from clustered EXIF exposure times")
        return

    if brightness_fn is None:
        raise ValueError(
            "EXIF exposure times missing and no brightness_fn fallback provided"
        )
    log.warning("EXIF exposure times incomplete; clustering by brightness proxy")
    bright = np.array([brightness_fn(f) for f in frames], dtype=float)
    labels = _quantize_to_groups(bright, bracket_size)  # 0 == darkest
    for f, lab in zip(frames, labels):
        f.exposure_group = bracket_size - 1 - int(lab)  # 0 == brightest/longest


def order_and_cycle(frames: list[Frame], bracket_size: int) -> None:
    """Sort frames by capture time (falling back to filename) and tag each with
    its sequential ``index``, ``cycle`` number, and ``bracket_index`` slot."""
    have_time = all(f.timestamp is not None for f in frames)
    if have_time:
        frames.sort(key=lambda f: f.timestamp)
    else:
        log.warning("Timestamps incomplete; ordering by filename")
        frames.sort(key=lambda f: f.path.name)

    for i, f in enumerate(frames):
        f.index = i
        f.cycle = i // bracket_size
        f.bracket_index = i % bracket_size


def build_index(
    input_dir: Path,
    bracket_size: int,
    brightness_fn=None,
) -> list[Frame]:
    """End-to-end: discover files, read metadata, group and order frames."""
    paths = find_raw_files(input_dir)
    frames = [Frame(path=p) for p in paths]
    for f in frames:
        f.exposure_time, f.timestamp = _read_exif(f.path)

    order_and_cycle(frames, bracket_size)
    assign_exposure_groups(frames, bracket_size, brightness_fn=brightness_fn)

    n = len(frames)
    if n % bracket_size:
        log.warning(
            "Frame count %d is not a multiple of bracket_size %d; last cycle "
            "is incomplete.", n, bracket_size,
        )
    return frames
