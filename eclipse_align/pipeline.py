"""Orchestrate the full alignment run.

Stages:
1. Index and group frames.
2. Pick the reference frame and build its corona feature at alignment scale.
3. For every frame (in parallel): decode, detect the Moon, build the corona
   feature, register to the reference, warp the developed full-res image into
   reference space, and write a 16-bit TIFF.
4. Write a transforms CSV and a short QC report.

A single worker decodes each RAW once at half size (for alignment) and once at
full size (for output), so we never re-read a file.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import corona, io_raw, moon, reference, register, warp
from .index import Frame, build_index

log = logging.getLogger(__name__)


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    bracket_size: int = 7
    align_downscale: int = 2          # extra downscale on top of half-size decode
    motion: str = "euclidean"
    reference_file: str | None = None
    workers: int = 0                  # 0 -> os.cpu_count()
    min_score: float = 0.2            # ECC score below this is flagged
    ecc_iters: int = 100


@dataclass
class FrameResult:
    index: int
    name: str
    exposure_group: int
    score: float
    converged: bool
    dx: float
    dy: float
    angle: float
    disk_cx: float
    disk_cy: float
    disk_r: float
    ok: bool


# --- worker globals (populated per process via initializer) ----------------
_REF_FEAT: np.ndarray | None = None
_REF_SHAPE: tuple[int, int] | None = None
_CFG: Config | None = None


def _init_worker(ref_feat, ref_shape, cfg):
    global _REF_FEAT, _REF_SHAPE, _CFG
    _REF_FEAT = ref_feat
    _REF_SHAPE = ref_shape
    _CFG = cfg


def _aligned_linear(path, align_downscale):
    linear = io_raw.decode_linear(path)
    return io_raw.downscale(linear, align_downscale), linear.shape


def _feature_for(linear_aligned, exposure_time):
    disk = moon.detect_disk(linear_aligned)
    if not disk.valid():
        disk = moon.Disk(
            linear_aligned.shape[1] / 2, linear_aligned.shape[0] / 2,
            min(linear_aligned.shape) * 0.15, confidence=0.0,
        )
    mask = moon.build_mask(linear_aligned.shape, disk, linear=linear_aligned)
    feat = corona.corona_feature(
        linear_aligned, disk.cx, disk.cy, exposure_time, mask,
    )
    return feat, disk


def _process_frame(frame: Frame) -> FrameResult:
    cfg, ref_feat, ref_shape = _CFG, _REF_FEAT, _REF_SHAPE
    out_path = warp.output_name(frame, cfg.output_dir)

    aligned, _ = _aligned_linear(frame.path, cfg.align_downscale)
    feat, disk = _feature_for(aligned, frame.exposure_time)

    tf = register.register_pair(
        ref_feat, feat, motion=cfg.motion, iters=cfg.ecc_iters,
    )

    developed = io_raw.decode_developed(frame.path)
    factor = int(round(developed.shape[1] / aligned.shape[1]))
    matrix_full = register.rescale_matrix(tf.matrix, factor)
    warped = warp.warp_to_reference(developed, matrix_full, ref_shape)
    warp.write_tiff(out_path, warped)

    ok = tf.converged and tf.score >= cfg.min_score
    return FrameResult(
        index=frame.index, name=frame.path.name,
        exposure_group=frame.exposure_group, score=tf.score,
        converged=tf.converged, dx=tf.dx, dy=tf.dy, angle=tf.angle,
        disk_cx=disk.cx, disk_cy=disk.cy, disk_r=disk.radius, ok=ok,
    )


def run(cfg: Config) -> list[FrameResult]:
    """Execute the full pipeline and return per-frame results."""
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    frames = build_index(
        cfg.input_dir, cfg.bracket_size,
        brightness_fn=lambda f: io_raw.median_brightness(f.path),
    )

    # --- reference -------------------------------------------------------
    ref_frame, info = reference.choose_reference(
        frames,
        load_linear=lambda f: io_raw.downscale(
            io_raw.decode_linear(f.path), cfg.align_downscale
        ),
        bracket_size=cfg.bracket_size,
        explicit_path=cfg.reference_file,
    )
    ref_aligned, _ = _aligned_linear(ref_frame.path, cfg.align_downscale)
    ref_feat, ref_disk = _feature_for(ref_aligned, ref_frame.exposure_time)
    ref_full = io_raw.decode_developed(ref_frame.path)
    ref_shape = ref_full.shape[:2]
    log.info("Reference %s, output shape %s", ref_frame.path.name, ref_shape)

    # --- align every frame ----------------------------------------------
    workers = cfg.workers or os.cpu_count() or 1
    results: list[FrameResult] = []
    log.info("Aligning %d frames with %d workers", len(frames), workers)

    if workers == 1:
        _init_worker(ref_feat, ref_shape, cfg)
        for f in frames:
            results.append(_process_frame(f))
            _log_progress(results, len(frames))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(ref_feat, ref_shape, cfg),
        ) as ex:
            futs = {ex.submit(_process_frame, f): f for f in frames}
            for fut in as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as exc:  # pragma: no cover
                    f = futs[fut]
                    log.error("Frame %s failed: %s", f.path.name, exc)
                _log_progress(results, len(frames))

    results.sort(key=lambda r: r.index)
    _write_report(cfg, results, ref_frame, info)
    return results


def _log_progress(results, total):
    n = len(results)
    if n % 50 == 0 or n == total:
        ok = sum(1 for r in results if r.ok)
        log.info("  %d/%d aligned (%d ok)", n, total, ok)


def _write_report(cfg, results, ref_frame, info):
    csv_path = cfg.output_dir / "transforms.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    flagged = [r for r in results if not r.ok]
    log.info("Wrote %s", csv_path)
    log.info(
        "Done: %d frames, %d flagged (score < %.2f or not converged). "
        "Reference: %s",
        len(results), len(flagged), cfg.min_score, ref_frame.path.name,
    )
    if flagged:
        log.warning(
            "Flagged frames (review these): %s",
            ", ".join(r.name for r in flagged[:20])
            + (" ..." if len(flagged) > 20 else ""),
        )
