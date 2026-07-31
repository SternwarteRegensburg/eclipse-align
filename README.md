# eclipse_align

Align thousands of solar-eclipse RAW frames (repeating exposure brackets, shot
on a tracking mount) onto a common reference using **corona streamer detail**,
while **ignoring the lunar disk**. Outputs corona-registered 16-bit TIFFs ready
for downstream HDR stacking.

> First draft. The algorithm is implemented end to end but has **not yet been
> validated on real frames** — masking and alignment thresholds need tuning
> against sample RAWs (one full 7-exposure bracket cycle is ideal).

## Why corona alignment (not the Moon)

During totality the Moon drifts relative to the corona. Stacking on the Moon
blurs the corona; stacking on the corona is what reveals streamer detail. So we
mask out the lunar disk (plus a margin for the limb, prominences, and
diamond-ring artefacts) and lock alignment onto the corona instead.

## How it works

1. **Index** — scan the input dir, read EXIF shutter speed + timestamp, sort by
   time, group frames into the repeating bracket (default 7). Falls back to
   brightness clustering if EXIF is missing.
2. **Reference** — auto-pick a sharp, well-exposed mid-range frame as the anchor
   (or force one with `--reference-file`).
3. **Corona feature** — per frame: decode RAW linearly, divide by exposure time,
   subtract the azimuthal radial background (so faint outer streamers matter as
   much as the bright inner corona), normalise locally. This makes frames of
   wildly different exposures directly comparable.
4. **Mask** — detect the dark lunar disk, zero it out (plus margin), zero
   saturated pixels and deep sky.
5. **Register** — phase correlation seeds a translation, then OpenCV ECC
   (Euclidean: translation + small rotation) refines to sub-pixel accuracy.
6. **Warp & write** — resample the full-res developed frame into reference space
   and save a lossless 16-bit TIFF. A `transforms.csv` logs every transform and
   its correlation score; low-scoring frames are flagged for review.

## Install

```bash
pip install -r requirements.txt
```

Requires `rawpy` (libRaw), `opencv-python-headless`, `tifffile`, `ExifRead`,
plus numpy/scipy.

## Usage

```bash
python -m eclipse_align \
    --input ./raws \
    --output ./aligned \
    --bracket-size 7 \
    --motion euclidean \
    --align-downscale 2 \
    --workers 8
```

Key options:

| Option | Meaning |
| --- | --- |
| `--bracket-size` | Exposures per repeating cycle (default 7). |
| `--motion` | `translation`, `euclidean` (default), or `affine`. |
| `--reference-file` | Force a specific anchor frame. |
| `--align-downscale` | Extra downscale for alignment maths (speed vs accuracy). |
| `--min-score` | ECC score below which a frame is flagged. |
| `--workers` | Parallel processes (0 = all CPUs). |

## Module layout

| File | Responsibility |
| --- | --- |
| `index.py` | File discovery, EXIF, bracket grouping, ordering. |
| `io_raw.py` | RAW decode (linear for alignment, developed for output). |
| `moon.py` | Lunar disk detection and mask building. |
| `corona.py` | Exposure-independent corona feature + detail scoring. |
| `reference.py` | Automatic reference-frame selection. |
| `register.py` | Phase correlation + multi-scale ECC registration. |
| `warp.py` | Apply transforms, write 16-bit TIFFs. |
| `pipeline.py` | Orchestration + multiprocessing. |
| `cli.py` | Command-line interface. |

## Known limitations / next steps

- Needs validation + threshold tuning on real RAWs.
- Moon detection on extreme exposures (only prominences, or washed-out limb)
  should borrow the disk from the nearest good frame in the same time-cycle —
  not yet implemented (currently falls back to a centred default disk).
- Temporal-neighbour transform seeding (faster, more robust on big drift) is
  designed for but not yet wired in; each frame is currently aligned
  independently via phase correlation.
- A blink/diff QC preview for spot-checking alignment would help.
