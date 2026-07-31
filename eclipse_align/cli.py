"""Command-line entry point: ``python -m eclipse_align``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .pipeline import Config, run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eclipse_align",
        description="Align solar-eclipse exposure brackets on corona detail, "
                    "ignoring the lunar disk, and write 16-bit TIFFs.",
    )
    p.add_argument("--input", "-i", required=True, type=Path,
                   help="Directory of RAW frames.")
    p.add_argument("--output", "-o", required=True, type=Path,
                   help="Directory for aligned TIFFs and reports.")
    p.add_argument("--bracket-size", type=int, default=7,
                   help="Exposures per repeating bracket (default: 7).")
    p.add_argument("--align-downscale", type=int, default=2,
                   help="Extra downscale for alignment maths (default: 2).")
    p.add_argument("--motion", choices=["translation", "euclidean", "affine"],
                   default="euclidean",
                   help="Transform model (default: euclidean).")
    p.add_argument("--reference-file", default=None,
                   help="Force a specific frame as the reference (filename or "
                        "path). Default: auto-pick best mid-exposure frame.")
    p.add_argument("--workers", type=int, default=0,
                   help="Parallel workers (0 = all CPUs).")
    p.add_argument("--min-score", type=float, default=0.2,
                   help="ECC correlation below which a frame is flagged.")
    p.add_argument("--verbose", "-v", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = Config(
        input_dir=args.input,
        output_dir=args.output,
        bracket_size=args.bracket_size,
        align_downscale=args.align_downscale,
        motion=args.motion,
        reference_file=args.reference_file,
        workers=args.workers,
        min_score=args.min_score,
    )
    run(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
