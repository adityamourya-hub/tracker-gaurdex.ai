"""CLI script to generate synthetic conveyor footage and ground-truth JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from conveyor_vision.config import load_config
from conveyor_vision.logging_utils import configure_logging, get_logger
from conveyor_vision.synthetic import generate_synthetic_conveyor_video

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line flags for synthetic conveyor video generation.

    Defines paths for configuration, output MP4 video, ground-truth JSON,
    simulation duration, frame rate, and deterministic random seed.

    Returns:
        Parsed ``argparse.Namespace`` containing CLI options.
    """
    logger.debug("Entering parse_args")
    parser = argparse.ArgumentParser(description="Generate synthetic conveyor test video and ground truth.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--output-video", type=str, default="data/synthetic_conveyor.mp4", help="Output MP4 path.")
    parser.add_argument("--output-gt", type=str, default="data/synthetic_gt.json", help="Output ground-truth JSON.")
    parser.add_argument("--duration", type=float, default=16.0, help="Video duration in seconds.")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate in FPS.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    logger.debug("Exiting parse_args: video=%s duration=%.2f", args.output_video, args.duration)
    return args


def main() -> None:
    """Execute synthetic video generation from CLI arguments and print summary.

    Loads calibration and trigger-line geometry from the specified YAML config,
    generates the perspective-warped video and ground-truth JSON, and logs totals.

    Returns:
        None. Writes output files to disk and prints JSON summary to stdout.
    """
    args = parse_args()
    cfg = load_config(args.config)
    configure_logging(cfg.system.log_level, "conveyor_vision")
    logger.debug("Entering generate_synthetic.main: config=%s", args.config)

    summary = generate_synthetic_conveyor_video(
        output_video_path=Path(args.output_video),
        output_gt_path=Path(args.output_gt),
        calibration_cfg=cfg.calibration,
        duration_s=args.duration,
        fps=args.fps,
        trigger_x_m=cfg.counter.trigger_x_m,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    logger.debug("Exiting generate_synthetic.main")


if __name__ == "__main__":
    main()
