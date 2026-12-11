"""One-command assignment demo recorder: generate, evaluate, and render."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from conveyor_vision.config import load_config
from conveyor_vision.logging_utils import configure_logging, get_logger
from conveyor_vision.synthetic import generate_synthetic_conveyor_video
from scripts.run_pipeline import run_video

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the automated end-to-end demo recorder.

    Allows customizing config path, generated video/GT paths, output annotated
    demo video path, metrics JSON path, simulation length, and seed.

    Returns:
        Parsed ``argparse.Namespace`` containing demo generation paths.
    """
    logger.debug("Entering record_demo.parse_args")
    parser = argparse.ArgumentParser(description="Generate synthetic footage, run pipeline, and record demo MP4.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML configuration.")
    parser.add_argument("--raw-video", type=str, default="data/synthetic_conveyor.mp4", help="Raw synthetic MP4 path.")
    parser.add_argument("--gt", type=str, default="data/synthetic_gt.json", help="Ground-truth JSON output path.")
    parser.add_argument("--demo-video", type=str, default="data/demo_annotated.mp4", help="Annotated demo MP4 path.")
    parser.add_argument("--metrics", type=str, default="data/demo_metrics.json", help="Demo metrics JSON path.")
    parser.add_argument("--duration", type=float, default=16.0, help="Synthetic video duration in seconds.")
    parser.add_argument("--fps", type=float, default=30.0, help="Video frame rate in FPS.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()
    logger.debug("Exiting record_demo.parse_args: demo_video=%s", args.demo_video)
    return args


def record_demo(
    config_path: str = "configs/default.yaml",
    raw_video: str = "data/synthetic_conveyor.mp4",
    gt_path: str = "data/synthetic_gt.json",
    demo_video: str = "data/demo_annotated.mp4",
    metrics_path: str = "data/demo_metrics.json",
    duration_s: float = 16.0,
    fps: float = 30.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate synthetic footage, execute the full pipeline, and print summary.

    Combines synthetic conveyor generation, full pipeline execution with HUD
    rendering, and ground-truth accuracy scoring into a single deterministic
    entry point for assignment demonstration.

    Args:
        config_path: Path to YAML pipeline config.
        raw_video: Destination for raw synthetic conveyor MP4.
        gt_path: Destination for per-frame ground-truth JSON.
        demo_video: Destination for HUD-annotated demo MP4.
        metrics_path: Destination for per-frame metrics and summary JSON.
        duration_s: Synthetic sequence length in seconds.
        fps: Frame rate in frames per second.
        seed: Random seed for reproducibility.

    Returns:
        Combined dictionary containing generation metadata and pipeline evaluation.
    """
    logger.debug("Entering record_demo: config=%s demo_video=%s", config_path, demo_video)
    cfg = load_config(config_path)
    configure_logging(cfg.system.log_level, "conveyor_vision")

    gen_summary = generate_synthetic_conveyor_video(
        output_video_path=Path(raw_video),
        output_gt_path=Path(gt_path),
        calibration_cfg=cfg.calibration,
        duration_s=duration_s,
        fps=fps,
        trigger_x_m=cfg.counter.trigger_x_m,
        seed=seed,
    )

    run_summary = run_video(
        config_path=config_path,
        video_source=raw_video,
        output_video=demo_video,
        output_metrics=metrics_path,
        gt_path=gt_path,
        display=False,
    )

    combined: Dict[str, object] = {
        "generated": gen_summary,
        "pipeline": run_summary,
        "artifacts": {
            "raw_video": raw_video,
            "ground_truth": gt_path,
            "demo_annotated_video": demo_video,
            "metrics_json": metrics_path,
        },
    }
    ev = run_summary.get("evaluation", {})
    print("\n=== Conveyor Vision Demo Summary ===")
    print(f"Annotated Demo Video : {demo_video}")
    print(f"Count (Pred / GT)    : {int(ev.get('predicted_count', 0))} / {int(ev.get('ground_truth_count', 0))} "
          f"(Accuracy: {100.0 * float(ev.get('counting_accuracy', 0.0)):.2f}%)")
    print(f"Belt Speed MAE       : {float(ev.get('belt_speed_mae_mps', 0.0)):.4f} m/s")
    print(f"Object Speed MAE     : {float(ev.get('object_speed_mae_mps', 0.0)):.4f} m/s")
    print(f"Stop-State Accuracy  : {100.0 * float(ev.get('stop_state_accuracy', 0.0)):.2f}%")
    print(f"Mean / p95 Latency   : {float(ev.get('mean_latency_ms', 0.0)):.2f} ms / "
          f"{float(ev.get('p95_latency_ms', 0.0)):.2f} ms")
    print("====================================\n")
    print(json.dumps(combined, indent=2))
    logger.debug("Exiting record_demo")
    return combined


def main() -> None:
    """CLI entrypoint invoking ``record_demo`` with parsed command-line arguments.

    Parses user paths and simulation settings and runs the complete demo
    recording workflow.

    Returns:
        None.
    """
    args = parse_args()
    logger.debug("Entering record_demo.main")
    record_demo(
        config_path=args.config,
        raw_video=args.raw_video,
        gt_path=args.gt,
        demo_video=args.demo_video,
        metrics_path=args.metrics,
        duration_s=args.duration,
        fps=args.fps,
        seed=args.seed,
    )
    logger.debug("Exiting record_demo.main")


if __name__ == "__main__":
    main()
