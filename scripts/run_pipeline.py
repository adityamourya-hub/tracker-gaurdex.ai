"""CLI runner for the conveyor vision pipeline with optional GT benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from conveyor_vision.config import load_config
from conveyor_vision.logging_utils import configure_logging, get_logger
from conveyor_vision.pipeline import ConveyorPipeline
from conveyor_vision.visualizer import PipelineVisualizer

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for running the conveyor vision pipeline on a video.

    Configures input video source, optional annotated output MP4, optional
    ground-truth JSON for quantitative evaluation, and JSON metrics export path.

    Returns:
        Parsed ``argparse.Namespace`` with execution paths.
    """
    logger.debug("Entering run_pipeline.parse_args")
    parser = argparse.ArgumentParser(description="Run real-time conveyor vision pipeline on video.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--video", type=str, required=True, help="Input video file path or camera index.")
    parser.add_argument("--output-video", type=str, default=None, help="Optional annotated output MP4 path.")
    parser.add_argument("--output-metrics", type=str, default=None, help="Optional output metrics JSON path.")
    parser.add_argument("--gt", type=str, default=None, help="Optional ground-truth JSON for evaluation.")
    parser.add_argument("--display", action="store_true", help="Show live OpenCV preview window.")
    args = parser.parse_args()
    logger.debug("Exiting run_pipeline.parse_args: video=%s", args.video)
    return args


def evaluate_against_ground_truth(
    predictions: List[Dict[str, object]],
    gt_path: Path,
) -> Dict[str, float]:
    """Compute counting, belt-speed, stop-detection, and object-speed accuracy.

    Aligns per-frame predictions against ground-truth JSON frames, matching
    predicted object positions to nearest ground-truth parcels within 0.25m to
    measure per-object speed MAE alongside belt speed MAE and count accuracy.

    Args:
        predictions: Per-frame prediction dictionaries collected during the run.
        gt_path: Filesystem path to the ground-truth JSON document.

    Returns:
        Dictionary of summary validation metrics (count error, MAEs, latency).
    """
    logger.debug("Entering evaluate_against_ground_truth: frames=%d gt=%s", len(predictions), gt_path)
    with gt_path.open("r", encoding="utf-8") as handle:
        gt_data = json.load(handle)

    gt_frames = gt_data["frames"]
    n = min(len(predictions), len(gt_frames))

    belt_errors: List[float] = []
    obj_errors: List[float] = []
    stop_correct = 0
    latencies: List[float] = []

    for idx in range(n):
        pred = predictions[idx]
        gt_f = gt_frames[idx]
        latencies.append(float(pred["processing_ms"]))

        # Skip initial 2 warmup frames for steady-state optical flow error
        if idx >= 2:
            belt_errors.append(abs(float(pred["belt_speed_mps"]) - float(gt_f["belt_speed_mps"])))
            if bool(pred["is_stopped"]) == bool(gt_f["is_stopped"]):
                stop_correct += 1

        # Match predicted objects to nearest GT parcel in world meters
        gt_objs = gt_f.get("objects", [])
        pred_objs = pred.get("objects", [])
        for po in pred_objs:
            px, py = po["world_xy_m"]
            best_dist = 999.0
            best_gt_speed: Optional[float] = None
            for go in gt_objs:
                gx, gy = go["center_world_m"]
                dist = float(np.hypot(px - gx, py - gy))
                if dist < best_dist:
                    best_dist = dist
                    best_gt_speed = float(go["speed_mps"])
            if best_gt_speed is not None and best_dist <= 0.28:
                obj_errors.append(abs(float(po["speed_mps"]) - best_gt_speed))

    pred_final_count = int(predictions[n - 1]["cumulative_count"]) if n > 0 else 0
    gt_final_count = int(gt_frames[n - 1]["cumulative_count"]) if n > 0 else 0
    count_abs_err = abs(pred_final_count - gt_final_count)
    count_acc = 1.0 - (count_abs_err / max(1, gt_final_count))

    metrics = {
        "frames_evaluated": float(n),
        "predicted_count": float(pred_final_count),
        "ground_truth_count": float(gt_final_count),
        "count_abs_error": float(count_abs_err),
        "counting_accuracy": round(max(0.0, count_acc), 4),
        "belt_speed_mae_mps": round(float(np.mean(belt_errors)) if belt_errors else 0.0, 4),
        "object_speed_mae_mps": round(float(np.mean(obj_errors)) if obj_errors else 0.0, 4),
        "stop_state_accuracy": round(stop_correct / max(1, n - 2), 4),
        "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 2),
    }
    logger.debug("Exiting evaluate_against_ground_truth: metrics=%s", metrics)
    return metrics


def run_video(
    config_path: str,
    video_source: str,
    output_video: Optional[str] = None,
    output_metrics: Optional[str] = None,
    gt_path: Optional[str] = None,
    display: bool = False,
) -> Dict[str, object]:
    """Execute the conveyor vision pipeline across all frames of a video source.

    Reads frames via OpenCV VideoCapture, executes ``ConveyorPipeline``,
    optionally renders HUD overlays to an output MP4, and computes evaluation
    metrics if ground-truth annotations are supplied.

    Args:
        config_path: Path to YAML pipeline configuration.
        video_source: Path to input video file or integer webcam index string.
        output_video: Optional path to save annotated MP4 output.
        output_metrics: Optional path to save JSON telemetry and summary.
        gt_path: Optional path to ground-truth JSON for accuracy benchmarking.
        display: If True, opens an OpenCV GUI preview window during processing.

    Returns:
        Summary dictionary including final count, latencies, and optional GT metrics.
    """
    logger.debug("Entering run_video: video=%s", video_source)
    cfg = load_config(config_path)
    configure_logging(cfg.system.log_level, "conveyor_vision")

    pipeline = ConveyorPipeline(cfg)
    visualizer = PipelineVisualizer(cfg, pipeline.calibrator)

    source: int | str = int(video_source) if video_source.isdigit() else video_source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.debug("Exiting run_video with RuntimeError: unable to open %s", video_source)
        raise RuntimeError(f"Could not open video source: {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0:
        fps = cfg.system.target_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer: Optional[cv2.VideoWriter] = None
    if output_video:
        out_path = Path(output_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    predictions: List[Dict[str, object]] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_s = frame_idx / fps
            result = pipeline.process_frame(frame, timestamp_s=timestamp_s)

            predictions.append(
                {
                    "frame_idx": result.frame_idx,
                    "timestamp_s": round(result.timestamp_s, 4),
                    "state": result.state.value,
                    "cumulative_count": result.cumulative_count,
                    "belt_speed_mps": round(result.belt_estimate.belt_speed_mps, 4),
                    "is_stopped": result.belt_estimate.is_stopped,
                    "processing_ms": round(result.processing_ms, 3),
                    "objects": [
                        {
                            "track_id": tid,
                            "speed_mps": round(est.speed_mps, 4),
                            "world_xy_m": [round(est.world_xy_m[0], 4), round(est.world_xy_m[1], 4)],
                        }
                        for tid, est in result.object_speeds.items()
                    ],
                }
            )

            if writer is not None or display:
                annotated = visualizer.render(frame, result, pipeline.belt_speed_estimator)
                if writer is not None:
                    writer.write(annotated)
                if display:
                    cv2.imshow("Conveyor Vision MVP", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    summary: Dict[str, object] = {
        "total_frames_processed": frame_idx,
        "final_cumulative_count": pipeline.counter.cumulative_count,
        "total_count_events": len(pipeline.counter.events),
    }
    if gt_path:
        summary["evaluation"] = evaluate_against_ground_truth(predictions, Path(gt_path))

    if output_metrics:
        m_path = Path(output_metrics)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        with m_path.open("w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "frames": predictions}, handle, indent=2)

    logger.debug("Exiting run_video: summary=%s", summary)
    return summary


def main() -> None:
    """CLI entry point parsing arguments and executing video pipeline processing.

    Invokes ``run_video`` with parsed paths and prints the formatted JSON
    execution summary to stdout.

    Returns:
        None.
    """
    args = parse_args()
    logger.debug("Entering run_pipeline.main")
    summary = run_video(
        config_path=args.config,
        video_source=args.video,
        output_video=args.output_video,
        output_metrics=args.output_metrics,
        gt_path=args.gt,
        display=args.display,
    )
    print(json.dumps(summary, indent=2))
    logger.debug("Exiting run_pipeline.main")


if __name__ == "__main__":
    main()
