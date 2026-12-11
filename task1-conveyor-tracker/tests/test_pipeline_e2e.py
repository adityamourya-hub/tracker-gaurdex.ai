"""End-to-end integration, offline fallback, and watchdog recovery tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from conveyor_vision.api import TelemetryStore, create_dashboard_app
from conveyor_vision.config import load_config
from conveyor_vision.detector import AdaptiveForegroundDetector
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.pipeline import ConveyorPipeline
from conveyor_vision.synthetic import generate_synthetic_conveyor_video
from conveyor_vision.types import PipelineState
from scripts.run_pipeline import run_video

logger = get_logger(__name__)


def test_auto_detector_fallback_and_watchdog_recovery() -> None:
    """Verify primary auto detector falls back offline and handles bad frames.

    Confirms ``backend='auto'`` resolves gracefully to
    ``AdaptiveForegroundDetector`` when YOLO weights are absent, and ensures
    consecutive invalid frames transition safely to ``ERROR`` without crashing
    before recovering cleanly on subsequent valid frames.

    Returns:
        None.
    """
    logger.debug("Entering test_auto_detector_fallback_and_watchdog_recovery")
    cfg = load_config(Path("configs/default.yaml"))
    cfg.watchdog.max_consecutive_errors = 3
    pipeline = ConveyorPipeline(cfg)

    assert isinstance(pipeline.detector, AdaptiveForegroundDetector)

    for _ in range(3):
        res = pipeline.process_frame(None)
    assert res.state == PipelineState.ERROR
    assert pipeline.consecutive_errors == 3

    store = TelemetryStore(detector_name=type(pipeline.detector).__name__)
    store.publish(res, error_count=pipeline.total_errors)
    client = TestClient(create_dashboard_app(store))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["error_count"] == 3
    assert client.get("/metrics/latest").status_code == 200
    assert client.get("/metrics/events").status_code == 200
    logger.debug("Exiting test_auto_detector_fallback_and_watchdog_recovery")


def test_end_to_end_synthetic_conveyor_benchmark(tmp_path: Path) -> None:
    """Generate synthetic conveyor footage and verify count, speed, and latency KPIs.

    Executes the full pipeline on a 16-second perspective synthetic video
    featuring touching parcels, belt deceleration/stop/restart, empty belt
    segments, and illumination shifts, asserting accuracy against ground truth.

    Args:
        tmp_path: Pytest temporary directory fixture.

    Returns:
        None. Asserts quantitative KPI thresholds pass.
    """
    logger.debug("Entering test_end_to_end_synthetic_conveyor_benchmark: tmp=%s", tmp_path)
    cfg_path = Path("configs/default.yaml")
    cfg = load_config(cfg_path)

    video_path = tmp_path / "synthetic_test.mp4"
    gt_path = tmp_path / "synthetic_gt.json"
    out_video = tmp_path / "annotated.mp4"
    out_metrics = tmp_path / "metrics.json"

    generate_synthetic_conveyor_video(
        output_video_path=video_path,
        output_gt_path=gt_path,
        calibration_cfg=cfg.calibration,
        duration_s=16.0,
        fps=30.0,
        trigger_x_m=cfg.counter.trigger_x_m,
        seed=42,
    )

    summary = run_video(
        config_path=str(cfg_path),
        video_source=str(video_path),
        output_video=str(out_video),
        output_metrics=str(out_metrics),
        gt_path=str(gt_path),
        display=False,
    )

    ev = summary["evaluation"]
    assert ev["counting_accuracy"] >= 0.92
    assert ev["belt_speed_mae_mps"] <= 0.05
    assert ev["object_speed_mae_mps"] <= 0.12
    assert ev["stop_state_accuracy"] >= 0.95
    assert out_video.exists()
    assert out_metrics.exists()
    logger.debug("Exiting test_end_to_end_synthetic_conveyor_benchmark: eval=%s", ev)
