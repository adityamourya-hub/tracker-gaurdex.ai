"""CLI script launching the live conveyor pipeline with FastAPI HMI server."""

from __future__ import annotations

import argparse
import threading
import time
from typing import Union

import cv2
import uvicorn

from conveyor_vision.api import TelemetryStore, create_dashboard_app
from conveyor_vision.config import load_config
from conveyor_vision.logging_utils import configure_logging, get_logger
from conveyor_vision.pipeline import ConveyorPipeline

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the live FastAPI conveyor dashboard runner.

    Accepts configuration path, video file or camera index, loop flag for
    continuous replay, and optional host/port overrides.

    Returns:
        Parsed ``argparse.Namespace`` object.
    """
    logger.debug("Entering serve_dashboard.parse_args")
    parser = argparse.ArgumentParser(description="Serve live Conveyor Vision HMI dashboard.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--video", type=str, required=True, help="Video path, RTSP URL, or camera index.")
    parser.add_argument("--loop", action="store_true", help="Loop video file continuously.")
    parser.add_argument("--host", type=str, default=None, help="Bind host override.")
    parser.add_argument("--port", type=int, default=None, help="Bind port override.")
    args = parser.parse_args()
    logger.debug("Exiting serve_dashboard.parse_args: video=%s", args.video)
    return args


def _open_capture_with_retry(
    src: Union[int, str],
    attempts: int,
    delay_s: float,
) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture stream with watchdog retry backoff.

    Repeatedly attempts to connect to a live camera or video source up to
    ``attempts + 1`` times before raising a RuntimeError.

    Args:
        src: Video path, RTSP URL, or integer camera index.
        attempts: Maximum reconnection retries on open failure.
        delay_s: Base sleep delay between retries in seconds.

    Returns:
        Opened ``cv2.VideoCapture`` handle.

    Raises:
        RuntimeError: If all connection attempts fail.
    """
    logger.debug("Entering _open_capture_with_retry: src=%s attempts=%d", src, attempts)
    for attempt in range(attempts + 1):
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            logger.debug("Exiting _open_capture_with_retry: opened on attempt=%d", attempt)
            return cap
        cap.release()
        if attempt < attempts:
            logger.warning("Capture open failed (%s); retrying in %.1fs...", src, delay_s)
            time.sleep(delay_s)

    logger.debug("Exiting _open_capture_with_retry with RuntimeError")
    raise RuntimeError(f"Watchdog exhausted {attempts + 1} attempts opening stream: {src}")


def _worker_loop(
    config_path: str,
    video_source: str,
    loop_video: bool,
    store: TelemetryStore,
    stop_event: threading.Event,
) -> None:
    """Background worker thread running video capture and pipeline inference.

    Streams frames from the video source at nominal FPS, publishes telemetry
    snapshots to ``TelemetryStore``, reconnects automatically on transient grab
    failures, and restarts on EOF when ``loop_video`` is set.

    Args:
        config_path: Path to YAML pipeline config.
        video_source: Video path, RTSP URL, or numeric camera index string.
        loop_video: Whether to rewind video files when reaching end-of-stream.
        store: Shared ``TelemetryStore`` updated on every frame.
        stop_event: Threading event signaling graceful shutdown.

    Returns:
        None. Exits when ``stop_event`` is set or stream ends without looping.
    """
    logger.debug("Entering serve_dashboard._worker_loop: source=%s loop=%s", video_source, loop_video)
    cfg = load_config(config_path)
    pipeline = ConveyorPipeline(cfg)
    store.set_runtime_metadata(type(pipeline.detector).__name__, pipeline.total_errors)

    src: Union[int, str] = int(video_source) if video_source.isdigit() else video_source
    cap = _open_capture_with_retry(
        src,
        attempts=cfg.watchdog.reconnect_attempts,
        delay_s=cfg.watchdog.reconnect_delay_s,
    )
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0:
        fps = cfg.system.target_fps
    frame_period = 1.0 / fps
    sim_time = 0.0

    try:
        while not stop_event.is_set():
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if loop_video and isinstance(src, str) and not src.startswith("rtsp"):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if isinstance(src, int) or str(src).startswith("rtsp"):
                    logger.warning("Live stream grab failed; attempting watchdog reconnect...")
                    cap.release()
                    cap = _open_capture_with_retry(
                        src,
                        attempts=cfg.watchdog.reconnect_attempts,
                        delay_s=cfg.watchdog.reconnect_delay_s,
                    )
                    continue
                break

            result = pipeline.process_frame(frame, timestamp_s=sim_time)
            store.publish(result, error_count=pipeline.total_errors)
            sim_time += frame_period

            elapsed = time.perf_counter() - t0
            sleep_s = frame_period - elapsed
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    finally:
        cap.release()
    logger.debug("Exiting serve_dashboard._worker_loop")


def main() -> None:
    """Launch the pipeline worker thread and start the FastAPI Uvicorn server.

    Initializes logging, starts background frame processing into ``TelemetryStore``,
    and serves the REST/HMI endpoints until interrupted.

    Returns:
        None.
    """
    args = parse_args()
    cfg = load_config(args.config)
    configure_logging(cfg.system.log_level, "conveyor_vision")
    logger.debug("Entering serve_dashboard.main")

    store = TelemetryStore()
    app = create_dashboard_app(store)
    stop_event = threading.Event()
    worker = threading.Thread(
        target=_worker_loop,
        args=(args.config, args.video, args.loop, store, stop_event),
        daemon=True,
    )
    worker.start()

    host = args.host or cfg.api.host
    port = args.port or cfg.api.port
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        stop_event.set()
        worker.join(timeout=2.0)
        logger.debug("Exiting serve_dashboard.main")


if __name__ == "__main__":
    main()
