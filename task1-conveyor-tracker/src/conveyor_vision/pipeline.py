"""End-to-end real-time conveyor monitoring pipeline with watchdog recovery."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from conveyor_vision.belt_speed import BeltSpeedEstimator
from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import PipelineConfig
from conveyor_vision.counter import MultiZoneCounter
from conveyor_vision.detector import BaseDetector, create_detector
from conveyor_vision.logging_utils import configure_logging, get_logger
from conveyor_vision.object_speed import ObjectSpeedEstimator
from conveyor_vision.tracker import ByteTrackTracker
from conveyor_vision.types import BeltEstimate, Detection, FrameResult, PipelineState, SpeedEstimate, Track

logger = get_logger(__name__)


class ConveyorPipeline:
    """Orchestrates detection, tracking, counting, and dual speed estimation.

    Integrates camera calibration, object detection, ByteTrack association,
    multi-zone directional counting, per-object trajectory speed estimation,
    and independent masked belt-surface speed fusion with graceful error
    degradation and watchdog recovery tracking.
    """

    def __init__(
        self,
        config: PipelineConfig,
        detector: Optional[BaseDetector] = None,
    ) -> None:
        """Instantiate all conveyor vision subsystems from a validated config.

        Initializes calibration matrices, object detector backend (with offline
        fallback when configured), Kalman tracker, directional multi-zone
        counter, speed estimators, and watchdog error counters.

        Args:
            config: Validated ``PipelineConfig`` defining all subsystem settings.
            detector: Optional custom ``BaseDetector`` instance overriding config.
        """
        configure_logging(config.system.log_level, "conveyor_vision")
        logger.debug("Entering ConveyorPipeline.__init__: system=%s", config.system.name)
        self.config = config
        self.calibrator = BeltCalibrator(config.calibration)
        self.detector = detector or create_detector(config.detector)
        self.tracker = ByteTrackTracker(config.tracker, self.calibrator)
        self.counter = MultiZoneCounter(config.counter)
        self.object_speed_estimator = ObjectSpeedEstimator(config.object_speed, self.calibrator)
        self.belt_speed_estimator = BeltSpeedEstimator(
            config.belt_speed,
            self.calibrator,
            stop_threshold_mps=config.system.belt_stop_speed_threshold_mps,
            stop_hold_frames=config.system.belt_stop_hold_frames,
        )

        self._belt_poly_mask: Optional[np.ndarray] = None
        self._last_belt_stopped: bool = False
        self._last_belt_estimate: BeltEstimate = BeltEstimate(
            belt_speed_mps=0.0,
            dense_flow_mps=0.0,
            sparse_feature_mps=0.0,
            is_stopped=False,
            confidence=0.0,
            active_feature_count=0,
            masked_fraction=1.0,
        )
        self._frame_idx: int = 0
        self.consecutive_errors: int = 0
        self.total_errors: int = 0
        self.state: PipelineState = PipelineState.IDLE
        logger.debug("Exiting ConveyorPipeline.__init__: detector=%s", type(self.detector).__name__)

    def _get_belt_polygon_mask(self, frame_shape: tuple[int, int]) -> np.ndarray:
        """Build or return cached binary polygon mask matching the full belt plane.

        Uses the calibrated four image points defining the conveyor belt bounds
        so object detection ignores static floor and structural side rails.

        Args:
            frame_shape: Tuple of image (height, width) in pixels.

        Returns:
            Uint8 binary mask of shape (H, W) with 255 inside the belt polygon.
        """
        logger.debug("Entering ConveyorPipeline._get_belt_polygon_mask: shape=%s", frame_shape)
        if self._belt_poly_mask is None or self._belt_poly_mask.shape != frame_shape:
            mask = np.zeros(frame_shape, dtype=np.uint8)
            poly = np.asarray(self.config.calibration.image_points, dtype=np.int32)
            cv2.fillPoly(mask, [poly], 255)
            self._belt_poly_mask = mask
        logger.debug("Exiting ConveyorPipeline._get_belt_polygon_mask: ready")
        return self._belt_poly_mask

    def _validate_frame(self, frame: Optional[np.ndarray]) -> bool:
        """Validate incoming frame buffer dimensions, channels, and non-emptiness.

        Prevents corrupted camera grabs or null frames from crashing OpenCV
        stages downstream, enabling watchdog-style error counting and recovery.

        Args:
            frame: Candidate image array or None from video capture.

        Returns:
            True if ``frame`` is a valid 3-channel non-empty BGR array.
        """
        logger.debug("Entering ConveyorPipeline._validate_frame")
        is_valid = (
            frame is not None
            and isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim == 3
            and frame.shape[0] >= 32
            and frame.shape[1] >= 32
            and frame.shape[2] == 3
        )
        logger.debug("Exiting ConveyorPipeline._validate_frame: valid=%s", is_valid)
        return is_valid

    def process_frame(
        self,
        frame: Optional[np.ndarray],
        timestamp_s: Optional[float] = None,
    ) -> FrameResult:
        """Process a single BGR video frame with fault-tolerant stage isolation.

        Validates input frames, runs undistortion, detection, independent belt
        speed estimation, tracking, object speed estimation, and multi-zone
        counting. Transient subsystem errors degrade gracefully without dropping
        accumulated counts.

        Args:
            frame: Input BGR image array of shape (H, W, 3), or None on grab failure.
            timestamp_s: Optional frame timestamp in seconds; defaults to
                ``frame_idx / target_fps`` when omitted.

        Returns:
            Populated ``FrameResult`` containing counts, tracks, speeds, and state.
        """
        t_start = time.perf_counter()
        frame_idx = self._frame_idx
        ts = timestamp_s if timestamp_s is not None else frame_idx / self.config.system.target_fps
        logger.debug("Entering ConveyorPipeline.process_frame: frame=%d ts=%.4f", frame_idx, ts)

        if not self._validate_frame(frame):
            self.consecutive_errors += 1
            self.total_errors += 1
            self.state = (
                PipelineState.ERROR
                if self.consecutive_errors >= self.config.watchdog.max_consecutive_errors
                else self.state
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            self._frame_idx += 1
            logger.warning("Invalid/empty frame at idx=%d (consecutive_errors=%d)", frame_idx, self.consecutive_errors)
            degraded = FrameResult(
                frame_idx=frame_idx,
                timestamp_s=ts,
                state=self.state,
                cumulative_count=self.counter.cumulative_count,
                detections=[],
                tracks=[],
                object_speeds={},
                belt_estimate=self._last_belt_estimate,
                new_count_events=[],
                processing_ms=elapsed_ms,
            )
            logger.debug("Exiting ConveyorPipeline.process_frame: degraded invalid frame")
            return degraded

        assert frame is not None
        self.consecutive_errors = 0
        rectified = self.calibrator.undistort_frame(frame)
        belt_mask = self._get_belt_polygon_mask(rectified.shape[:2])

        detections: List[Detection] = []
        try:
            detections = self.detector.detect(
                rectified,
                roi_mask=belt_mask,
                belt_stopped=self._last_belt_stopped,
            )
        except Exception as exc:  # noqa: BLE001
            self.total_errors += 1
            logger.exception("Detector failure on frame %d; degrading to empty detections: %s", frame_idx, exc)

        try:
            belt_estimate = self.belt_speed_estimator.update(rectified, detections, ts)
            self._last_belt_estimate = belt_estimate
            self._last_belt_stopped = belt_estimate.is_stopped
        except Exception as exc:  # noqa: BLE001
            self.total_errors += 1
            logger.exception("Belt speed estimator failure on frame %d; holding last reading: %s", frame_idx, exc)
            belt_estimate = self._last_belt_estimate

        tracks: List[Track] = []
        object_speeds: Dict[int, SpeedEstimate] = {}
        new_events = []
        try:
            tracks = self.tracker.update(detections, frame_idx=frame_idx, timestamp_s=ts)
            object_speeds = self.object_speed_estimator.estimate(
                tracks,
                belt_stopped=belt_estimate.is_stopped,
            )
            new_events = self.counter.update(
                tracks,
                object_speeds=object_speeds,
                frame_idx=frame_idx,
                timestamp_s=ts,
            )
        except Exception as exc:  # noqa: BLE001
            self.total_errors += 1
            logger.exception("Tracking/counting failure on frame %d: %s", frame_idx, exc)

        if belt_estimate.masked_fraction < 0.20:
            self.state = PipelineState.OCCLUSION_WARNING
        elif belt_estimate.is_stopped:
            self.state = PipelineState.BELT_STOPPED
        else:
            self.state = PipelineState.RUNNING

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._frame_idx += 1

        result = FrameResult(
            frame_idx=frame_idx,
            timestamp_s=ts,
            state=self.state,
            cumulative_count=self.counter.cumulative_count,
            detections=detections,
            tracks=tracks,
            object_speeds=object_speeds,
            belt_estimate=belt_estimate,
            new_count_events=new_events,
            processing_ms=elapsed_ms,
        )
        logger.debug(
            "Exiting ConveyorPipeline.process_frame: frame=%d count=%d belt=%.3f latency=%.2fms",
            frame_idx,
            result.cumulative_count,
            result.belt_estimate.belt_speed_mps,
            elapsed_ms,
        )
        return result
