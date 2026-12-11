"""Core immutable and mutable data contracts shared across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from conveyor_vision.logging_utils import get_logger

logger = get_logger(__name__)


class PipelineState(str, Enum):
    """Operational state machine states for the conveyor monitoring pipeline."""

    IDLE = "IDLE"
    RUNNING = "RUNNING"
    BELT_STOPPED = "BELT_STOPPED"
    OCCLUSION_WARNING = "OCCLUSION_WARNING"
    CALIBRATION = "CALIBRATION"
    ERROR = "ERROR"


@dataclass
class Detection:
    """Single object detection produced by a detector backend.

    Attributes:
        bbox: Bounding box in pixel coordinates as (x1, y1, x2, y2).
        confidence: Detector confidence score in [0.0, 1.0].
        class_id: Integer class index.
        class_name: Human-readable class label.
        mask: Optional binary mask cropped or full-frame in uint8 {0, 255}.
    """

    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    class_name: str = "parcel"
    mask: Optional[object] = None

    @property
    def centroid_px(self) -> Tuple[float, float]:
        """Compute the geometric bounding-box center in image pixel coordinates.

        Uses the midpoint of (x1, x2) and (y1, y2) to provide a consistent
        image-plane anchor point for tracking and belt-plane projection.

        Returns:
            Tuple of (u, v) center coordinates in pixels.
        """
        logger.debug("Entering Detection.centroid_px: bbox=%s", self.bbox)
        x1, y1, x2, y2 = self.bbox
        center = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
        logger.debug("Exiting Detection.centroid_px: center=%s", center)
        return center

    @property
    def area_px(self) -> float:
        """Compute the bounding-box pixel area.

        Clamps negative widths or heights to zero so malformed boxes never
        produce negative areas during filtering or IoU computation.

        Returns:
            Non-negative area in square pixels.
        """
        logger.debug("Entering Detection.area_px: bbox=%s", self.bbox)
        x1, y1, x2, y2 = self.bbox
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        logger.debug("Exiting Detection.area_px: area=%.2f", area)
        return area


@dataclass
class TrackPoint:
    """Single historical observation for a tracked object.

    Attributes:
        frame_idx: Sequential frame index.
        timestamp_s: Frame timestamp in seconds.
        centroid_px: Image-plane centroid (u, v) in pixels.
        world_xy_m: Calibrated belt-plane position (X, Y) in meters.
        confidence: Associated detection confidence.
    """

    frame_idx: int
    timestamp_s: float
    centroid_px: Tuple[float, float]
    world_xy_m: Tuple[float, float]
    confidence: float


@dataclass
class Track:
    """Persistent multi-object track maintained across consecutive frames.

    Attributes:
        track_id: Unique persistent integer ID.
        bbox: Current smoothed/filtered bounding box (x1, y1, x2, y2).
        confidence: Latest association confidence.
        class_id: Object class identifier.
        class_name: Object class label.
        hits: Total number of matched detections.
        age: Total frames since track creation.
        time_since_update: Frames elapsed since last matched detection.
        is_confirmed: Whether track has met confirmation threshold.
        history: Ordered list of recent TrackPoint observations.
    """

    track_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    class_name: str = "parcel"
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    is_confirmed: bool = False
    history: List[TrackPoint] = field(default_factory=list)


@dataclass
class CountEvent:
    """Recorded event emitted when a confirmed tracked object crosses the zone.

    Attributes:
        track_id: Persistent track ID that triggered the count.
        frame_idx: Frame index at trigger time.
        timestamp_s: Timestamp in seconds at trigger time.
        cumulative_count: Running total count including this event.
        speed_mps: Estimated object speed (m/s) at crossing time.
        world_xy_m: Belt-plane coordinates (X, Y) in meters at crossing.
    """

    track_id: int
    frame_idx: int
    timestamp_s: float
    cumulative_count: int
    speed_mps: float
    world_xy_m: Tuple[float, float]


@dataclass
class SpeedEstimate:
    """Per-object speed output for a single active track on the current frame.

    Attributes:
        track_id: Persistent track identifier.
        speed_mps: Smoothed scalar speed along belt direction in m/s.
        raw_speed_mps: Unsmoothed instantaneous frame-to-frame speed in m/s.
        confidence: Quality metric in [0.0, 1.0] based on history length and variance.
        world_xy_m: Latest calibrated position in meters.
    """

    track_id: int
    speed_mps: float
    raw_speed_mps: float
    confidence: float
    world_xy_m: Tuple[float, float]


@dataclass
class BeltEstimate:
    """Independent belt surface speed estimate derived from background texture.

    Attributes:
        belt_speed_mps: Fused, smoothed belt speed in m/s (0.0 when stopped).
        dense_flow_mps: Dense optical-flow (Farneback) estimate in m/s.
        sparse_feature_mps: Sparse LK + RANSAC feature-matching estimate in m/s.
        is_stopped: True when sustained near-zero motion indicates belt stop.
        confidence: Fusion confidence in [0.0, 1.0].
        active_feature_count: Number of inlier belt surface features tracked.
        masked_fraction: Fraction of ROI retained as visible belt surface.
    """

    belt_speed_mps: float
    dense_flow_mps: float
    sparse_feature_mps: float
    is_stopped: bool
    confidence: float
    active_feature_count: int
    masked_fraction: float


@dataclass
class FrameResult:
    """Complete structured output produced for each processed video frame.

    Attributes:
        frame_idx: Zero-based frame counter.
        timestamp_s: Frame timestamp in seconds.
        state: Current pipeline operational state.
        cumulative_count: Total objects counted up to and including this frame.
        detections: Raw filtered detections on this frame.
        tracks: Active tracks updated on this frame.
        object_speeds: Mapping from track_id to SpeedEstimate.
        belt_estimate: Independent belt surface speed estimate.
        new_count_events: Count events triggered specifically on this frame.
        processing_ms: Total frame processing latency in milliseconds.
    """

    frame_idx: int
    timestamp_s: float
    state: PipelineState
    cumulative_count: int
    detections: List[Detection]
    tracks: List[Track]
    object_speeds: Dict[int, SpeedEstimate]
    belt_estimate: BeltEstimate
    new_count_events: List[CountEvent]
    processing_ms: float
