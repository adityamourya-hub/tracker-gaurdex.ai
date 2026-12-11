"""Conveyor Vision package for real-time industrial conveyor monitoring.

Provides modular components for camera calibration, object detection (including
touching-object watershed segmentation and ONNX/YOLO adapters), ByteTrack-style
multi-object tracking, multi-zone directional counting, per-object speed
estimation, and independent belt-surface speed estimation via optical-flow and
feature-matching fusion.
"""

from conveyor_vision.config import PipelineConfig, load_config
from conveyor_vision.pipeline import ConveyorPipeline
from conveyor_vision.types import (
    BeltEstimate,
    CountEvent,
    Detection,
    FrameResult,
    PipelineState,
    SpeedEstimate,
    Track,
)

__all__ = [
    "BeltEstimate",
    "ConveyorPipeline",
    "CountEvent",
    "Detection",
    "FrameResult",
    "PipelineConfig",
    "PipelineState",
    "SpeedEstimate",
    "Track",
    "load_config",
]
