"""Pydantic configuration models and YAML loader for conveyor vision."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, Field

from conveyor_vision.logging_utils import get_logger

logger = get_logger(__name__)


class SystemConfig(BaseModel):
    """Global system execution and state-machine settings."""

    name: str = "conveyor-vision-prod"
    log_level: str = "INFO"
    target_fps: float = Field(default=30.0, gt=0.0)
    belt_stop_speed_threshold_mps: float = Field(default=0.03, ge=0.0)
    belt_stop_hold_frames: int = Field(default=4, ge=1)


class WatchdogConfig(BaseModel):
    """Error handling, graceful degradation, and stream recovery thresholds."""

    max_consecutive_errors: int = Field(default=10, ge=1)
    reconnect_attempts: int = Field(default=5, ge=0)
    reconnect_delay_s: float = Field(default=1.5, ge=0.1)


class CalibrationConfig(BaseModel):
    """Camera intrinsic and planar homography calibration configuration."""

    image_points: List[Tuple[float, float]] = Field(min_length=4)
    world_points_m: List[Tuple[float, float]] = Field(min_length=4)
    belt_direction_world: Tuple[float, float] = (1.0, 0.0)
    camera_matrix: Optional[List[List[float]]] = None
    dist_coeffs: Optional[List[float]] = None


class DetectorConfig(BaseModel):
    """Object detector backend, YOLO fallback, and geometric filter thresholds."""

    backend: str = "auto"
    fallback_backend: str = "adaptive_watershed"
    model_path: Optional[str] = "yolo11n.pt"
    confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    min_area_px: int = Field(default=900, ge=1)
    max_area_px: int = Field(default=120000, ge=1)
    min_width_px: int = Field(default=28, ge=1)
    min_height_px: int = Field(default=24, ge=1)
    max_aspect_ratio: float = Field(default=4.5, gt=1.0)
    bg_history: int = Field(default=300, ge=10)
    bg_var_threshold: float = Field(default=24.0, gt=0.0)
    watershed_dist_ratio: float = Field(default=0.42, gt=0.0, lt=1.0)
    morph_kernel_size: int = Field(default=5, ge=3)
    # 0 disables. When > 0, pixels this many CIELAB L units (0-255 scale) darker
    # than the belt also count as foreground, so dark parcels are detected.
    dark_margin_l: float = Field(default=0.0, ge=0.0)
    class_names: Dict[int, str] = Field(default_factory=lambda: {0: "parcel"})


class TrackerConfig(BaseModel):
    """ByteTrack-style multi-object tracker hyperparameters."""

    high_conf_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    low_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    match_iou_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    second_stage_iou_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    max_time_lost_frames: int = Field(default=20, ge=1)
    min_hits_to_confirm: int = Field(default=2, ge=1)


class CounterConfig(BaseModel):
    """Multi-zone directional counter geometry in belt-plane meters."""

    entry_x_min_m: float = 1.05
    entry_x_max_m: float = 1.45
    trigger_x_m: float = 1.60
    exit_x_min_m: float = 1.70
    exit_x_max_m: float = 2.30
    cooldown_frames: int = Field(default=25, ge=1)
    max_counted_ids: int = Field(default=5000, ge=100)
    # Optional: a track must first be seen at least this far upstream of the trigger line
    # to be counted, so an ID that is re-born at the line after a tracking
    # switch does not count the same object twice.
    min_approach_m: float = Field(default=0.0, ge=0.0)
    # A box lying mostly inside another live track's box is treated as a
    # fragment of that object (e.g. a parcel split in two) and not counted.
    max_containment_ratio: float = Field(default=0.6, gt=0.0, le=1.0)


class ObjectSpeedConfig(BaseModel):
    """Per-object speed estimation smoothing and clamping parameters."""

    smoothing_window: int = Field(default=8, ge=1)
    min_track_points: int = Field(default=3, ge=2)
    max_speed_mps: float = Field(default=4.5, gt=0.0)
    outlier_z_threshold: float = Field(default=2.5, gt=0.0)
    freeze_when_belt_stopped: bool = True


class BeltSpeedConfig(BaseModel):
    """Independent belt surface speed estimation parameters."""

    object_mask_dilation_px: int = Field(default=16, ge=0)
    belt_roi_world_m: Tuple[float, float, float, float] = (0.25, 0.10, 2.95, 0.90)
    farneback_pyr_scale: float = 0.5
    farneback_levels: int = 3
    farneback_winsize: int = 15
    farneback_iterations: int = 3
    farneback_poly_n: int = 5
    farneback_poly_sigma: float = 1.2
    max_corners: int = Field(default=180, ge=12)
    feature_quality: float = Field(default=0.025, gt=0.0, lt=1.0)
    min_feature_distance: int = Field(default=14, ge=2)
    ransac_reproj_thresh_px: float = Field(default=1.8, gt=0.0)
    ema_alpha: float = Field(default=0.32, gt=0.0, le=1.0)
    adaptive_ema_fast_alpha: float = Field(default=0.65, gt=0.0, le=1.0)
    adaptive_delta_threshold_mps: float = Field(default=0.15, gt=0.0)
    max_belt_speed_mps: float = Field(default=4.0, gt=0.0)


class VisualizerConfig(BaseModel):
    """Live visualization overlay toggles."""

    draw_zones: bool = True
    draw_trajectories: bool = True
    draw_belt_vectors: bool = True
    trajectory_length: int = Field(default=20, ge=2)


class ApiConfig(BaseModel):
    """FastAPI dashboard server network configuration."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class PipelineConfig(BaseModel):
    """Top-level configuration aggregating every subsystem config."""

    system: SystemConfig = Field(default_factory=SystemConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    calibration: CalibrationConfig
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    counter: CounterConfig = Field(default_factory=CounterConfig)
    object_speed: ObjectSpeedConfig = Field(default_factory=ObjectSpeedConfig)
    belt_speed: BeltSpeedConfig = Field(default_factory=BeltSpeedConfig)
    visualizer: VisualizerConfig = Field(default_factory=VisualizerConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML configuration file into a PipelineConfig model.

    Reads the YAML document from disk, parses nested dictionaries, and validates
    all numeric bounds and required calibration correspondences via Pydantic.

    Args:
        path: Filesystem path to the YAML configuration file.

    Returns:
        Validated ``PipelineConfig`` instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If YAML contents fail schema validation.
    """
    logger.debug("Entering load_config: path=%s", path)
    cfg_path = Path(path)
    if not cfg_path.exists():
        logger.debug("Exiting load_config with FileNotFoundError: %s", cfg_path)
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle) or {}

    config = PipelineConfig.model_validate(raw_data)
    logger.debug("Exiting load_config: loaded system=%s", config.system.name)
    return config
