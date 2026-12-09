"""Unit tests for planar homography camera calibration and ROI projection."""

from __future__ import annotations

import numpy as np

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import CalibrationConfig
from conveyor_vision.logging_utils import get_logger

logger = get_logger(__name__)


def _make_calibration_config() -> CalibrationConfig:
    """Create a standard 1280x720 perspective calibration fixture config.

    Maps a trapezoidal perspective belt view onto a 3.2m x 1.0m metric plane
    with horizontal left-to-right travel direction.

    Returns:
        Configured ``CalibrationConfig`` instance.
    """
    logger.debug("Entering _make_calibration_config")
    cfg = CalibrationConfig(
        image_points=[(180.0, 220.0), (1100.0, 220.0), (1220.0, 560.0), (60.0, 560.0)],
        world_points_m=[(0.0, 0.0), (3.2, 0.0), (3.2, 1.0), (0.0, 1.0)],
        belt_direction_world=(1.0, 0.0),
    )
    logger.debug("Exiting _make_calibration_config")
    return cfg


def test_homography_round_trip_accuracy() -> None:
    """Verify pixel-to-world and world-to-pixel projections invert accurately.

    Tests multiple interior and corner points across the calibrated belt plane
    and asserts round-trip reconstruction error stays below 1e-4 pixels.

    Returns:
        None. Raises AssertionError on calibration mismatch.
    """
    logger.debug("Entering test_homography_round_trip_accuracy")
    calibrator = BeltCalibrator(_make_calibration_config())
    test_world_pts = [(0.0, 0.0), (1.6, 0.5), (2.8, 0.8), (0.4, 0.2)]
    for pt_w in test_world_pts:
        px = calibrator.world_to_pixel(pt_w)
        recovered = calibrator.pixel_to_world(px)
        assert abs(recovered[0] - pt_w[0]) < 1e-5
        assert abs(recovered[1] - pt_w[1]) < 1e-5

    batch_px = np.array([calibrator.world_to_pixel(p) for p in test_world_pts], dtype=np.float64)
    batch_world = calibrator.pixels_to_world_batch(batch_px)
    assert np.allclose(batch_world, np.array(test_world_pts), atol=1e-5)
    logger.debug("Exiting test_homography_round_trip_accuracy")


def test_belt_projection_and_roi_mask() -> None:
    """Verify directional displacement projection and metric ROI mask generation.

    Confirms lateral motion perpendicular to belt travel yields zero projected
    displacement and that rasterized ROI masks stay strictly inside frame bounds.

    Returns:
        None.
    """
    logger.debug("Entering test_belt_projection_and_roi_mask")
    calibrator = BeltCalibrator(_make_calibration_config())
    forward = calibrator.project_displacement_along_belt((1.0, 0.2), (1.75, 0.9))
    lateral = calibrator.project_displacement_along_belt((1.0, 0.1), (1.0, 0.9))
    assert abs(forward - 0.75) < 1e-6
    assert abs(lateral) < 1e-6

    mask = calibrator.create_world_roi_mask((720, 1280), [0.25, 0.10, 2.95, 0.90])
    assert mask.shape == (720, 1280)
    assert np.count_nonzero(mask) > 100_000
    logger.debug("Exiting test_belt_projection_and_roi_mask")
