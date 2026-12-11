"""Unit tests for independent belt speed estimation and object speed smoothing."""

from __future__ import annotations

import numpy as np

from conveyor_vision.belt_speed import BeltSpeedEstimator
from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import BeltSpeedConfig, CalibrationConfig, ObjectSpeedConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.object_speed import ObjectSpeedEstimator
from conveyor_vision.synthetic import build_belt_texture_tile
from conveyor_vision.types import Detection, Track, TrackPoint

logger = get_logger(__name__)


def _ortho_calibrator() -> BeltCalibrator:
    """Construct a 500 px/meter orthogonal calibrator matching belt tile size.

    Maps a 1000x500 image directly onto a 2.0m x 1.0m belt surface for exact
    analytical verification of optical flow and feature velocities.

    Returns:
        Configured ``BeltCalibrator`` instance.
    """
    logger.debug("Entering _ortho_calibrator")
    cfg = CalibrationConfig(
        image_points=[(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)],
        world_points_m=[(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)],
        belt_direction_world=(1.0, 0.0),
    )
    cal = BeltCalibrator(cfg)
    logger.debug("Exiting _ortho_calibrator")
    return cal


def test_belt_speed_empty_moving_stopped_and_restart() -> None:
    """Verify belt speed on an empty belt across motion, stop, and restart.

    Scrolls a synthetic textured belt at 1.0 m/s with 0 detections, holds
    stationary to confirm stop detection, then restarts at 1.3 m/s to confirm
    adaptive windowing recovers rapidly without residual zero lock.

    Returns:
        None.
    """
    logger.debug("Entering test_belt_speed_empty_moving_stopped_and_restart")
    calibrator = _ortho_calibrator()
    cfg = BeltSpeedConfig(
        belt_roi_world_m=(0.1, 0.1, 1.9, 0.9),
        ema_alpha=0.45,
        adaptive_ema_fast_alpha=0.70,
    )
    estimator = BeltSpeedEstimator(cfg, calibrator, stop_threshold_mps=0.04, stop_hold_frames=4)

    tile = build_belt_texture_tile(tile_w=1000, tile_h=500, seed=11)
    fps = 30.0
    dt = 1.0 / fps
    px_per_m = 500.0

    cum_px = 0.0
    last_est = None
    for idx in range(18):
        cum_px = (cum_px + 1.0 * px_per_m * dt) % 1000.0
        off = int(round(cum_px)) % 1000
        frame = np.concatenate([tile[:, 1000 - off :], tile[:, : 1000 - off]], axis=1)
        last_est = estimator.update(frame, detections=[], timestamp_s=idx * dt)

    assert last_est is not None
    assert not last_est.is_stopped
    assert abs(last_est.belt_speed_mps - 1.0) < 0.08

    frozen_frame = frame.copy()
    for idx in range(18, 26):
        last_est = estimator.update(frozen_frame, detections=[], timestamp_s=idx * dt)

    assert last_est is not None
    assert last_est.is_stopped is True
    assert last_est.belt_speed_mps == 0.0

    # Restart belt at 1.3 m/s while masking out a large synthetic parcel zone
    occluding_det = [Detection(bbox=(80.0, 100.0, 340.0, 400.0), confidence=0.95)]
    for idx in range(26, 38):
        cum_px = (cum_px + 1.3 * px_per_m * dt) % 1000.0
        off = int(round(cum_px)) % 1000
        frame = np.concatenate([tile[:, 1000 - off :], tile[:, : 1000 - off]], axis=1)
        last_est = estimator.update(frame, detections=occluding_det, timestamp_s=idx * dt)

    assert last_est is not None
    assert not last_est.is_stopped
    assert abs(last_est.belt_speed_mps - 1.3) < 0.12
    logger.debug("Exiting test_belt_speed_empty_moving_stopped_and_restart")


def test_object_speed_outlier_rejection_and_stop_freeze() -> None:
    """Verify ObjectSpeedEstimator rejects single-frame spikes and freezes on stop.

    Feeds a track moving at 1.2 m/s with one corrupted centroid jump and checks
    that smoothed speed stays within 0.15 m/s of true velocity, then drops to
    0.0 m/s when ``belt_stopped=True``.

    Returns:
        None.
    """
    logger.debug("Entering test_object_speed_outlier_rejection_and_stop_freeze")
    calibrator = _ortho_calibrator()
    estimator = ObjectSpeedEstimator(
        ObjectSpeedConfig(smoothing_window=8, min_track_points=3, freeze_when_belt_stopped=True),
        calibrator,
    )

    dt = 1.0 / 30.0
    history = []
    for i in range(9):
        x_m = 0.3 + i * (1.2 * dt)
        if i == 5:
            x_m += 0.14
        history.append(
            TrackPoint(
                frame_idx=i,
                timestamp_s=i * dt,
                centroid_px=(x_m * 500.0, 250.0),
                world_xy_m=(x_m, 0.5),
                confidence=0.9,
            )
        )

    track = Track(track_id=7, bbox=(100, 100, 200, 200), confidence=0.9, is_confirmed=True, history=history)
    estimates = estimator.estimate([track], belt_stopped=False)
    assert 7 in estimates
    assert abs(estimates[7].speed_mps - 1.2) < 0.15

    frozen = estimator.estimate([track], belt_stopped=True)
    assert frozen[7].speed_mps == 0.0
    logger.debug("Exiting test_object_speed_outlier_rejection_and_stop_freeze")
