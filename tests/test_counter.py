"""Unit tests for ByteTrackTracker and MultiZoneCounter."""

from __future__ import annotations

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import CalibrationConfig, CounterConfig, ObjectSpeedConfig, TrackerConfig
from conveyor_vision.counter import MultiZoneCounter
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.object_speed import ObjectSpeedEstimator
from conveyor_vision.tracker import ByteTrackTracker
from conveyor_vision.types import Detection

logger = get_logger(__name__)


def _build_identity_calibrator() -> BeltCalibrator:
    """Build a simple 100 px/meter orthogonal calibrator for unit testing.

    Maps a 1000x400 pixel region directly to 10.0m x 4.0m world coordinates so
    world displacements and trigger crossings are easy to reason about.

    Returns:
        Configured ``BeltCalibrator`` instance.
    """
    logger.debug("Entering _build_identity_calibrator")
    cfg = CalibrationConfig(
        image_points=[(0.0, 0.0), (1000.0, 0.0), (1000.0, 400.0), (0.0, 400.0)],
        world_points_m=[(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (0.0, 4.0)],
        belt_direction_world=(1.0, 0.0),
    )
    calibrator = BeltCalibrator(cfg)
    logger.debug("Exiting _build_identity_calibrator")
    return calibrator


def test_tracker_maintains_id_through_low_confidence_dip() -> None:
    """Verify two-stage association preserves track ID when confidence drops.

    Simulates a moving parcel detected at high confidence for 3 frames, dipping
    to low confidence for 2 frames, and recovering high confidence without
    creating a duplicate track ID.

    Returns:
        None.
    """
    logger.debug("Entering test_tracker_maintains_id_through_low_confidence_dip")
    calibrator = _build_identity_calibrator()
    tracker = ByteTrackTracker(
        TrackerConfig(high_conf_threshold=0.55, low_conf_threshold=0.20, min_hits_to_confirm=2),
        calibrator,
    )

    confs = [0.90, 0.88, 0.85, 0.30, 0.28, 0.87]
    observed_ids = set()
    for i, conf in enumerate(confs):
        x = 50.0 + i * 15.0
        det = Detection(bbox=(x, 100.0, x + 80.0, 180.0), confidence=conf)
        tracks = tracker.update([det], frame_idx=i, timestamp_s=i / 30.0)
        assert len(tracks) == 1
        observed_ids.add(tracks[0].track_id)

    assert len(observed_ids) == 1
    logger.debug("Exiting test_tracker_maintains_id_through_low_confidence_dip")


def test_multizone_counter_forward_only_and_no_double_count() -> None:
    """Verify directional counting ignores reverse motion and prevents double counts.

    Drives one parcel forward across the trigger line (expected count = 1),
    oscillates it near the trigger boundary, and drives a second parcel backward
    across the line (expected count remains 1).

    Returns:
        None.
    """
    logger.debug("Entering test_multizone_counter_forward_only_and_no_double_count")
    calibrator = _build_identity_calibrator()
    tracker = ByteTrackTracker(TrackerConfig(min_hits_to_confirm=2), calibrator)
    counter = MultiZoneCounter(
        CounterConfig(
            entry_x_min_m=1.0,
            entry_x_max_m=1.4,
            trigger_x_m=1.6,
            exit_x_min_m=1.7,
            exit_x_max_m=2.4,
        )
    )
    speed_est = ObjectSpeedEstimator(ObjectSpeedConfig(min_track_points=2), calibrator)

    xs_forward = [100.0, 120.0, 140.0, 165.0, 158.0, 166.0, 195.0, 220.0]
    xs_backward = [220.0, 200.0, 180.0, 155.0, 130.0, 110.0, 95.0, 80.0]

    for idx, (xf, xb) in enumerate(zip(xs_forward, xs_backward)):
        dets = [
            Detection(bbox=(xf - 25, 60.0, xf + 25, 110.0), confidence=0.92),
            Detection(bbox=(xb - 25, 220.0, xb + 25, 270.0), confidence=0.92),
        ]
        tracks = tracker.update(dets, frame_idx=idx, timestamp_s=idx / 30.0)
        speeds = speed_est.estimate(tracks, belt_stopped=False)
        counter.update(tracks, speeds, frame_idx=idx, timestamp_s=idx / 30.0)

    assert counter.cumulative_count == 1
    logger.debug("Exiting test_multizone_counter_forward_only_and_no_double_count")


def _run_counter(det_rows, counter_cfg: CounterConfig) -> MultiZoneCounter:
    """Feed per-frame detection lists through tracker, speed and counter."""
    calibrator = _build_identity_calibrator()
    tracker = ByteTrackTracker(TrackerConfig(min_hits_to_confirm=2), calibrator)
    counter = MultiZoneCounter(counter_cfg)
    speed_est = ObjectSpeedEstimator(ObjectSpeedConfig(min_track_points=2), calibrator)
    for idx, dets in enumerate(det_rows):
        tracks = tracker.update(dets, frame_idx=idx, timestamp_s=idx / 30.0)
        speeds = speed_est.estimate(tracks, belt_stopped=False)
        counter.update(tracks, speeds, frame_idx=idx, timestamp_s=idx / 30.0)
    return counter


def test_fragment_inside_parcel_box_is_not_counted() -> None:
    """A small box riding inside a larger parcel's box is one object, not two."""
    rows = []
    for i in range(12):
        x = 100.0 + i * 10.0
        rows.append(
            [
                Detection(bbox=(x - 40, 60.0, x + 40, 140.0), confidence=0.92),
                Detection(bbox=(x - 10, 90.0, x + 15, 120.0), confidence=0.80),
            ]
        )
    counter = _run_counter(rows, CounterConfig(trigger_x_m=1.6, exit_x_min_m=1.7, exit_x_max_m=2.4))
    assert counter.cumulative_count == 1


def test_side_by_side_parcels_are_both_counted() -> None:
    """Fragment suppression must not merge two real parcels moving side by side."""
    rows = []
    for i in range(12):
        x = 100.0 + i * 10.0
        rows.append(
            [
                Detection(bbox=(x - 30, 60.0, x + 30, 120.0), confidence=0.92),
                Detection(bbox=(x - 30, 126.0, x + 30, 186.0), confidence=0.92),
            ]
        )
    counter = _run_counter(rows, CounterConfig(trigger_x_m=1.6, exit_x_min_m=1.7, exit_x_max_m=2.4))
    assert counter.cumulative_count == 2


def test_min_approach_ignores_track_born_at_the_line() -> None:
    """With min_approach_m set, an ID first seen right at the trigger is not counted."""
    rows = [[Detection(bbox=(x - 25, 60.0, x + 25, 110.0), confidence=0.92)] for x in (155.0, 165.0, 175.0, 185.0)]
    cfg = dict(trigger_x_m=1.6, exit_x_min_m=1.7, exit_x_max_m=2.4)
    assert _run_counter(rows, CounterConfig(**cfg)).cumulative_count == 1
    assert _run_counter(rows, CounterConfig(min_approach_m=0.2, **cfg)).cumulative_count == 0
