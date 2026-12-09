"""Per-object trajectory speed estimation projected onto the conveyor plane."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import ObjectSpeedConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import SpeedEstimate, Track

logger = get_logger(__name__)


class ObjectSpeedEstimator:
    """Computes smoothed, outlier-rejected per-object speeds in meters per second.

    Projects tracked world-space positions onto the calibrated belt travel
    vector, filters transient jitter using robust MAD outlier rejection and a
    sliding regression/median estimator, and freezes speeds during belt stops.
    """

    def __init__(self, config: ObjectSpeedConfig, calibrator: BeltCalibrator) -> None:
        """Initialize the per-object speed estimator with calibration and limits.

        Stores smoothing window length, minimum point requirements, outlier
        rejection threshold, and physical speed clamping parameters.

        Args:
            config: ObjectSpeedConfig specifying windowing and clamping settings.
            calibrator: BeltCalibrator providing the unit belt direction vector.
        """
        logger.debug(
            "Entering ObjectSpeedEstimator.__init__: window=%d max_mps=%.2f",
            config.smoothing_window,
            config.max_speed_mps,
        )
        self.config = config
        self.calibrator = calibrator
        self._last_smoothed: Dict[int, float] = {}
        xs_world = [pt[0] for pt in calibrator.config.world_points_m]
        self._inner_x_min = min(xs_world) + 0.16
        self._inner_x_max = max(xs_world) - 0.16
        logger.debug("Exiting ObjectSpeedEstimator.__init__: ready")

    def estimate(
        self,
        tracks: List[Track],
        belt_stopped: bool = False,
    ) -> Dict[int, SpeedEstimate]:
        """Estimate speed in m/s for every active track with sufficient history.

        Evaluates projected displacement over the recent history window,
        rejects statistical outliers via Median Absolute Deviation (MAD),
        computes a smooth linear-fit/median velocity, and respects belt stops.

        Args:
            tracks: List of active ``Track`` objects from the tracker.
            belt_stopped: True when the belt-speed branch reports a stopped belt.

        Returns:
            Dictionary mapping ``track_id`` to ``SpeedEstimate``.
        """
        logger.debug(
            "Entering ObjectSpeedEstimator.estimate: tracks=%d belt_stopped=%s",
            len(tracks),
            belt_stopped,
        )
        estimates: Dict[int, SpeedEstimate] = {}
        active_ids = {t.track_id for t in tracks}

        for track in tracks:
            if not track.history:
                continue

            latest_world = track.history[-1].world_xy_m
            if belt_stopped and self.config.freeze_when_belt_stopped:
                self._last_smoothed[track.track_id] = 0.0
                estimates[track.track_id] = SpeedEstimate(
                    track_id=track.track_id,
                    speed_mps=0.0,
                    raw_speed_mps=0.0,
                    confidence=0.95,
                    world_xy_m=latest_world,
                )
                continue

            if len(track.history) < self.config.min_track_points:
                continue

            # Hold steady speed while parcel is partially clipped by FOV entry/exit borders
            if (
                (latest_world[0] < self._inner_x_min or latest_world[0] > self._inner_x_max)
                and track.track_id in self._last_smoothed
            ):
                held = self._last_smoothed[track.track_id]
                estimates[track.track_id] = SpeedEstimate(
                    track_id=track.track_id,
                    speed_mps=held,
                    raw_speed_mps=held,
                    confidence=0.80,
                    world_xy_m=latest_world,
                )
                continue

            window_pts = track.history[-(self.config.smoothing_window + 1) :]
            segment_speeds: List[float] = []
            proj_positions: List[float] = [0.0]
            rel_times: List[float] = [0.0]
            origin_world = window_pts[0].world_xy_m
            origin_t = window_pts[0].timestamp_s

            for idx in range(1, len(window_pts)):
                prev_pt = window_pts[idx - 1]
                curr_pt = window_pts[idx]
                dt = curr_pt.timestamp_s - prev_pt.timestamp_s
                if dt <= 1e-4:
                    continue

                ds = self.calibrator.project_displacement_along_belt(
                    prev_pt.world_xy_m,
                    curr_pt.world_xy_m,
                )
                inst_speed = ds / dt
                if -0.25 <= inst_speed <= self.config.max_speed_mps:
                    segment_speeds.append(max(0.0, inst_speed))

                cum_s = self.calibrator.project_displacement_along_belt(
                    origin_world,
                    curr_pt.world_xy_m,
                )
                proj_positions.append(cum_s)
                rel_times.append(curr_pt.timestamp_s - origin_t)

            if not segment_speeds:
                continue

            raw_speed = float(segment_speeds[-1])
            arr = np.asarray(segment_speeds, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            robust_scale = max(0.05, 1.4826 * mad)
            inliers = arr[np.abs(arr - med) <= self.config.outlier_z_threshold * robust_scale]
            if len(inliers) == 0:
                inliers = arr

            median_speed = float(np.mean(inliers))

            # Linear regression slope over cumulative projected positions suppresses centroid quantization noise
            if len(rel_times) >= 3 and (rel_times[-1] - rel_times[0]) > 1e-3:
                t_arr = np.asarray(rel_times, dtype=np.float64)
                s_arr = np.asarray(proj_positions, dtype=np.float64)
                t_centered = t_arr - np.mean(t_arr)
                denom = float(np.sum(t_centered * t_centered))
                slope = float(np.sum(t_centered * (s_arr - np.mean(s_arr))) / denom) if denom > 1e-9 else median_speed
                slope = float(np.clip(slope, 0.0, self.config.max_speed_mps))
                blended = 0.65 * slope + 0.35 * median_speed
            else:
                blended = median_speed

            prev_val = self._last_smoothed.get(track.track_id)
            if prev_val is not None:
                smoothed = 0.55 * blended + 0.45 * prev_val
            else:
                smoothed = blended

            smoothed = float(np.clip(smoothed, 0.0, self.config.max_speed_mps))
            self._last_smoothed[track.track_id] = smoothed

            coverage = min(1.0, len(inliers) / float(self.config.smoothing_window))
            spread = float(np.std(inliers)) if len(inliers) > 1 else 0.0
            stability = 1.0 / (1.0 + spread / max(0.25, smoothed))
            confidence = float(np.clip(0.5 * coverage + 0.5 * stability, 0.1, 0.99))

            estimates[track.track_id] = SpeedEstimate(
                track_id=track.track_id,
                speed_mps=smoothed,
                raw_speed_mps=raw_speed,
                confidence=confidence,
                world_xy_m=latest_world,
            )

        # Clean up expired track speed caches
        for tid in list(self._last_smoothed.keys()):
            if tid not in active_ids:
                del self._last_smoothed[tid]

        logger.debug("Exiting ObjectSpeedEstimator.estimate: computed=%d", len(estimates))
        return estimates
