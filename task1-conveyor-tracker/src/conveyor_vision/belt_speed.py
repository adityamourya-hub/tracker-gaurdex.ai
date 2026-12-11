"""Independent conveyor belt speed estimator fusing dense flow and features.

Operates strictly on unoccluded belt-surface regions by masking out detected
objects and static side guide rails. Combines illumination-normalized Farneback
dense optical flow with grid-stratified Shi-Tomasi + forward-backward
Lucas-Kanade sparse tracking and RANSAC outlier rejection via Bayesian fusion,
adaptive temporal smoothing, and dual-criteria stop detection.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import BeltSpeedConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import BeltEstimate, Detection

logger = get_logger(__name__)


class BeltSpeedEstimator:
    """Estimates physical conveyor belt surface velocity independently of objects."""

    def __init__(
        self,
        config: BeltSpeedConfig,
        calibrator: BeltCalibrator,
        stop_threshold_mps: float = 0.03,
        stop_hold_frames: int = 4,
    ) -> None:
        """Initialize the belt speed estimator and optical-flow/feature state.

        Sets up CLAHE contrast normalization for illumination robustness,
        configures dense Farneback and grid-stratified sparse LK parameters,
        and initializes stop-detection hysteresis counters.

        Args:
            config: BeltSpeedConfig holding optical flow, feature, and EMA settings.
            calibrator: BeltCalibrator for ROI masking and pixel-to-meter projection.
            stop_threshold_mps: Speed floor below which frames count toward stop state.
            stop_hold_frames: Consecutive low-speed frames needed to declare belt stop.
        """
        logger.debug(
            "Entering BeltSpeedEstimator.__init__: stop_thresh=%.3f hold=%d",
            stop_threshold_mps,
            stop_hold_frames,
        )
        self.config = config
        self.calibrator = calibrator
        self.stop_threshold_mps = stop_threshold_mps
        self.stop_hold_frames = stop_hold_frames

        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._belt_roi_mask: Optional[np.ndarray] = None
        self._zone_masks: Optional[List[np.ndarray]] = None
        self._prev_gray_norm: Optional[np.ndarray] = None
        self._prev_belt_mask: Optional[np.ndarray] = None
        self._prev_timestamp_s: Optional[float] = None
        self._ema_speed_mps: float = 0.0
        self._low_speed_streak: int = 0
        self._is_stopped: bool = False
        self.last_sparse_vectors_px: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        logger.debug("Exiting BeltSpeedEstimator.__init__: ready")

    def _preprocess_gray(self, frame: np.ndarray) -> np.ndarray:
        """Convert BGR frame to illumination-normalized grayscale for flow tracking.

        Applies CLAHE local histogram equalization so global brightness swings
        and moving shadows preserve belt surface texture gradients.

        Args:
            frame: Input BGR frame of shape (H, W, 3).

        Returns:
            Uint8 contrast-normalized grayscale image of shape (H, W).
        """
        logger.debug("Entering BeltSpeedEstimator._preprocess_gray: shape=%s", frame.shape)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        normalized = self._clahe.apply(gray)
        logger.debug("Exiting BeltSpeedEstimator._preprocess_gray: done")
        return normalized

    def _ensure_roi_zones(self, frame_shape: Tuple[int, int]) -> None:
        """Initialize full belt ROI mask and 3 spatial sub-zone masks for corners.

        Partitions the calibrated belt interior into three equal longitudinal
        bands so sparse feature selection samples across all unoccluded zones
        rather than clustering on a single bright patch.

        Args:
            frame_shape: Image dimensions (H, W).

        Returns:
            None. Populates internal ``_belt_roi_mask`` and ``_zone_masks``.
        """
        logger.debug("Entering BeltSpeedEstimator._ensure_roi_zones: shape=%s", frame_shape)
        if self._belt_roi_mask is not None and self._belt_roi_mask.shape == frame_shape:
            logger.debug("Exiting BeltSpeedEstimator._ensure_roi_zones: cached")
            return

        x_min, y_min, x_max, y_max = self.config.belt_roi_world_m
        self._belt_roi_mask = self.calibrator.create_world_roi_mask(
            frame_shape,
            (x_min, y_min, x_max, y_max),
        )
        span = (x_max - x_min) / 3.0
        self._zone_masks = [
            self.calibrator.create_world_roi_mask(
                frame_shape,
                (x_min + i * span, y_min, x_min + (i + 1) * span, y_max),
            )
            for i in range(3)
        ]
        logger.debug("Exiting BeltSpeedEstimator._ensure_roi_zones: created 3 bands")

    def _build_surface_mask(
        self,
        frame_shape: Tuple[int, int],
        detections: List[Detection],
    ) -> np.ndarray:
        """Build a binary mask covering only visible, unoccluded belt surface pixels.

        Starts from the calibrated belt interior ROI (excluding side rails) and
        subtracts dilated bounding boxes for all currently detected parcels.

        Args:
            frame_shape: Image dimensions (H, W).
            detections: Current-frame object detections to mask out.

        Returns:
            Uint8 binary mask (H, W) with 255 on visible belt surface pixels.
        """
        logger.debug("Entering BeltSpeedEstimator._build_surface_mask: dets=%d", len(detections))
        self._ensure_roi_zones(frame_shape)
        assert self._belt_roi_mask is not None
        mask = self._belt_roi_mask.copy()
        pad = int(self.config.object_mask_dilation_px)
        h, w = frame_shape
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            px1 = max(0, int(np.floor(x1)) - pad)
            py1 = max(0, int(np.floor(y1)) - pad)
            px2 = min(w - 1, int(np.ceil(x2)) + pad)
            py2 = min(h - 1, int(np.ceil(y2)) + pad)
            if px2 > px1 and py2 > py1:
                cv2.rectangle(mask, (px1, py1), (px2, py2), 0, -1)

        logger.debug(
            "Exiting BeltSpeedEstimator._build_surface_mask: active_px=%d",
            int(np.count_nonzero(mask)),
        )
        return mask

    def _select_stratified_corners(
        self,
        gray: np.ndarray,
        surface_mask: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Select Shi-Tomasi corners balanced across longitudinal belt sub-zones.

        Distributes corner budgets evenly across the 3 belt zones so dense
        parcels in one zone never starve the sparse tracker of features in
        unoccluded zones.

        Args:
            gray: Contrast-normalized previous grayscale image.
            surface_mask: Valid unoccluded belt surface mask (H, W).

        Returns:
            Float32 array of corners of shape (N, 1, 2) or None if none found.
        """
        logger.debug("Entering BeltSpeedEstimator._select_stratified_corners")
        if not self._zone_masks:
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=self.config.max_corners,
                qualityLevel=self.config.feature_quality,
                minDistance=self.config.min_feature_distance,
                mask=surface_mask,
            )
            logger.debug("Exiting BeltSpeedEstimator._select_stratified_corners: unzoned=%d", 0 if pts is None else len(pts))
            return pts

        per_zone_budget = max(12, self.config.max_corners // len(self._zone_masks))
        collected: List[np.ndarray] = []
        for zone_mask in self._zone_masks:
            z_valid = cv2.bitwise_and(surface_mask, zone_mask)
            if np.count_nonzero(z_valid) < 200:
                continue
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=per_zone_budget,
                qualityLevel=self.config.feature_quality,
                minDistance=self.config.min_feature_distance,
                mask=z_valid,
            )
            if pts is not None and len(pts) > 0:
                collected.append(pts)

        if not collected:
            logger.debug("Exiting BeltSpeedEstimator._select_stratified_corners: none")
            return None

        merged = np.concatenate(collected, axis=0)
        logger.debug("Exiting BeltSpeedEstimator._select_stratified_corners: total=%d", len(merged))
        return merged

    def _estimate_dense_farneback(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        surface_mask: np.ndarray,
        dt: float,
    ) -> Tuple[float, float, float]:
        """Estimate belt speed from dense Farneback optical flow on masked pixels.

        Computes pyramid flow at half resolution for real-time CPU throughput,
        projects valid belt-pixel flow vectors into world meters via homography,
        and returns the median speed, robust variance, and confidence.

        Args:
            prev_gray: Previous contrast-normalized grayscale image.
            curr_gray: Current contrast-normalized grayscale image.
            surface_mask: Combined binary mask valid across both frames.
            dt: Elapsed time between frames in seconds.

        Returns:
            Tuple of (speed_mps, variance, confidence).
        """
        logger.debug("Entering BeltSpeedEstimator._estimate_dense_farneback: dt=%.4f", dt)
        scale = 0.5
        prev_small = cv2.resize(prev_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(surface_mask, (prev_small.shape[1], prev_small.shape[0]), interpolation=cv2.INTER_NEAREST)

        flow = cv2.calcOpticalFlowFarneback(
            prev_small,
            curr_small,
            None,
            pyr_scale=self.config.farneback_pyr_scale,
            levels=self.config.farneback_levels,
            winsize=self.config.farneback_winsize,
            iterations=self.config.farneback_iterations,
            poly_n=self.config.farneback_poly_n,
            poly_sigma=self.config.farneback_poly_sigma,
            flags=0,
        )

        ys, xs = np.where(mask_small > 0)
        if len(xs) < 60:
            logger.debug("Exiting BeltSpeedEstimator._estimate_dense_farneback: insufficient pixels")
            return 0.0, 1.0, 0.0

        if len(xs) > 1200:
            idx = np.linspace(0, len(xs) - 1, 1200, dtype=int)
            xs = xs[idx]
            ys = ys[idx]

        fx = flow[ys, xs, 0] / scale
        fy = flow[ys, xs, 1] / scale

        pts0 = np.column_stack([xs / scale, ys / scale]).astype(np.float64)
        pts1 = np.column_stack([pts0[:, 0] + fx, pts0[:, 1] + fy]).astype(np.float64)

        w0 = self.calibrator.pixels_to_world_batch(pts0)
        w1 = self.calibrator.pixels_to_world_batch(pts1)
        deltas = w1 - w0
        speeds = (deltas @ self.calibrator.belt_unit_vec) / dt
        speeds = speeds[(speeds >= -0.2) & (speeds <= self.config.max_belt_speed_mps)]

        if len(speeds) < 20:
            logger.debug("Exiting BeltSpeedEstimator._estimate_dense_farneback: too few valid vectors")
            return 0.0, 1.0, 0.0

        med_speed = max(0.0, float(np.median(speeds)))
        mad = float(np.median(np.abs(speeds - med_speed)))
        sigma = max(0.015, 1.4826 * mad)
        var = sigma * sigma
        conf = float(np.clip(1.0 / (1.0 + 4.0 * sigma), 0.1, 0.96))
        logger.debug(
            "Exiting BeltSpeedEstimator._estimate_dense_farneback: speed=%.4f sigma=%.4f",
            med_speed,
            sigma,
        )
        return med_speed, var, conf

    def _estimate_sparse_features(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        surface_mask: np.ndarray,
        dt: float,
    ) -> Tuple[float, float, float, int, float]:
        """Estimate belt speed via stratified corners, forward-backward LK, and RANSAC.

        Detects corners balanced across belt zones, tracks bi-directionally with
        pyramidal Lucas-Kanade, applies affine RANSAC to discard non-belt motion,
        and returns metric speed, variance, confidence, inlier count, and median px shift.

        Args:
            prev_gray: Previous contrast-normalized grayscale image.
            curr_gray: Current contrast-normalized grayscale image.
            surface_mask: Binary mask restricting corners to visible belt texture.
            dt: Elapsed time between frames in seconds.

        Returns:
            Tuple of (speed_mps, variance, confidence, inlier_count, median_px_disp).
        """
        logger.debug("Entering BeltSpeedEstimator._estimate_sparse_features: dt=%.4f", dt)
        self.last_sparse_vectors_px = []
        p0 = self._select_stratified_corners(prev_gray, surface_mask)
        if p0 is None or len(p0) < 6:
            logger.debug("Exiting BeltSpeedEstimator._estimate_sparse_features: too few corners")
            return 0.0, 1.0, 0.0, 0, 0.0

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        p1, status_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **lk_params)
        if p1 is None:
            logger.debug("Exiting BeltSpeedEstimator._estimate_sparse_features: LK failed")
            return 0.0, 1.0, 0.0, 0, 0.0

        p0_back, status_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **lk_params)
        fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
        valid = (status_fwd.reshape(-1) == 1) & (status_bwd.reshape(-1) == 1) & (fb_err < 1.5)

        pts0 = p0.reshape(-1, 2)[valid]
        pts1 = p1.reshape(-1, 2)[valid]
        if len(pts0) < 6:
            logger.debug("Exiting BeltSpeedEstimator._estimate_sparse_features: <6 FB inliers")
            return 0.0, 1.0, 0.0, 0, 0.0

        h, w = surface_mask.shape[:2]
        ix = np.clip(np.round(pts1[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(pts1[:, 1]).astype(int), 0, h - 1)
        on_belt = surface_mask[iy, ix] > 0
        pts0 = pts0[on_belt]
        pts1 = pts1[on_belt]

        if len(pts0) < 6:
            logger.debug("Exiting BeltSpeedEstimator._estimate_sparse_features: <6 masked inliers")
            return 0.0, 1.0, 0.0, 0, 0.0

        _, ransac_mask = cv2.estimateAffinePartial2D(
            pts0,
            pts1,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config.ransac_reproj_thresh_px,
        )
        if ransac_mask is not None:
            inlier_flags = ransac_mask.reshape(-1).astype(bool)
            if np.count_nonzero(inlier_flags) >= 4:
                pts0 = pts0[inlier_flags]
                pts1 = pts1[inlier_flags]

        med_px_disp = float(np.median(np.linalg.norm(pts1 - pts0, axis=1)))
        w0 = self.calibrator.pixels_to_world_batch(pts0)
        w1 = self.calibrator.pixels_to_world_batch(pts1)
        speeds = ((w1 - w0) @ self.calibrator.belt_unit_vec) / dt
        speeds = speeds[(speeds >= -0.2) & (speeds <= self.config.max_belt_speed_mps)]

        if len(speeds) < 4:
            logger.debug("Exiting BeltSpeedEstimator._estimate_sparse_features: <4 valid metric speeds")
            return 0.0, 1.0, 0.0, 0, med_px_disp

        med_speed = max(0.0, float(np.median(speeds)))
        mad = float(np.median(np.abs(speeds - med_speed)))
        sigma = max(0.012, 1.4826 * mad)
        inlier_count = int(len(speeds))

        for a, b in zip(pts0[:30], pts1[:30]):
            self.last_sparse_vectors_px.append(((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))

        var = sigma * sigma
        support = min(1.0, inlier_count / 35.0)
        conf = float(np.clip(support / (1.0 + 4.0 * sigma), 0.15, 0.98))
        logger.debug(
            "Exiting BeltSpeedEstimator._estimate_sparse_features: speed=%.4f inliers=%d px_disp=%.3f",
            med_speed,
            inlier_count,
            med_px_disp,
        )
        return med_speed, var, conf, inlier_count, med_px_disp

    def update(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        timestamp_s: float,
    ) -> BeltEstimate:
        """Estimate independent belt surface speed for the current video frame.

        Masks out detected parcels on both previous and current frames, runs
        dense optical flow and grid-stratified sparse tracking, performs
        inverse-variance Bayesian fusion with adaptive temporal smoothing, and
        applies dual-criteria stop-state hysteresis.

        Args:
            frame: Current undistorted BGR video frame of shape (H, W, 3).
            detections: Current-frame object detections to exclude from belt flow.
            timestamp_s: Current frame timestamp in seconds.

        Returns:
            ``BeltEstimate`` containing fused speed, branch readings, and state.
        """
        logger.debug(
            "Entering BeltSpeedEstimator.update: t=%.4f dets=%d",
            timestamp_s,
            len(detections),
        )
        curr_gray = self._preprocess_gray(frame)
        curr_mask = self._build_surface_mask(curr_gray.shape[:2], detections)
        roi_total = max(1, int(np.count_nonzero(self._belt_roi_mask)) if self._belt_roi_mask is not None else 1)
        masked_fraction = float(np.count_nonzero(curr_mask)) / float(roi_total)

        if self._prev_gray_norm is None or self._prev_timestamp_s is None or self._prev_belt_mask is None:
            self._prev_gray_norm = curr_gray
            self._prev_belt_mask = curr_mask
            self._prev_timestamp_s = timestamp_s
            init_est = BeltEstimate(
                belt_speed_mps=0.0,
                dense_flow_mps=0.0,
                sparse_feature_mps=0.0,
                is_stopped=False,
                confidence=0.0,
                active_feature_count=0,
                masked_fraction=masked_fraction,
            )
            logger.debug("Exiting BeltSpeedEstimator.update: warmup frame")
            return init_est

        dt = timestamp_s - self._prev_timestamp_s
        if dt <= 1e-4:
            dt = 1.0 / 30.0

        combined_mask = cv2.bitwise_and(self._prev_belt_mask, curr_mask)

        dense_mps, dense_var, dense_conf = self._estimate_dense_farneback(
            self._prev_gray_norm,
            curr_gray,
            combined_mask,
            dt,
        )
        sparse_mps, sparse_var, sparse_conf, inliers, med_px_disp = self._estimate_sparse_features(
            self._prev_gray_norm,
            curr_gray,
            combined_mask,
            dt,
        )

        w_dense = (1.0 / (dense_var + 2e-4)) if dense_conf > 0.0 else 0.0
        w_sparse = (1.0 / (sparse_var + 1.5e-4)) if (sparse_conf > 0.0 and inliers >= 6) else 0.0
        total_w = w_dense + w_sparse

        if total_w > 0.0:
            raw_fused = (w_dense * dense_mps + w_sparse * sparse_mps) / total_w
            fused_conf = float(np.clip((w_dense * dense_conf + w_sparse * sparse_conf) / total_w, 0.0, 0.99))
        else:
            raw_fused = self._ema_speed_mps
            fused_conf = 0.0

        raw_fused = float(np.clip(raw_fused, 0.0, self.config.max_belt_speed_mps))

        # Dual-criteria stop detection: metric speed floor OR sub-pixel static feature displacement
        is_near_zero = raw_fused < self.stop_threshold_mps or (inliers >= 6 and med_px_disp < 0.18)
        if is_near_zero:
            self._low_speed_streak += 1
        elif raw_fused >= self.stop_threshold_mps * 1.35:
            self._low_speed_streak = 0
            self._is_stopped = False

        if self._low_speed_streak >= self.stop_hold_frames:
            self._is_stopped = True
            self._ema_speed_mps = 0.0
            output_speed = 0.0
        else:
            # Adaptive windowing: faster EMA tracking during acceleration/deceleration ramps
            speed_delta = abs(raw_fused - self._ema_speed_mps)
            if speed_delta >= self.config.adaptive_delta_threshold_mps:
                alpha = self.config.adaptive_ema_fast_alpha
            else:
                alpha = self.config.ema_alpha
            self._ema_speed_mps = alpha * raw_fused + (1.0 - alpha) * self._ema_speed_mps
            output_speed = max(0.0, self._ema_speed_mps)

        self._prev_gray_norm = curr_gray
        self._prev_belt_mask = curr_mask
        self._prev_timestamp_s = timestamp_s

        estimate = BeltEstimate(
            belt_speed_mps=float(output_speed),
            dense_flow_mps=float(dense_mps),
            sparse_feature_mps=float(sparse_mps),
            is_stopped=self._is_stopped,
            confidence=fused_conf,
            active_feature_count=inliers,
            masked_fraction=masked_fraction,
        )
        logger.debug(
            "Exiting BeltSpeedEstimator.update: fused=%.4f dense=%.4f sparse=%.4f stopped=%s",
            estimate.belt_speed_mps,
            estimate.dense_flow_mps,
            estimate.sparse_feature_mps,
            estimate.is_stopped,
        )
        return estimate
