"""ByteTrack-style multi-object tracker using Kalman motion and 2-stage IoU."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import TrackerConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import Detection, Track, TrackPoint

logger = get_logger(__name__)


def compute_iou_matrix(
    boxes_a: List[Tuple[float, float, float, float]],
    boxes_b: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute pairwise Intersection-over-Union (IoU) matrix for two box lists.

    Vectorizes coordinate broadcasting to produce an (M, N) float64 IoU matrix
    in [0.0, 1.0] for Hungarian assignment matching.

    Args:
        boxes_a: First list of M boxes in (x1, y1, x2, y2) format.
        boxes_b: Second list of N boxes in (x1, y1, x2, y2) format.

    Returns:
        Float64 array of shape (M, N) containing pairwise IoU values.
    """
    logger.debug("Entering compute_iou_matrix: m=%d n=%d", len(boxes_a), len(boxes_b))
    if not boxes_a or not boxes_b:
        empty = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
        logger.debug("Exiting compute_iou_matrix: empty shape=%s", empty.shape)
        return empty

    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = np.maximum(1e-9, area_a + area_b - inter_area)

    iou = inter_area / union
    logger.debug("Exiting compute_iou_matrix: max_iou=%.4f", float(np.max(iou)))
    return iou


class _KalmanBoxState:
    """Lightweight constant-velocity Kalman filter for 2D bounding boxes."""

    def __init__(self, bbox: Tuple[float, float, float, float]) -> None:
        """Initialize 8D state [cx, cy, w, h, vx, vy, vw, vh] from initial bbox.

        Sets initial velocity estimates to zero with high velocity covariance so
        the filter rapidly adapts to observed conveyor motion on early hits.

        Args:
            bbox: Initial bounding box (x1, y1, x2, y2) in pixels.
        """
        logger.debug("Entering _KalmanBoxState.__init__: bbox=%s", bbox)
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        w = max(2.0, bbox[2] - bbox[0])
        h = max(2.0, bbox[3] - bbox[1])

        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 250.0, 250.0, 50.0, 50.0])
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.Q = np.diag([1.0, 1.0, 0.5, 0.5, 4.0, 4.0, 1.0, 1.0])
        self.R = np.diag([6.0, 6.0, 8.0, 8.0])
        logger.debug("Exiting _KalmanBoxState.__init__: initialized state")

    def predict(self) -> Tuple[float, float, float, float]:
        """Advance the state one frame forward under the linear motion model.

        Propagates mean state and covariance, dampens velocity slightly to stay
        stable during belt deceleration, and returns predicted (x1, y1, x2, y2).

        Returns:
            Predicted bounding box tuple (x1, y1, x2, y2) in pixels.
        """
        logger.debug("Entering _KalmanBoxState.predict")
        self.x = self.F @ self.x
        # Mild velocity damping prevents runaway drift on sudden belt stops
        self.x[4:8] *= 0.92
        self.P = self.F @ self.P @ self.F.T + self.Q
        bbox = self.to_bbox()
        logger.debug("Exiting _KalmanBoxState.predict: bbox=%s", bbox)
        return bbox

    def update(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Incorporate an observed detection bounding box via Kalman measurement step.

        Computes innovation, Kalman gain, and updated posterior state and
        covariance, returning the filtered bounding box.

        Args:
            bbox: Associated observed bounding box (x1, y1, x2, y2).

        Returns:
            Updated bounding box tuple (x1, y1, x2, y2) in pixels.
        """
        logger.debug("Entering _KalmanBoxState.update: bbox=%s", bbox)
        z = np.array(
            [
                0.5 * (bbox[0] + bbox[2]),
                0.5 * (bbox[1] + bbox[3]),
                max(2.0, bbox[2] - bbox[0]),
                max(2.0, bbox[3] - bbox[1]),
            ],
            dtype=np.float64,
        )
        y_err = z - self.H @ self.x
        s_mat = self.H @ self.P @ self.H.T + self.R
        k_gain = self.P @ self.H.T @ np.linalg.inv(s_mat)
        self.x = self.x + k_gain @ y_err
        identity = np.eye(8, dtype=np.float64)
        self.P = (identity - k_gain @ self.H) @ self.P
        filtered = self.to_bbox()
        logger.debug("Exiting _KalmanBoxState.update: filtered=%s", filtered)
        return filtered

    def to_bbox(self) -> Tuple[float, float, float, float]:
        """Convert internal [cx, cy, w, h] state vector into (x1, y1, x2, y2) box.

        Clamps box width and height to at least 2 pixels so downstream IoU
        calculations remain well-conditioned.

        Returns:
            Bounding box tuple (x1, y1, x2, y2) in pixels.
        """
        logger.debug("Entering _KalmanBoxState.to_bbox")
        cx, cy, w, h = self.x[:4]
        w = max(2.0, float(w))
        h = max(2.0, float(h))
        box = (float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h))
        logger.debug("Exiting _KalmanBoxState.to_bbox: box=%s", box)
        return box


class ByteTrackTracker:
    """Two-stage ByteTrack-style multi-object tracker with metric world history.

    Associates high-confidence detections first via IoU + linear assignment,
    then recovers occluded or flickering tracks with low-confidence detections,
    while recording calibrated world coordinates on every updated track.
    """

    def __init__(
        self,
        config: TrackerConfig,
        calibrator: BeltCalibrator,
        max_history_len: int = 120,
    ) -> None:
        """Initialize tracker state, ID counter, and metric calibrator reference.

        Configures confidence thresholds, IoU matching gates, track expiration
        age, and confirmation hit count.

        Args:
            config: TrackerConfig containing ByteTrack association hyperparameters.
            calibrator: BeltCalibrator used to store metric world positions per hit.
            max_history_len: Maximum number of historical points kept per track.
        """
        logger.debug("Entering ByteTrackTracker.__init__: max_lost=%d", config.max_time_lost_frames)
        self.config = config
        self.calibrator = calibrator
        self.max_history_len = max_history_len
        self._next_id = 1
        self._tracks: Dict[int, Track] = {}
        self._kalman_states: Dict[int, _KalmanBoxState] = {}
        logger.debug("Exiting ByteTrackTracker.__init__: ready")

    def _associate(
        self,
        track_ids: List[int],
        detections: List[Detection],
        iou_threshold: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Match a list of track IDs to candidate detections via Hungarian algorithm.

        Builds an IoU matrix between predicted track boxes and detection boxes,
        solves minimum-cost assignment, and rejects pairs below ``iou_threshold``.

        Args:
            track_ids: Candidate active track IDs to match.
            detections: Candidate ``Detection`` list.
            iou_threshold: Minimum IoU required to accept a matched pair.

        Returns:
            Tuple of (matched_pairs, unmatched_track_ids, unmatched_det_indices).
        """
        logger.debug(
            "Entering ByteTrackTracker._associate: tracks=%d dets=%d thresh=%.2f",
            len(track_ids),
            len(detections),
            iou_threshold,
        )
        if not track_ids or not detections:
            logger.debug("Exiting ByteTrackTracker._associate: empty side")
            return [], list(track_ids), list(range(len(detections)))

        track_boxes = [self._tracks[tid].bbox for tid in track_ids]
        det_boxes = [det.bbox for det in detections]
        iou_mat = compute_iou_matrix(track_boxes, det_boxes)
        cost_mat = 1.0 - iou_mat

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matches: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_threshold:
                matches.append((track_ids[r], int(c)))
                matched_t.add(track_ids[r])
                matched_d.add(int(c))

        unmatched_tracks = [tid for tid in track_ids if tid not in matched_t]
        unmatched_dets = [idx for idx in range(len(detections)) if idx not in matched_d]
        logger.debug(
            "Exiting ByteTrackTracker._associate: matched=%d unmatched_t=%d unmatched_d=%d",
            len(matches),
            len(unmatched_tracks),
            len(unmatched_dets),
        )
        return matches, unmatched_tracks, unmatched_dets

    def update(
        self,
        detections: List[Detection],
        frame_idx: int,
        timestamp_s: float,
    ) -> List[Track]:
        """Predict existing tracks and associate current-frame detections.

        Runs Kalman prediction on all living tracks, executes two-stage ByteTrack
        matching (high-confidence then low-confidence), creates new tracks from
        unmatched high-confidence detections, and prunes expired tracks.

        Args:
            detections: List of ``Detection`` objects from the current frame.
            frame_idx: Zero-based sequential frame index.
            timestamp_s: Frame timestamp in seconds.

        Returns:
            List of currently active (non-expired) ``Track`` instances.
        """
        logger.debug(
            "Entering ByteTrackTracker.update: frame=%d dets=%d active=%d",
            frame_idx,
            len(detections),
            len(self._tracks),
        )
        # Step 1: Predict all existing tracks forward
        for tid, track in self._tracks.items():
            track.bbox = self._kalman_states[tid].predict()
            track.age += 1
            track.time_since_update += 1

        high_dets = [d for d in detections if d.confidence >= self.config.high_conf_threshold]
        low_dets = [
            d
            for d in detections
            if self.config.low_conf_threshold <= d.confidence < self.config.high_conf_threshold
        ]

        active_ids = list(self._tracks.keys())
        matches_hi, unmatched_track_ids, unmatched_hi_indices = self._associate(
            active_ids,
            high_dets,
            self.config.match_iou_threshold,
        )

        # Step 2: Second-stage association on remaining tracks with low-conf detections
        matches_lo, still_unmatched_ids, _ = self._associate(
            unmatched_track_ids,
            low_dets,
            self.config.second_stage_iou_threshold,
        )

        # Apply matched updates
        for tid, det_idx in matches_hi:
            self._apply_match(tid, high_dets[det_idx], frame_idx, timestamp_s)
        for tid, det_idx in matches_lo:
            self._apply_match(tid, low_dets[det_idx], frame_idx, timestamp_s)

        # Step 3: Spawn new tracks from unmatched high-confidence detections
        for det_idx in unmatched_hi_indices:
            det = high_dets[det_idx]
            tid = self._next_id
            self._next_id += 1
            kf = _KalmanBoxState(det.bbox)
            self._kalman_states[tid] = kf
            centroid = det.centroid_px
            world_xy = self.calibrator.pixel_to_world(centroid)
            pt = TrackPoint(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                centroid_px=centroid,
                world_xy_m=world_xy,
                confidence=det.confidence,
            )
            track = Track(
                track_id=tid,
                bbox=det.bbox,
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
                hits=1,
                age=1,
                time_since_update=0,
                is_confirmed=(1 >= self.config.min_hits_to_confirm),
                history=[pt],
            )
            self._tracks[tid] = track

        # Step 4: Prune expired tracks
        expired = [
            tid
            for tid in still_unmatched_ids
            if self._tracks[tid].time_since_update > self.config.max_time_lost_frames
        ]
        for tid in expired:
            del self._tracks[tid]
            del self._kalman_states[tid]

        active_tracks = list(self._tracks.values())
        logger.debug("Exiting ByteTrackTracker.update: returning %d tracks", len(active_tracks))
        return active_tracks

    def _apply_match(
        self,
        track_id: int,
        det: Detection,
        frame_idx: int,
        timestamp_s: float,
    ) -> None:
        """Update a matched track's Kalman state, hit counters, and world history.

        Maps the detection centroid onto the metric belt plane, appends a new
        ``TrackPoint``, and marks the track confirmed once ``min_hits_to_confirm``
        is reached.

        Args:
            track_id: Matched persistent track identifier.
            det: Matched ``Detection`` observation.
            frame_idx: Current frame index.
            timestamp_s: Current frame timestamp in seconds.

        Returns:
            None. Mutates track and Kalman state in-place.
        """
        logger.debug("Entering ByteTrackTracker._apply_match: track_id=%d frame=%d", track_id, frame_idx)
        track = self._tracks[track_id]
        filtered_bbox = self._kalman_states[track_id].update(det.bbox)
        track.bbox = filtered_bbox
        track.confidence = det.confidence
        track.hits += 1
        track.time_since_update = 0
        if track.hits >= self.config.min_hits_to_confirm:
            track.is_confirmed = True

        # Use filtered bbox center or raw detection centroid for smooth world trajectory
        centroid = det.centroid_px
        world_xy = self.calibrator.pixel_to_world(centroid)
        track.history.append(
            TrackPoint(
                frame_idx=frame_idx,
                timestamp_s=timestamp_s,
                centroid_px=centroid,
                world_xy_m=world_xy,
                confidence=det.confidence,
            )
        )
        if len(track.history) > self.max_history_len:
            track.history = track.history[-self.max_history_len :]
        logger.debug("Exiting ByteTrackTracker._apply_match: hits=%d confirmed=%s", track.hits, track.is_confirmed)
