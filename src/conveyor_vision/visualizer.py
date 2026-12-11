"""Live HUD overlay renderer for conveyor monitoring visualization."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from conveyor_vision.belt_speed import BeltSpeedEstimator
from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import PipelineConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import FrameResult, PipelineState

logger = get_logger(__name__)


class PipelineVisualizer:
    """Renders real-time annotations, counting zones, trajectories, and telemetry."""

    def __init__(self, config: PipelineConfig, calibrator: BeltCalibrator) -> None:
        """Initialize the visualization overlay renderer with pipeline calibration.

        Stores zone bounds, visualization toggles, and a deterministic color
        palette for consistent per-track bounding boxes and trajectory trails.

        Args:
            config: PipelineConfig containing counter geometry and visualizer toggles.
            calibrator: BeltCalibrator projecting world-space zones into image pixels.
        """
        logger.debug("Entering PipelineVisualizer.__init__")
        self.config = config
        self.calibrator = calibrator
        self._palette: List[Tuple[int, int, int]] = [
            (60, 210, 110),
            (255, 180, 50),
            (85, 145, 255),
            (215, 105, 245),
            (80, 225, 235),
            (110, 240, 175),
        ]
        # Zones and the trigger line span the calibrated belt width, not a fixed 1 m.
        world_y = [float(pt[1]) for pt in config.calibration.world_points_m]
        self._belt_y_min_m = min(world_y)
        self._belt_y_max_m = max(world_y)
        # IDs already counted, so their boxes can be marked as such.
        self._counted_ids: Dict[int, float] = {}
        self._last_event: Optional[Tuple[int, float]] = None
        logger.debug("Exiting PipelineVisualizer.__init__: ready")

    def _draw_world_band(
        self,
        canvas: np.ndarray,
        x_min_m: float,
        x_max_m: float,
        color_bgr: Tuple[int, int, int],
        alpha: float,
    ) -> None:
        """Render a translucent perspective-aligned zone band across the belt width.

        Projects the four metric corners [x_min_m..x_max_m] x [belt width] into
        camera pixel coordinates and alpha-blends the polygon onto ``canvas``.

        Args:
            canvas: BGR image array modified in-place.
            x_min_m: Upstream belt coordinate in meters.
            x_max_m: Downstream belt coordinate in meters.
            color_bgr: Fill color tuple in BGR order.
            alpha: Blending opacity in [0.0, 1.0].

        Returns:
            None. Modifies ``canvas`` in-place.
        """
        logger.debug("Entering PipelineVisualizer._draw_world_band: x=[%.2f, %.2f]", x_min_m, x_max_m)
        corners = [
            self.calibrator.world_to_pixel((x_min_m, self._belt_y_min_m)),
            self.calibrator.world_to_pixel((x_max_m, self._belt_y_min_m)),
            self.calibrator.world_to_pixel((x_max_m, self._belt_y_max_m)),
            self.calibrator.world_to_pixel((x_min_m, self._belt_y_max_m)),
        ]
        poly = np.array(corners, dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], color_bgr)
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
        logger.debug("Exiting PipelineVisualizer._draw_world_band: done")

    def render(
        self,
        frame: np.ndarray,
        result: FrameResult,
        belt_estimator: Optional[BeltSpeedEstimator] = None,
    ) -> np.ndarray:
        """Render full telemetry HUD and track overlays onto a copy of the frame.

        Draws calibrated entry/trigger/exit zones, sparse belt surface flow
        vectors, tracked bounding boxes with IDs and individual speeds, trajectory
        trails, and a top status banner showing count, belt speed, and latency.

        Args:
            frame: Source BGR frame of shape (H, W, 3).
            result: ``FrameResult`` produced by ``ConveyorPipeline.process_frame``.
            belt_estimator: Optional ``BeltSpeedEstimator`` providing sparse vectors.

        Returns:
            Annotated BGR image array of shape (H, W, 3).
        """
        logger.debug("Entering PipelineVisualizer.render: frame=%d", result.frame_idx)
        canvas = frame.copy()
        for event in result.new_count_events:
            self._counted_ids[event.track_id] = event.speed_mps
            self._last_event = (event.track_id, event.speed_mps)
        vis_cfg = self.config.visualizer
        cnt_cfg = self.config.counter

        if vis_cfg.draw_zones:
            self._draw_world_band(canvas, cnt_cfg.entry_x_min_m, cnt_cfg.entry_x_max_m, (255, 190, 40), 0.14)
            self._draw_world_band(canvas, cnt_cfg.exit_x_min_m, cnt_cfg.exit_x_max_m, (70, 210, 90), 0.14)
            p_top = tuple(
                int(round(v)) for v in self.calibrator.world_to_pixel((cnt_cfg.trigger_x_m, self._belt_y_min_m))
            )
            p_bot = tuple(
                int(round(v)) for v in self.calibrator.world_to_pixel((cnt_cfg.trigger_x_m, self._belt_y_max_m))
            )
            line_col = (50, 240, 255) if not result.new_count_events else (40, 255, 80)
            cv2.line(canvas, p_top, p_bot, line_col, 3, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "TRIGGER LINE",
                (p_top[0] - 48, max(24, p_top[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                line_col,
                2,
                cv2.LINE_AA,
            )

        if vis_cfg.draw_belt_vectors and belt_estimator is not None:
            for p0, p1 in belt_estimator.last_sparse_vectors_px:
                a = (int(round(p0[0])), int(round(p0[1])))
                # Amplify arrow length 3x for human legibility
                dx = (p1[0] - p0[0]) * 3.0
                dy = (p1[1] - p0[1]) * 3.0
                b = (int(round(p0[0] + dx)), int(round(p0[1] + dy)))
                cv2.arrowedLine(canvas, a, b, (220, 235, 90), 1, tipLength=0.35)

        for track in result.tracks:
            if track.time_since_update > 2:
                continue
            color = self._palette[track.track_id % len(self._palette)]
            x1, y1, x2, y2 = [int(round(v)) for v in track.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            if vis_cfg.draw_trajectories and len(track.history) >= 2:
                pts = [
                    (int(round(pt.centroid_px[0])), int(round(pt.centroid_px[1])))
                    for pt in track.history[-vis_cfg.trajectory_length :]
                ]
                for idx in range(1, len(pts)):
                    cv2.line(canvas, pts[idx - 1], pts[idx], color, 2, cv2.LINE_AA)

            sp_est = result.object_speeds.get(track.track_id)
            if sp_est is not None:
                label = f"ID {track.track_id} | {sp_est.speed_mps:.2f} m/s"
            else:
                # Speed needs a few positions on the belt before it is reliable.
                label = f"ID {track.track_id} | measuring"
            if track.track_id in self._counted_ids:
                label += " | counted"
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 255, 80), 4)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (18, 20, 24),
                2,
                cv2.LINE_AA,
            )

        # Top telemetry HUD bar
        h, w = canvas.shape[:2]
        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, 78), (18, 20, 26), -1)
        cv2.addWeighted(hud_overlay, 0.80, canvas, 0.20, 0.0, dst=canvas)

        belt = result.belt_estimate
        state_color = {
            PipelineState.RUNNING: (70, 225, 110),
            PipelineState.BELT_STOPPED: (60, 95, 255),
            PipelineState.OCCLUSION_WARNING: (40, 185, 255),
        }.get(result.state, (200, 200, 200))

        cv2.putText(
            canvas,
            f"COUNT: {result.cumulative_count}",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (245, 248, 252),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"BELT: {belt.belt_speed_mps:.2f} m/s (flow {belt.dense_flow_mps:.2f} / feat {belt.sparse_feature_mps:.2f})",
            (230, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (130, 235, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"STATE: {result.state.value}",
            (22, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            state_color,
            2,
            cv2.LINE_AA,
        )

        # Belt speed bar gauge
        gauge_x1, gauge_y1, gauge_w, gauge_h = 230, 48, 260, 16
        cv2.rectangle(canvas, (gauge_x1, gauge_y1), (gauge_x1 + gauge_w, gauge_y1 + gauge_h), (65, 70, 80), -1)
        fill_ratio = min(1.0, belt.belt_speed_mps / 1.8)
        fill_w = int(round(gauge_w * fill_ratio))
        if fill_w > 0:
            cv2.rectangle(canvas, (gauge_x1, gauge_y1), (gauge_x1 + fill_w, gauge_y1 + gauge_h), state_color, -1)

        on_belt = sum(1 for t in result.tracks if t.time_since_update <= 2)
        last_txt = "LAST COUNTED: -"
        if self._last_event is not None:
            last_txt = f"LAST COUNTED: ID {self._last_event[0]} at {self._last_event[1]:.2f} m/s"
        cv2.putText(
            canvas,
            f"ON BELT: {on_belt}   {last_txt}",
            (w - 520, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (235, 240, 245),
            2,
            cv2.LINE_AA,
        )

        fps_est = 1000.0 / max(1e-3, result.processing_ms)
        cv2.putText(
            canvas,
            f"Frame {result.frame_idx} | {result.processing_ms:.1f} ms ({fps_est:.0f} FPS) | Features: {belt.active_feature_count}",
            (520, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 208, 220),
            1,
            cv2.LINE_AA,
        )

        logger.debug("Exiting PipelineVisualizer.render: done")
        return canvas
