"""Camera intrinsic undistortion and planar homography belt calibration."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from conveyor_vision.config import CalibrationConfig
from conveyor_vision.logging_utils import get_logger

logger = get_logger(__name__)


class BeltCalibrator:
    """Projects between perspective image pixels and metric belt-plane coordinates.

    Computes a 3x3 planar homography mapping image pixels (u, v) onto the
    conveyor belt surface (X, Y) in meters, along with its inverse for rendering
    world-space zones and calibration overlays back into camera perspective.
    """

    def __init__(self, config: CalibrationConfig) -> None:
        """Initialize the calibrator from point correspondences and intrinsics.

        Validates that image and world correspondence arrays have equal length,
        solves for the planar homography matrix using OpenCV, and normalizes the
        world-space belt direction unit vector.

        Args:
            config: CalibrationConfig containing 4+ point pairs and belt vector.

        Raises:
            ValueError: If point counts mismatch or homography estimation fails.
        """
        logger.debug(
            "Entering BeltCalibrator.__init__: num_points=%d",
            len(config.image_points),
        )
        if len(config.image_points) != len(config.world_points_m) or len(config.image_points) < 4:
            logger.debug("Exiting BeltCalibrator.__init__ with ValueError: invalid correspondences")
            raise ValueError("Calibration requires >=4 matching image_points and world_points_m.")

        self.config = config
        img_pts = np.asarray(config.image_points, dtype=np.float64)
        world_pts = np.asarray(config.world_points_m, dtype=np.float64)

        self.homography_img_to_world, _ = cv2.findHomography(img_pts, world_pts, method=0)
        if self.homography_img_to_world is None:
            logger.debug("Exiting BeltCalibrator.__init__ with ValueError: findHomography failed")
            raise ValueError("Failed to compute planar homography from calibration points.")

        self.homography_world_to_img = np.linalg.inv(self.homography_img_to_world)

        direction = np.asarray(config.belt_direction_world, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            logger.debug("Exiting BeltCalibrator.__init__ with ValueError: zero belt direction")
            raise ValueError("belt_direction_world must be non-zero.")
        self.belt_unit_vec = direction / norm

        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        if config.camera_matrix is not None and config.dist_coeffs is not None:
            self.camera_matrix = np.asarray(config.camera_matrix, dtype=np.float64)
            self.dist_coeffs = np.asarray(config.dist_coeffs, dtype=np.float64)

        logger.debug("Exiting BeltCalibrator.__init__: homography initialized")

    def undistort_frame(self, frame: np.ndarray) -> np.ndarray:
        """Undistort a BGR frame if camera intrinsics and distortion are configured.

        Returns the input frame unmodified when intrinsic matrices are omitted so
        the pipeline runs with zero overhead on rectified or synthetic feeds.

        Args:
            frame: Input BGR image array of shape (H, W, 3).

        Returns:
            Undistorted BGR image array of identical dimensions.
        """
        logger.debug("Entering undistort_frame: shape=%s", frame.shape)
        if self.camera_matrix is None or self.dist_coeffs is None:
            logger.debug("Exiting undistort_frame: skipped (no intrinsics)")
            return frame
        rectified = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
        logger.debug("Exiting undistort_frame: rectified shape=%s", rectified.shape)
        return rectified

    def pixel_to_world(self, point_px: Tuple[float, float]) -> Tuple[float, float]:
        """Map a single image pixel coordinate (u, v) to belt-plane meters (X, Y).

        Applies projective transformation using the calibrated homography matrix
        and performs homogeneous normalization.

        Args:
            point_px: Image pixel tuple (u, v).

        Returns:
            Metric belt-plane coordinates (X, Y) in meters.
        """
        logger.debug("Entering pixel_to_world: point_px=%s", point_px)
        vec = np.array([point_px[0], point_px[1], 1.0], dtype=np.float64)
        mapped = self.homography_img_to_world @ vec
        denom = float(mapped[2]) if abs(mapped[2]) > 1e-9 else 1e-9
        world_xy = (float(mapped[0] / denom), float(mapped[1] / denom))
        logger.debug("Exiting pixel_to_world: world_xy=%s", world_xy)
        return world_xy

    def pixels_to_world_batch(self, points_px: np.ndarray) -> np.ndarray:
        """Vectorized projection of Nx2 pixel coordinates onto the belt plane.

        Uses ``cv2.perspectiveTransform`` for fast batch mapping of optical-flow
        and sparse-feature coordinates without Python per-point loop overhead.

        Args:
            points_px: Array of shape (N, 2) containing (u, v) pixel locations.

        Returns:
            Float64 array of shape (N, 2) containing (X, Y) coordinates in meters.
        """
        logger.debug("Entering pixels_to_world_batch: count=%d", len(points_px))
        if len(points_px) == 0:
            empty = np.empty((0, 2), dtype=np.float64)
            logger.debug("Exiting pixels_to_world_batch: empty input")
            return empty
        pts = np.asarray(points_px, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.homography_img_to_world)
        result = transformed.reshape(-1, 2)
        logger.debug("Exiting pixels_to_world_batch: mapped count=%d", len(result))
        return result

    def world_to_pixel(self, world_xy: Tuple[float, float]) -> Tuple[float, float]:
        """Project a metric belt-plane coordinate (X, Y) into image pixels (u, v).

        Uses the inverse planar homography so geometric counting zones and metric
        grids align accurately with tilted camera perspective.

        Args:
            world_xy: Metric belt-plane coordinate (X, Y) in meters.

        Returns:
            Image pixel coordinate (u, v).
        """
        logger.debug("Entering world_to_pixel: world_xy=%s", world_xy)
        vec = np.array([world_xy[0], world_xy[1], 1.0], dtype=np.float64)
        mapped = self.homography_world_to_img @ vec
        denom = float(mapped[2]) if abs(mapped[2]) > 1e-9 else 1e-9
        px = (float(mapped[0] / denom), float(mapped[1] / denom))
        logger.debug("Exiting world_to_pixel: px=%s", px)
        return px

    def project_displacement_along_belt(
        self,
        world_p0: Tuple[float, float],
        world_p1: Tuple[float, float],
    ) -> float:
        """Project a metric 2D displacement vector onto the belt travel direction.

        Computes the signed dot product of (p1 - p0) with the calibrated unit
        belt vector so lateral wobble or perspective skew does not inflate speed.

        Args:
            world_p0: Starting world coordinate (X0, Y0) in meters.
            world_p1: Ending world coordinate (X1, Y1) in meters.

        Returns:
            Signed displacement along the belt axis in meters.
        """
        logger.debug("Entering project_displacement_along_belt: p0=%s p1=%s", world_p0, world_p1)
        delta = np.array([world_p1[0] - world_p0[0], world_p1[1] - world_p0[1]], dtype=np.float64)
        projected = float(np.dot(delta, self.belt_unit_vec))
        logger.debug("Exiting project_displacement_along_belt: projected=%.5f", projected)
        return projected

    def create_world_roi_mask(
        self,
        frame_shape: Tuple[int, int],
        roi_world_m: Sequence[float],
    ) -> np.ndarray:
        """Rasterize a metric belt ROI rectangle into a binary image mask.

        Projects the four corners of [x_min, y_min, x_max, y_max] in meters onto
        the perspective image and fills the resulting polygon with 255.

        Args:
            frame_shape: Image height and width tuple (H, W).
            roi_world_m: Four-element bounds [x_min, y_min, x_max, y_max] in meters.

        Returns:
            Uint8 binary mask of shape (H, W) with values in {0, 255}.
        """
        logger.debug("Entering create_world_roi_mask: shape=%s roi=%s", frame_shape, roi_world_m)
        x_min, y_min, x_max, y_max = roi_world_m
        corners_world = [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max),
        ]
        corners_px = np.array([self.world_to_pixel(pt) for pt in corners_world], dtype=np.int32)
        mask = np.zeros((frame_shape[0], frame_shape[1]), dtype=np.uint8)
        cv2.fillPoly(mask, [corners_px], 255)
        logger.debug("Exiting create_world_roi_mask: nonzero=%d", int(np.count_nonzero(mask)))
        return mask
