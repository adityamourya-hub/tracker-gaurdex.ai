"""Pluggable object detection backends for conveyor parcel monitoring.

Prioritizes Ultralytics YOLO11/YOLO12 models when installed and configured
with local weights, while automatically falling back to an offline
AdaptiveForegroundDetector (CIELAB belt model + watershed splitting) so
the full system runs end-to-end with zero external pretrained weights.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from conveyor_vision.config import DetectorConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import Detection

logger = get_logger(__name__)

# Distance-map peak search runs at most at this blob half-width (px); larger
# blobs are downscaled first so the dilation kernel stays small.
_PEAK_MAX_DIST_PX = 80.0


class BaseDetector(ABC):
    """Abstract base interface implemented by all object detection backends."""

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        belt_stopped: bool = False,
    ) -> List[Detection]:
        """Run object detection on a single BGR video frame.

        Implementations must return filtered bounding boxes in pixel coordinates
        along with confidence scores and class metadata, optionally restricting
        detections to a binary belt region-of-interest mask.

        Args:
            frame: Input BGR image array of shape (H, W, 3).
            roi_mask: Optional uint8 binary mask (H, W) restricting search area.
            belt_stopped: Flag indicating whether the conveyor is currently halted.

        Returns:
            List of ``Detection`` instances sorted by descending confidence.
        """


def _apply_nms(detections: List[Detection], iou_threshold: float) -> List[Detection]:
    """Apply class-agnostic Non-Maximum Suppression to candidate detections.

    Uses OpenCV's ``dnn.NMSBoxes`` over bounding boxes and confidence scores to
    eliminate duplicate overlapping proposals while retaining the strongest box.

    Args:
        detections: Candidate ``Detection`` list before suppression.
        iou_threshold: Maximum allowed IoU overlap before suppressing lower boxes.

    Returns:
        Deduplicated list of ``Detection`` objects sorted by descending confidence.
    """
    logger.debug("Entering _apply_nms: num_candidates=%d iou_thresh=%.2f", len(detections), iou_threshold)
    if not detections:
        logger.debug("Exiting _apply_nms: empty detections")
        return []

    boxes_xywh = []
    scores = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        boxes_xywh.append([float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))])
        scores.append(float(det.confidence))

    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes_xywh,
        scores=scores,
        score_threshold=0.0,
        nms_threshold=float(iou_threshold),
    )
    if len(indices) == 0:
        logger.debug("Exiting _apply_nms: no surviving indices")
        return []

    flat_indices = [int(i) for i in np.asarray(indices).reshape(-1)]
    kept = [detections[i] for i in flat_indices]
    kept.sort(key=lambda d: d.confidence, reverse=True)
    logger.debug("Exiting _apply_nms: kept=%d", len(kept))
    return kept


class AdaptiveForegroundDetector(BaseDetector):
    """Illumination-robust foreground detector with watershed splitting.

    Models the conveyor belt surface in CIELAB space and adapts online only when
    the belt is moving and outside detected foreground regions, preventing
    stationary parcels from fading into the background during belt stops.
    Touching objects are separated via distance-transform peak detection and
    watershed segmentation, while thin belt splice seams are filtered out by
    geometric dimension and aspect-ratio bounds.
    """

    def __init__(self, config: DetectorConfig) -> None:
        """Initialize the adaptive LAB foreground and watershed detector.

        Configures morphological kernels, area and aspect bounds, background
        adaptation parameters, and initializes running belt statistics.

        Args:
            config: DetectorConfig specifying area bounds and watershed ratios.
        """
        logger.debug("Entering AdaptiveForegroundDetector.__init__: backend=%s", config.backend)
        self.config = config
        k = max(3, int(config.morph_kernel_size) | 1)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k + 2, k + 2))
        self.belt_lab_ref: Optional[np.ndarray] = None
        self.belt_l_median: float = 55.0
        self.belt_ab_median: np.ndarray = np.array([128.0, 128.0], dtype=np.float32)
        logger.debug("Exiting AdaptiveForegroundDetector.__init__: kernel=%d", k)

    def _estimate_belt_reference(
        self,
        lab_frame: np.ndarray,
        roi_mask: Optional[np.ndarray],
        fg_hint: Optional[np.ndarray],
        belt_stopped: bool,
    ) -> None:
        """Update the online CIELAB belt surface reference from visible belt pixels.

        Computes robust median L, a, b statistics over ROI pixels not covered by
        prior foreground masks, freezing adaptation when the belt is stopped so
        stationary parcels are never absorbed into the belt model.

        Args:
            lab_frame: Input image converted to float32 CIELAB space (H, W, 3).
            roi_mask: Optional binary mask (H, W) isolating the conveyor belt.
            fg_hint: Optional prior foreground binary mask to exclude parcels.
            belt_stopped: If True, skips reference updates to preserve static boxes.

        Returns:
            None. Updates internal reference attributes in-place.
        """
        logger.debug("Entering _estimate_belt_reference: belt_stopped=%s", belt_stopped)
        if self.belt_lab_ref is not None and belt_stopped:
            logger.debug("Exiting _estimate_belt_reference: frozen while belt stopped")
            return

        valid_mask = np.ones(lab_frame.shape[:2], dtype=bool)
        if roi_mask is not None:
            valid_mask &= roi_mask > 0
        if fg_hint is not None and self.belt_lab_ref is not None:
            valid_mask &= fg_hint == 0

        if np.count_nonzero(valid_mask) < 500:
            logger.debug("Exiting _estimate_belt_reference: insufficient background pixels")
            return

        sampled = lab_frame[valid_mask]
        if len(sampled) > 8000:
            step = max(1, len(sampled) // 8000)
            sampled = sampled[::step]

        l_est = float(np.percentile(sampled[:, 0], 35.0))
        ab_est = np.median(sampled[:, 1:3], axis=0).astype(np.float32)

        if self.belt_lab_ref is None:
            self.belt_l_median = l_est
            self.belt_ab_median = ab_est
            self.belt_lab_ref = np.array([l_est, ab_est[0], ab_est[1]], dtype=np.float32)
        else:
            alpha = 0.08
            self.belt_l_median = (1.0 - alpha) * self.belt_l_median + alpha * l_est
            self.belt_ab_median = (1.0 - alpha) * self.belt_ab_median + alpha * ab_est
            self.belt_lab_ref = np.array(
                [self.belt_l_median, self.belt_ab_median[0], self.belt_ab_median[1]],
                dtype=np.float32,
            )
        logger.debug("Exiting _estimate_belt_reference: ref=%s", self.belt_lab_ref.tolist())

    def _split_touching_component(
        self,
        comp_mask: np.ndarray,
        roi_crop_bgr: np.ndarray,
        offset_xy: Tuple[int, int],
    ) -> List[Tuple[Tuple[float, float, float, float], float]]:
        """Split a foreground connected component into individual parcel boxes.

        Uses Euclidean distance transform peaks combined with gradient-guided
        watershed segmentation when multiple well-separated peaks indicate
        touching or adjacent parcels within one merged binary blob.

        Args:
            comp_mask: Binary uint8 mask (h, w) of a single connected component.
            roi_crop_bgr: Cropped BGR image matching ``comp_mask`` dimensions.
            offset_xy: Top-left (x, y) origin of the crop in full-frame pixels.

        Returns:
            List of ``((x1, y1, x2, y2), confidence)`` tuples in full-frame pixels.
        """
        logger.debug(
            "Entering _split_touching_component: crop_shape=%s offset=%s",
            comp_mask.shape,
            offset_xy,
        )
        ox, oy = offset_xy
        dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
        max_dist = float(np.max(dist))
        if max_dist <= 1.0:
            logger.debug("Exiting _split_touching_component: degenerate distance map")
            return []

        # Peak finding dilates the distance map with a kernel about as wide as the
        # blob itself, which is O(area * kernel) and takes seconds per frame for the
        # large parcels seen in real footage. Above ``_PEAK_MAX_DIST_PX`` the peaks
        # are found on a proportionally downscaled mask instead; the result is the
        # same up to rounding because every threshold here scales with max_dist.
        peak_dist = dist
        peak_scale = 1.0
        if max_dist > _PEAK_MAX_DIST_PX:
            peak_scale = _PEAK_MAX_DIST_PX / max_dist
            small_w = max(1, int(round(comp_mask.shape[1] * peak_scale)))
            small_h = max(1, int(round(comp_mask.shape[0] * peak_scale)))
            small_mask = cv2.resize(comp_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            peak_dist = cv2.distanceTransform(small_mask, cv2.DIST_L2, 5)
        peak_max = float(np.max(peak_dist))
        peak_kernel_size = max(19, int(round(peak_max * 1.05)) | 1)
        peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_kernel_size, peak_kernel_size))
        local_max = (peak_dist == cv2.dilate(peak_dist, peak_kernel)) & (
            peak_dist >= max(10.0 * peak_scale, self.config.watershed_dist_ratio * peak_max)
        )
        num_seeds, seed_labels = cv2.connectedComponents(local_max.astype(np.uint8))
        num_peaks = num_seeds - 1
        if peak_scale < 1.0 and num_peaks > 1:
            seed_labels = cv2.resize(
                seed_labels.astype(np.uint16),
                (comp_mask.shape[1], comp_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)

        if num_peaks <= 1:
            ys, xs = np.where(comp_mask > 0)
            if len(xs) == 0:
                logger.debug("Exiting _split_touching_component: empty component")
                return []
            x1, y1 = float(np.min(xs) + ox), float(np.min(ys) + oy)
            x2, y2 = float(np.max(xs) + ox + 1), float(np.max(ys) + oy + 1)
            fill_ratio = float(len(xs)) / max(1.0, (x2 - x1) * (y2 - y1))
            conf = min(0.96, max(0.58, 0.55 + 0.42 * fill_ratio))
            logger.debug("Exiting _split_touching_component: single box=%s", (x1, y1, x2, y2))
            return [((x1, y1, x2, y2), conf)]

        sure_bg = cv2.dilate(comp_mask, self.open_kernel, iterations=1)
        markers = np.zeros(comp_mask.shape, dtype=np.int32)
        markers[sure_bg == 0] = 1
        seed_dilated = cv2.dilate(seed_labels.astype(np.uint8), np.ones((5, 5), np.uint8))
        markers[seed_dilated > 0] = seed_dilated[seed_dilated > 0].astype(np.int32) + 1

        gray_crop = cv2.cvtColor(roi_crop_bgr, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray_crop, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_crop, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        grad_norm = np.clip(grad_mag / max(1.0, float(np.max(grad_mag))) * 255.0, 0, 255).astype(np.uint8)
        ws_input = cv2.cvtColor(grad_norm, cv2.COLOR_GRAY2BGR)

        cv2.watershed(ws_input, markers)

        split_results: List[Tuple[Tuple[float, float, float, float], float]] = []
        for label_id in range(2, num_peaks + 2):
            region = (markers == label_id) & (comp_mask > 0)
            area = int(np.count_nonzero(region))
            if area < self.config.min_area_px or area > self.config.max_area_px:
                continue
            ys, xs = np.where(region)
            x1, y1 = float(np.min(xs) + ox), float(np.min(ys) + oy)
            x2, y2 = float(np.max(xs) + ox + 1), float(np.max(ys) + oy + 1)
            fill_ratio = float(area) / max(1.0, (x2 - x1) * (y2 - y1))
            conf = min(0.95, max(0.55, 0.50 + 0.42 * fill_ratio))
            split_results.append(((x1, y1, x2, y2), conf))

        logger.debug("Exiting _split_touching_component: split_count=%d", len(split_results))
        return split_results

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        belt_stopped: bool = False,
    ) -> List[Detection]:
        """Detect individual and touching parcels against the conveyor belt surface.

        Transforms the frame to CIELAB color space, computes illumination-resilient
        luminance and chromatic contrast relative to the belt reference, applies
        morphological filtering, splits touching parcels with watershed, and
        rejects thin belt splice slivers using width/height/aspect constraints.

        Args:
            frame: Input BGR frame of shape (H, W, 3).
            roi_mask: Optional binary mask (H, W) isolating the belt surface.
            belt_stopped: True when belt motion has halted.

        Returns:
            List of NMS-filtered ``Detection`` instances sorted by confidence.
        """
        logger.debug("Entering AdaptiveForegroundDetector.detect: shape=%s stopped=%s", frame.shape, belt_stopped)
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)

        self._estimate_belt_reference(lab, roi_mask, fg_hint=None, belt_stopped=belt_stopped)

        dl = lab[:, :, 0] - self.belt_l_median
        da = lab[:, :, 1] - float(self.belt_ab_median[0])
        db = lab[:, :, 2] - float(self.belt_ab_median[1])

        chroma_dist = np.sqrt(da * da + db * db)
        lum_pos = np.maximum(0.0, dl)
        score_map = 1.65 * chroma_dist + 0.85 * lum_pos
        if self.config.dark_margin_l > 0.0:
            # Much darker than the belt (e.g. black mailers on a grey belt). The
            # margin keeps ordinary shadows, which are only mildly darker, out.
            lum_neg = np.maximum(0.0, -dl - float(self.config.dark_margin_l))
            score_map = score_map + 0.85 * lum_neg

        fg_mask = (score_map > float(self.config.bg_var_threshold)).astype(np.uint8) * 255
        if roi_mask is not None:
            fg_mask = cv2.bitwise_and(fg_mask, roi_mask)

        self._estimate_belt_reference(lab, roi_mask, fg_hint=fg_mask, belt_stopped=belt_stopped)

        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.open_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.close_kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        candidates: List[Detection] = []
        class_name = self.config.class_names.get(0, "parcel")

        for comp_id in range(1, num_labels):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < self.config.min_area_px or area > self.config.max_area_px * 3:
                continue

            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            if w < self.config.min_width_px or h < self.config.min_height_px:
                continue

            comp_mask = ((labels[y : y + h, x : x + w] == comp_id).astype(np.uint8)) * 255
            crop_bgr = frame[y : y + h, x : x + w]
            splits = self._split_touching_component(comp_mask, crop_bgr, (x, y))

            for bbox, conf in splits:
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                if bw < self.config.min_width_px or bh < self.config.min_height_px:
                    continue
                aspect = max(bw / max(1.0, bh), bh / max(1.0, bw))
                if aspect > self.config.max_aspect_ratio:
                    continue
                box_area = bw * bh
                if box_area < self.config.min_area_px or box_area > self.config.max_area_px:
                    continue
                if conf < self.config.confidence_threshold:
                    continue
                candidates.append(
                    Detection(
                        bbox=bbox,
                        confidence=float(conf),
                        class_id=0,
                        class_name=class_name,
                    )
                )

        final_detections = _apply_nms(candidates, self.config.nms_iou_threshold)
        logger.debug("Exiting AdaptiveForegroundDetector.detect: count=%d", len(final_detections))
        return final_detections


class ONNXDetector(BaseDetector):
    """ONNX Runtime YOLO-compatible object detector backend for edge inference."""

    def __init__(self, config: DetectorConfig) -> None:
        """Load an exported YOLO-format ONNX model into an ONNX Runtime session.

        Verifies model file existence, queries expected input dimensions, and
        initializes CPU/available execution providers for low-latency inference.

        Args:
            config: DetectorConfig with ``model_path`` pointing to an ``.onnx`` file.

        Raises:
            ValueError: If ``model_path`` is missing.
            FileNotFoundError: If the specified ONNX file does not exist.
        """
        logger.debug("Entering ONNXDetector.__init__: model_path=%s", config.model_path)
        if not config.model_path:
            logger.debug("Exiting ONNXDetector.__init__ with ValueError: missing model_path")
            raise ValueError("ONNXDetector requires detector.model_path to be configured.")
        if not Path(config.model_path).exists():
            logger.debug("Exiting ONNXDetector.__init__ with FileNotFoundError: %s", config.model_path)
            raise FileNotFoundError(f"ONNX model weights not found: {config.model_path}")

        import onnxruntime as ort  # noqa: PLC0415

        self.config = config
        self.session = ort.InferenceSession(config.model_path, providers=["CPUExecutionProvider"])
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 640
        logger.debug("Exiting ONNXDetector.__init__: input=%dx%d", self.input_w, self.input_h)

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        belt_stopped: bool = False,
    ) -> List[Detection]:
        """Run YOLO-style ONNX inference on the frame with optional ROI filtering.

        Resizes and normalizes the image to NCHW float32 tensor, executes
        ONNX Runtime, parses [cx, cy, w, h, class_scores...] output rows, and
        applies confidence thresholding and NMS.

        Args:
            frame: Input BGR image array of shape (H, W, 3).
            roi_mask: Optional binary mask (H, W) to reject off-belt detections.
            belt_stopped: Unused by neural detector; accepted for interface parity.

        Returns:
            List of ``Detection`` instances sorted by descending confidence.
        """
        logger.debug("Entering ONNXDetector.detect: frame_shape=%s", frame.shape)
        img_h, img_w = frame.shape[:2]
        resized = cv2.resize(frame, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: tensor})[0]
        preds = np.squeeze(outputs)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scale_x = img_w / float(self.input_w)
        scale_y = img_h / float(self.input_h)
        candidates: List[Detection] = []

        for row in preds:
            if len(row) < 5:
                continue
            cx, cy, w, h = row[:4]
            class_scores = row[4:]
            cls_id = int(np.argmax(class_scores))
            conf = float(class_scores[cls_id])
            if conf < self.config.confidence_threshold:
                continue

            x1 = max(0.0, float((cx - 0.5 * w) * scale_x))
            y1 = max(0.0, float((cy - 0.5 * h) * scale_y))
            x2 = min(float(img_w - 1), float((cx + 0.5 * w) * scale_x))
            y2 = min(float(img_h - 1), float((cy + 0.5 * h) * scale_y))
            if roi_mask is not None:
                ux = int(min(img_w - 1, max(0, round(0.5 * (x1 + x2)))))
                vy = int(min(img_h - 1, max(0, round(0.5 * (y1 + y2)))))
                if roi_mask[vy, ux] == 0:
                    continue

            cls_name = self.config.class_names.get(cls_id, f"class_{cls_id}")
            candidates.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=cls_id, class_name=cls_name))

        kept = _apply_nms(candidates, self.config.nms_iou_threshold)
        logger.debug("Exiting ONNXDetector.detect: count=%d", len(kept))
        return kept


class UltralyticsDetector(BaseDetector):
    """Primary Ultralytics YOLO11/YOLO12 detector backend for production CCTV feeds."""

    def __init__(self, config: DetectorConfig) -> None:
        """Instantiate an Ultralytics YOLO11/YOLO12 detector from configured weights.

        Verifies local availability of the weights file before lazily importing
        ``ultralytics.YOLO`` so offline environments fall back cleanly without
        blocking on network weight downloads.

        Args:
            config: DetectorConfig containing ``model_path`` and thresholds.

        Raises:
            ImportError: If the ``ultralytics`` package is not installed.
            ValueError: If ``model_path`` is omitted.
            FileNotFoundError: If local weights file does not exist on disk.
        """
        logger.debug("Entering UltralyticsDetector.__init__: model_path=%s", config.model_path)
        if not config.model_path:
            logger.debug("Exiting UltralyticsDetector.__init__ with ValueError: missing model_path")
            raise ValueError("UltralyticsDetector requires detector.model_path.")
        if not Path(config.model_path).exists():
            logger.debug("Exiting UltralyticsDetector.__init__ with FileNotFoundError: %s", config.model_path)
            raise FileNotFoundError(f"YOLO weights file not found locally: {config.model_path}")
        from ultralytics import YOLO  # type: ignore  # noqa: PLC0415

        self.config = config
        self.model = YOLO(config.model_path)
        logger.debug("Exiting UltralyticsDetector.__init__: model loaded")

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        belt_stopped: bool = False,
    ) -> List[Detection]:
        """Execute Ultralytics YOLO prediction and convert results to Detections.

        Filters predicted boxes by configured confidence, area limits, and the
        optional binary conveyor ROI mask.

        Args:
            frame: Input BGR frame of shape (H, W, 3).
            roi_mask: Optional binary mask (H, W) restricting active belt region.
            belt_stopped: Unused by neural detector; included for interface parity.

        Returns:
            List of ``Detection`` instances sorted by descending confidence.
        """
        logger.debug("Entering UltralyticsDetector.detect: shape=%s", frame.shape)
        results = self.model.predict(
            source=frame,
            conf=self.config.confidence_threshold,
            iou=self.config.nms_iou_threshold,
            verbose=False,
        )
        detections: List[Detection] = []
        img_h, img_w = frame.shape[:2]

        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().item())
                cls_id = int(box.cls[0].cpu().item())
                x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                if roi_mask is not None:
                    ux = int(min(img_w - 1, max(0, round(0.5 * (x1 + x2)))))
                    vy = int(min(img_h - 1, max(0, round(0.5 * (y1 + y2)))))
                    if roi_mask[vy, ux] == 0:
                        continue
                cls_name = self.config.class_names.get(cls_id, str(res.names.get(cls_id, f"class_{cls_id}")))
                detections.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf, class_id=cls_id, class_name=cls_name))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        logger.debug("Exiting UltralyticsDetector.detect: count=%d", len(detections))
        return detections


def create_detector(config: DetectorConfig) -> BaseDetector:
    """Factory creating the primary detector with automatic offline fallback.

    When ``backend == 'auto'``, tries ``UltralyticsDetector`` (YOLO11/YOLO12)
    first and gracefully falls back to ``AdaptiveForegroundDetector`` (or the
    configured ``fallback_backend``) if Ultralytics or local weights are absent.

    Args:
        config: Validated ``DetectorConfig`` instance.

    Returns:
        Concrete ``BaseDetector`` instance ready for frame inference.

    Raises:
        ValueError: If ``config.backend`` is unsupported.
    """
    logger.debug("Entering create_detector: backend=%s", config.backend)
    backend = config.backend.strip().lower()

    if backend == "auto":
        try:
            detector: BaseDetector = UltralyticsDetector(config)
            logger.info("Initialized primary Ultralytics YOLO detector: %s", config.model_path)
            logger.debug("Exiting create_detector: instantiated UltralyticsDetector")
            return detector
        except (ImportError, FileNotFoundError, ValueError, OSError) as exc:
            logger.warning(
                "Primary YOLO detector unavailable (%s); falling back to %s.",
                exc,
                config.fallback_backend,
            )
            backend = config.fallback_backend.strip().lower()

    if backend == "adaptive_watershed":
        detector = AdaptiveForegroundDetector(config)
    elif backend == "onnx":
        detector = ONNXDetector(config)
    elif backend == "ultralytics":
        detector = UltralyticsDetector(config)
    else:
        logger.debug("Exiting create_detector with ValueError: unknown backend=%s", backend)
        raise ValueError(f"Unsupported detector backend: {config.backend}")

    logger.debug("Exiting create_detector: instantiated=%s", type(detector).__name__)
    return detector
