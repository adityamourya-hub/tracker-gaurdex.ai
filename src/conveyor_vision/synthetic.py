"""Synthetic conveyor belt video and exact ground-truth generator.

Creates realistic perspective-warped conveyor footage featuring textured moving
belts, static side rails, variable belt speed (ramps, stops, restarts),
touching/closely-spaced parcels, lighting variations, shadows, and exact
per-frame ground truth for automated accuracy benchmarking.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from conveyor_vision.calibrator import BeltCalibrator
from conveyor_vision.config import CalibrationConfig
from conveyor_vision.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class SyntheticParcel:
    """Internal state of a simulated parcel traveling on the conveyor belt."""

    parcel_id: int
    x_m: float
    y_m: float
    width_m: float
    height_m: float
    color_bgr: Tuple[int, int, int]
    label_color_bgr: Tuple[int, int, int]
    relative_speed_offset_mps: float = 0.0
    counted: bool = False


def compute_belt_speed_profile(timestamp_s: float, duration_s: float) -> float:
    """Evaluate a realistic piecewise-continuous conveyor belt speed profile.

    Generates steady-state operation, smooth deceleration to a complete belt
    stop, stationary hold, rapid restart to high speed, slowdown with dense
    cargo, and final nominal running speed.

    Args:
        timestamp_s: Current simulation timestamp in seconds.
        duration_s: Total simulation duration in seconds.

    Returns:
        True instantaneous belt speed in meters per second (>= 0.0).
    """
    logger.debug(
        "Entering compute_belt_speed_profile: t=%.3f duration=%.3f",
        timestamp_s,
        duration_s,
    )
    t_norm = timestamp_s / max(duration_s, 1e-6)
    if t_norm < 0.18:
        speed = 0.85
    elif t_norm < 0.28:
        alpha = (t_norm - 0.18) / 0.10
        speed = 0.85 * (1.0 - alpha)
    elif t_norm < 0.42:
        speed = 0.0
    elif t_norm < 0.52:
        alpha = (t_norm - 0.42) / 0.10
        speed = 1.20 * alpha
    elif t_norm < 0.68:
        speed = 1.20
    elif t_norm < 0.76:
        alpha = (t_norm - 0.68) / 0.08
        speed = 1.20 - 0.65 * alpha
    else:
        speed = 0.55 + 0.35 * min(1.0, (t_norm - 0.76) / 0.12)

    result = max(0.0, float(speed))
    logger.debug("Exiting compute_belt_speed_profile: speed=%.4f", result)
    return result


def build_belt_texture_tile(tile_w: int, tile_h: int, seed: int = 42) -> np.ndarray:
    """Synthesize a seamless tileable conveyor belt surface texture in BGR.

    Combines dark rubber base tone, subtle fine grain noise, transverse
    chevron ribs, and high-contrast wear speckles so both dense optical flow
    and sparse corner tracking have rich, realistic surface features.

    Args:
        tile_w: Tile width in pixels along the belt travel direction.
        tile_h: Tile height in pixels across the belt width.
        seed: Random generator seed for deterministic texture synthesis.

    Returns:
        Uint8 BGR image array of shape (tile_h, tile_w, 3) that tiles cleanly
        horizontally without visible seam artifacts.
    """
    logger.debug("Entering build_belt_texture_tile: w=%d h=%d seed=%d", tile_w, tile_h, seed)
    rng = np.random.default_rng(seed)
    base = np.full((tile_h, tile_w, 3), (48, 50, 54), dtype=np.float32)

    # Fine rubber surface grain
    grain = rng.normal(0.0, 6.5, size=(tile_h, tile_w, 1)).astype(np.float32)
    base += grain

    # Repeating transverse belt ribs and subtle chevron ridges
    rib_spacing = 40
    for x in range(0, tile_w, rib_spacing):
        cv2.line(base, (x, 0), (x, tile_h - 1), (66.0, 68.0, 72.0), 2)
        cv2.line(base, (x + 3, 0), (x + 3, tile_h - 1), (36.0, 38.0, 42.0), 1)

    # Periodic subtle diagonal grip ribs
    for x in range(-tile_h, tile_w + tile_h, 80):
        cv2.line(base, (x, 0), (x + tile_h // 4, tile_h // 2), (58.0, 61.0, 65.0), 2)
        cv2.line(base, (x + tile_h // 4, tile_h // 2), (x, tile_h - 1), (58.0, 61.0, 65.0), 2)

    # High-contrast surface scuffs and marker flecks for sparse feature trackers
    for _ in range(260):
        cx = int(rng.integers(0, tile_w))
        cy = int(rng.integers(10, tile_h - 10))
        radius = int(rng.integers(2, 5))
        tone = float(rng.integers(85, 135))
        cv2.circle(base, (cx, cy), radius, (tone, tone + 2.0, tone + 4.0), -1)

    # Periodic splice marker band near one tile boundary
    cv2.rectangle(base, (tile_w // 2 - 4, 8), (tile_w // 2 + 4, tile_h - 8), (82.0, 84.0, 88.0), -1)

    tile = np.clip(base, 0, 255).astype(np.uint8)
    logger.debug("Exiting build_belt_texture_tile: shape=%s", tile.shape)
    return tile


def build_parcel_schedule(duration_s: float, seed: int = 101) -> List[Tuple[float, SyntheticParcel]]:
    """Create a deterministic spawn schedule including isolated and touching parcels.

    Schedules normal individual parcels, closely spaced touching pairs (0-3 cm
    separation), and empty belt gaps so counting, splitting, and independent
    belt-speed estimation are all exercised in one test sequence.

    Args:
        duration_s: Total simulation length in seconds.
        seed: Random seed controlling parcel sizes and colors.

    Returns:
        Sorted list of (spawn_time_s, SyntheticParcel) tuples.
    """
    logger.debug("Entering build_parcel_schedule: duration=%.2f seed=%d", duration_s, seed)
    rng = np.random.default_rng(seed)
    palette = [
        ((72, 132, 188), (225, 232, 240)),   # Kraft cardboard + white shipping label
        ((165, 110, 52), (240, 220, 140)),   # Blue industrial tote + yellow label
        ((85, 155, 115), (235, 240, 235)),   # Green bin + white barcode patch
        ((95, 145, 205), (245, 245, 245)),   # Tan carton + bright label
    ]

    schedule: List[Tuple[float, SyntheticParcel]] = []
    next_id = 1

    # Helper entries: (spawn_t, y_m, width_m, height_m, speed_delta)
    events = [
        (0.4, 0.34, 0.28, 0.22, 0.00),
        (1.3, 0.62, 0.30, 0.24, 0.02),
        # Touching pair 1 (adjacent along X with ~1cm gap)
        (2.3, 0.45, 0.26, 0.22, 0.00),
        (2.63, 0.48, 0.26, 0.22, 0.00),
        # Parcel entering right before belt stop
        (3.8, 0.50, 0.30, 0.24, 0.00),
        # After restart: fast isolated + side-by-side touching pair
        (7.4, 0.32, 0.28, 0.22, -0.02),
        (8.2, 0.64, 0.29, 0.23, 0.01),
        (9.3, 0.36, 0.25, 0.21, 0.00),
        (9.35, 0.60, 0.25, 0.21, 0.00),
        # Touching cluster of 3 during slowdown + lighting variation
        (10.8, 0.48, 0.24, 0.22, 0.00),
        (11.06, 0.50, 0.24, 0.22, 0.00),
        (11.32, 0.47, 0.24, 0.22, 0.00),
        # Final single parcels under varied lighting
        (12.8, 0.42, 0.30, 0.24, 0.00),
        (13.9, 0.58, 0.28, 0.22, 0.00),
    ]

    for spawn_t, y_m, w_m, h_m, dv in events:
        if spawn_t >= duration_s - 0.8:
            continue
        col, lbl = palette[int(rng.integers(0, len(palette)))]
        parcel = SyntheticParcel(
            parcel_id=next_id,
            x_m=-0.20,
            y_m=y_m,
            width_m=w_m,
            height_m=h_m,
            color_bgr=col,
            label_color_bgr=lbl,
            relative_speed_offset_mps=dv,
        )
        schedule.append((spawn_t, parcel))
        next_id += 1

    logger.debug("Exiting build_parcel_schedule: count=%d", len(schedule))
    return schedule


def _draw_parcel_on_canvas(
    canvas: np.ndarray,
    parcel: SyntheticParcel,
    px_per_m: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Render a shaded parcel with drop shadow and shipping label onto belt canvas.

    Draws the parcel rectangle in top-down metric belt coordinates before
    perspective warping, returning its belt-canvas bounding box if visible.

    Args:
        canvas: Top-down belt BGR image array modified in-place.
        parcel: SyntheticParcel describing pose, dimensions, and colors.
        px_per_m: Metric scale in pixels per meter on the top-down canvas.

    Returns:
        Top-down canvas bounding box (x1, y1, x2, y2) or None if off-canvas.
    """
    logger.debug("Entering _draw_parcel_on_canvas: parcel_id=%d x_m=%.3f", parcel.parcel_id, parcel.x_m)
    ch, cw = canvas.shape[:2]
    cx = parcel.x_m * px_per_m
    cy = parcel.y_m * px_per_m
    hw = 0.5 * parcel.width_m * px_per_m
    hh = 0.5 * parcel.height_m * px_per_m

    x1 = int(round(cx - hw))
    y1 = int(round(cy - hh))
    x2 = int(round(cx + hw))
    y2 = int(round(cy + hh))

    if x2 < 0 or x1 >= cw or y2 < 0 or y1 >= ch:
        logger.debug("Exiting _draw_parcel_on_canvas: off-canvas parcel_id=%d", parcel.parcel_id)
        return None

    # Soft cast shadow slightly shifted down-right
    sx1 = max(0, x1 + 6)
    sy1 = max(0, y1 + 8)
    sx2 = min(cw - 1, x2 + 8)
    sy2 = min(ch - 1, y2 + 10)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1:sy2, sx1:sx2] = (canvas[sy1:sy2, sx1:sx2].astype(np.float32) * 0.55).astype(np.uint8)

    bx1 = max(0, x1)
    by1 = max(0, y1)
    bx2 = min(cw - 1, x2)
    by2 = min(ch - 1, y2)
    if bx2 <= bx1 or by2 <= by1:
        logger.debug("Exiting _draw_parcel_on_canvas: clipped parcel_id=%d", parcel.parcel_id)
        return None

    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), parcel.color_bgr, -1)
    # Crisp dark bevel border aids realistic edge separation
    border_col = tuple(max(0, int(c * 0.58)) for c in parcel.color_bgr)
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), border_col, 3)

    # Inner shipping label + tape strip
    pad_x = max(6, int(0.18 * (x2 - x1)))
    pad_y = max(6, int(0.22 * (y2 - y1)))
    lx1 = max(0, x1 + pad_x)
    ly1 = max(0, y1 + pad_y)
    lx2 = min(cw - 1, x1 + pad_x + max(18, int(0.36 * (x2 - x1))))
    ly2 = min(ch - 1, y1 + pad_y + max(12, int(0.28 * (y2 - y1))))
    if lx2 > lx1 + 4 and ly2 > ly1 + 4:
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), parcel.label_color_bgr, -1)

    # Center packing tape line
    tape_y = int(round(cy))
    if 0 <= tape_y < ch:
        tape_col = tuple(min(255, int(c * 1.15)) for c in parcel.color_bgr)
        cv2.line(canvas, (bx1, tape_y), (bx2, tape_y), tape_col, 3)

    bbox = (float(x1), float(y1), float(x2), float(y2))
    logger.debug("Exiting _draw_parcel_on_canvas: bbox=%s", bbox)
    return bbox


def generate_synthetic_conveyor_video(
    output_video_path: str | Path,
    output_gt_path: str | Path,
    calibration_cfg: CalibrationConfig,
    duration_s: float = 16.0,
    fps: float = 30.0,
    frame_size: Tuple[int, int] = (1280, 720),
    trigger_x_m: float = 1.60,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a synthetic perspective conveyor video and exact ground-truth JSON.

    Simulates a 3.2m x 1.0m industrial conveyor belt viewed from an oblique
    overhead camera, including repeating belt texture, static side guide rails,
    belt stops/restarts, touching parcels, gradual illumination shifts, and
    sensor noise.

    Args:
        output_video_path: Destination path for the generated MP4 video.
        output_gt_path: Destination path for the per-frame ground-truth JSON.
        calibration_cfg: Calibration correspondences matching the camera view.
        duration_s: Simulation duration in seconds.
        fps: Video frame rate in frames per second.
        frame_size: Output video resolution (width, height) in pixels.
        trigger_x_m: World X coordinate (meters) defining ground-truth count line.
        seed: Random seed for reproducible rendering.

    Returns:
        Summary dictionary containing video metadata and ground-truth totals.
    """
    logger.debug(
        "Entering generate_synthetic_conveyor_video: video=%s gt=%s duration=%.2f fps=%.1f",
        output_video_path,
        output_gt_path,
        duration_s,
        fps,
    )
    video_path = Path(output_video_path)
    gt_path = Path(output_gt_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.parent.mkdir(parents=True, exist_ok=True)

    calibrator = BeltCalibrator(calibration_cfg)
    out_w, out_h = frame_size
    belt_len_m = 3.2
    belt_width_m = 1.0
    px_per_m = 500.0
    canvas_w = int(round(belt_len_m * px_per_m))
    canvas_h = int(round(belt_width_m * px_per_m))

    # Map top-down belt canvas coordinates (px) -> perspective image pixels via homography
    canvas_to_world = np.array(
        [
            [1.0 / px_per_m, 0.0, 0.0],
            [0.0, 1.0 / px_per_m, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    canvas_to_img = calibrator.homography_world_to_img @ canvas_to_world

    tile_w = 800
    belt_tile = build_belt_texture_tile(tile_w=tile_w, tile_h=canvas_h, seed=seed)
    schedule = build_parcel_schedule(duration_s=duration_s, seed=seed + 59)

    # Precompute static industrial floor + side guide rails background
    bg_frame = np.full((out_h, out_w, 3), (30, 32, 36), dtype=np.uint8)
    belt_poly = np.array(calibration_cfg.image_points, dtype=np.int32)
    rail_poly = belt_poly.copy()
    rail_poly[0][1] -= 18
    rail_poly[1][1] -= 18
    rail_poly[2][1] += 22
    rail_poly[3][1] += 22
    cv2.fillPoly(bg_frame, [rail_poly], (92, 96, 102))
    cv2.polylines(bg_frame, [rail_poly], isClosed=True, color=(135, 140, 148), thickness=3)

    belt_mask_full = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.fillPoly(belt_mask_full, [belt_poly], 255)
    belt_mask_bool = belt_mask_full > 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        logger.debug("Exiting generate_synthetic_conveyor_video with RuntimeError: VideoWriter failed")
        raise RuntimeError(f"Unable to open VideoWriter for {video_path}")

    rng = np.random.default_rng(seed + 7)
    total_frames = int(round(duration_s * fps))
    dt = 1.0 / fps
    belt_offset_px = 0.0
    active_parcels: List[SyntheticParcel] = []
    schedule_idx = 0
    cumulative_count = 0
    frame_records: List[Dict[str, object]] = []

    try:
        for frame_idx in range(total_frames):
            timestamp_s = frame_idx * dt
            belt_speed_mps = compute_belt_speed_profile(timestamp_s, duration_s)

            # Advance belt texture offset
            belt_offset_px = (belt_offset_px + belt_speed_mps * px_per_m * dt) % tile_w

            # Spawn newly scheduled parcels
            while schedule_idx < len(schedule) and schedule[schedule_idx][0] <= timestamp_s:
                active_parcels.append(schedule[schedule_idx][1])
                schedule_idx += 1

            # Build scrolled belt canvas from seamless tile
            offset_int = int(round(belt_offset_px)) % tile_w
            scrolled = np.concatenate(
                [belt_tile[:, tile_w - offset_int :], belt_tile[:, : tile_w - offset_int]],
                axis=1,
            )
            repeats = (canvas_w // tile_w) + 2
            tiled = np.tile(scrolled, (1, repeats, 1))[:, :canvas_w, :].copy()

            # Advance and render active parcels
            visible_objects = []
            remaining_parcels: List[SyntheticParcel] = []
            for parcel in active_parcels:
                obj_speed = max(0.0, belt_speed_mps + parcel.relative_speed_offset_mps) if belt_speed_mps > 0.0 else 0.0
                prev_x = parcel.x_m
                parcel.x_m += obj_speed * dt

                if not parcel.counted and prev_x < trigger_x_m <= parcel.x_m:
                    parcel.counted = True
                    cumulative_count += 1

                if parcel.x_m <= belt_len_m + 0.35:
                    remaining_parcels.append(parcel)

                canvas_bbox = _draw_parcel_on_canvas(tiled, parcel, px_per_m)
                if canvas_bbox is not None and 0.0 <= parcel.x_m <= belt_len_m:
                    cx1, cy1, cx2, cy2 = canvas_bbox
                    corners_canvas = np.array(
                        [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]],
                        dtype=np.float64,
                    ).reshape(-1, 1, 2)
                    corners_img = cv2.perspectiveTransform(corners_canvas, canvas_to_img).reshape(-1, 2)
                    ix1 = float(np.min(corners_img[:, 0]))
                    iy1 = float(np.min(corners_img[:, 1]))
                    ix2 = float(np.max(corners_img[:, 0]))
                    iy2 = float(np.max(corners_img[:, 1]))
                    visible_objects.append(
                        {
                            "parcel_id": parcel.parcel_id,
                            "center_world_m": [round(parcel.x_m, 4), round(parcel.y_m, 4)],
                            "speed_mps": round(obj_speed, 4),
                            "bbox_px": [round(ix1, 1), round(iy1, 1), round(ix2, 1), round(iy2, 1)],
                        }
                    )

            active_parcels = remaining_parcels

            # Perspective warp belt canvas into camera frame
            warped_belt = cv2.warpPerspective(tiled, canvas_to_img, (out_w, out_h), flags=cv2.INTER_LINEAR)
            frame = bg_frame.copy()
            frame[belt_mask_bool] = warped_belt[belt_mask_bool]

            # Add subtle global illumination variation + moving shadow band in second half
            illum_gain = 1.0 + 0.14 * np.sin(2.0 * np.pi * (timestamp_s / max(duration_s, 1.0)))
            frame_f = frame.astype(np.float32) * illum_gain
            if timestamp_s > 0.65 * duration_s:
                shadow_center = int(((timestamp_s - 0.65 * duration_s) * 140.0) % out_w)
                x_grid = np.arange(out_w, dtype=np.float32)[None, :]
                shadow_dip = 1.0 - 0.22 * np.exp(-0.5 * ((x_grid - shadow_center) / 65.0) ** 2)
                frame_f *= shadow_dip[:, :, None]

            noise = rng.normal(0.0, 2.0, size=frame_f.shape).astype(np.float32)
            frame_u8 = np.clip(frame_f + noise, 0, 255).astype(np.uint8)
            writer.write(frame_u8)

            frame_records.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_s": round(timestamp_s, 4),
                    "belt_speed_mps": round(belt_speed_mps, 4),
                    "is_stopped": belt_speed_mps <= 0.01,
                    "cumulative_count": cumulative_count,
                    "objects": visible_objects,
                }
            )
    finally:
        writer.release()

    gt_payload = {
        "metadata": {
            "video_path": str(video_path),
            "fps": fps,
            "duration_s": duration_s,
            "total_frames": total_frames,
            "frame_size": [out_w, out_h],
            "trigger_x_m": trigger_x_m,
            "total_spawned_parcels": len(schedule),
            "final_cumulative_count": cumulative_count,
        },
        "frames": frame_records,
    }
    with gt_path.open("w", encoding="utf-8") as handle:
        json.dump(gt_payload, handle, indent=2)

    summary = dict(gt_payload["metadata"])
    logger.debug("Exiting generate_synthetic_conveyor_video: summary=%s", summary)
    return summary
