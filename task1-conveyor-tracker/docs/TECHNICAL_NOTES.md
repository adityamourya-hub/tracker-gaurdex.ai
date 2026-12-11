# Technical Notes: Architecture & Engineering Decisions

## 1. Planar Homography & Perspective Compensation
CCTV cameras mounted at oblique angles introduce severe foreshortening along the conveyor length. `BeltCalibrator` solves a 3x3 planar homography `H` between four user-measured `(u, v)` image corners and physical `(X, Y)` belt-plane meters. Both object centroids (`pixel_to_world`) and optical-flow displacement vectors (`pixels_to_world_batch`) are projected into metric belt space before projecting onto the unit belt travel vector (`belt_direction_world`).

## 2. Primary YOLO11 + Zero-Weights Offline Fallback
In `detector.py`, `create_detector` checks `detector.backend`:
- When set to `"auto"`, it attempts to initialize `UltralyticsDetector` (YOLO11/YOLO12 `.pt` weights).
- If `ultralytics` or local weights are unavailable (e.g., offline environments or initial deployment before custom SKU fine-tuning), it logs a warning and falls back cleanly to `AdaptiveForegroundDetector`.
- `AdaptiveForegroundDetector` avoids traditional MOG2 stationary-object absorption by freezing belt-reference updates whenever `belt_stopped=True`, and separates touching parcels using Euclidean distance-transform seeds driving `cv2.watershed` while rejecting thin belt splice seams via width/height/aspect constraints.

## 3. Two-Stage ByteTrack & Multi-Zone Counting
- `ByteTrackTracker` maintains an 8-state constant-velocity Kalman filter `[cx, cy, w, h, vx, vy, vw, vh]` per object, matching high-confidence detections first and recovering low-confidence occluded detections in stage 2 via `scipy.optimize.linear_sum_assignment`.
- `MultiZoneCounter` tracks per-ID progression from pre-trigger (`x <= trigger_x_m`) across `trigger_x_m` into the exit band, requiring positive forward displacement and enforcing an aged `OrderedDict` of counted IDs plus cooldown frames.

## 4. Independent Belt Speed Estimation
Relying on object speeds to infer belt speed fails whenever the belt runs empty or items slip. `BeltSpeedEstimator` operates strictly on unoccluded belt texture:
1. Subtracts dilated detection boxes from the interior calibrated belt ROI (`belt_roi_world_m`).
2. Applies CLAHE contrast normalization to stabilize gradients across global brightness swings and moving shadows.
3. Computes **dense Farneback flow** at 0.5x resolution (fast CPU throughput, median + MAD variance).
4. Selects **grid-stratified Shi-Tomasi corners** across 3 longitudinal belt bands, tracks bi-directionally with pyramidal Lucas-Kanade (`fb_err < 1.5 px`), and applies `cv2.estimateAffinePartial2D(..., RANSAC)` to reject non-belt outliers.
5. Combines both estimates via inverse-variance Bayesian fusion, uses adaptive EMA smoothing (fast alpha during speed ramps, smooth alpha during steady state), and detects stops via dual criteria (metric speed `< 0.03 m/s` or median pixel displacement `< 0.18 px/frame` held for `belt_stop_hold_frames`).

## 5. Watchdog & Graceful Degradation
`ConveyorPipeline.process_frame` validates every incoming frame buffer and isolates stage failures so corrupted frames or transient detector exceptions increment `consecutive_errors` / `total_errors` without dropping cumulative count state. `serve_dashboard.py` implements stream reconnection retries for live USB/RTSP camera feeds.
