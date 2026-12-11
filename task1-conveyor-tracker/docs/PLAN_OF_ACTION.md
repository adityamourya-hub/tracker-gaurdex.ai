# Plan of Action: Real-Time Conveyor Vision System

## Objective
Deliver a real-time CCTV computer vision pipeline producing three continuous operational metrics—**cumulative object count**, **per-object speed (m/s)**, and **independent belt surface speed (m/s)**—while remaining resilient to touching objects, uneven spacing, belt stops/restarts, oblique camera perspective, and shifting illumination.

---

## Execution Plan

### 1. Camera Calibration & Coordinate Normalization
- Define 4 corresponding points mapping image pixels `(u, v)` to metric belt-plane coordinates `(X, Y)` in meters via planar homography (`BeltCalibrator`), plus optional camera intrinsic undistortion.
- Define the calibrated belt travel unit vector and interior belt-surface ROI to isolate belt motion from static floor and side rails.

### 2. Object Detection & Touching-Object Separation
- Configure **Ultralytics YOLO11/YOLO12** (`backend: auto`) as the primary production detector for custom industrial SKUs and cluttered scenes.
- Provide an automatic zero-weights offline fallback (`AdaptiveForegroundDetector`) modeling the belt in CIELAB space, freezing background adaptation during belt stops (preventing stationary parcel absorption), and splitting touching objects with distance-transform peak detection + watershed segmentation.

### 3. Multi-Object Tracking & Directional Counting
- Run a two-stage **ByteTrack-style** Kalman + Hungarian IoU tracker (`ByteTrackTracker`) to preserve persistent IDs across partial occlusions and confidence dips.
- Count confirmed tracks with a **multi-zone directional gate** (`entry -> trigger -> exit`) in calibrated belt meters, preventing double-counting from boundary jitter or reverse belt motion.

### 4. Dual Speed Estimation (Object vs. Belt Surface)
- **Per-object speed** (`ObjectSpeedEstimator`): Project track history onto the belt travel vector, filter single-frame centroid jitter via MAD outlier rejection and linear-slope/EMA smoothing, hold steady speeds across FOV entry/exit edges, and freeze to `0.0 m/s` when the belt stops.
- **Independent belt speed** (`BeltSpeedEstimator`): Mask out all detected objects and side rails, apply CLAHE illumination normalization, and fuse **dense Farneback optical flow** with **grid-stratified Shi-Tomasi + forward-backward Lucas-Kanade + RANSAC** using inverse-variance Bayesian weighting, adaptive temporal windowing, and dual-criteria stop hysteresis.

### 5. Integration, Watchdog Recovery & Validation
- Wrap the pipeline in fault-tolerant frame validation and stage isolation (`ConveyorPipeline`), automatic stream reconnection (`serve_dashboard.py`), and a FastAPI telemetry HMI (`/`, `/health`, `/metrics/latest`, `/metrics/events`).
- Benchmark against a perspective-warped synthetic conveyor generator (`synthetic.py`) with exact ground-truth trajectories, belt ramps/stops, touching clusters, and illumination/shadow variations.
