# Real-Time Conveyor Vision System

Production-grade modular computer vision pipeline for fixed overhead or oblique CCTV conveyor monitoring, delivering three live operational metrics:

1. **Cumulative Object Count** — directional multi-zone counting resilient to jitter and touching items.
2. **Per-Object Speed (`m/s`)** — trajectory-smoothed, outlier-rejected individual parcel speeds.
3. **Independent Belt Surface Speed (`m/s`)** — computed strictly from unoccluded belt texture (works even when the belt is empty), with hysteresis-based stop/restart detection.

---

## System Architecture

- **Camera / Video Stream (`cv2.VideoCapture` + Watchdog Reconnect)**
  -> **BeltCalibrator** (intrinsic undistortion + 4-point planar homography `(u,v) px -> (X,Y) m`)
  -> **Detector (`auto`: Ultralytics YOLO11/YOLO12 -> Offline `AdaptiveForegroundDetector` + Watershed Fallback)**
  -> **Parallel Branch A — `ByteTrackTracker` -> `ObjectSpeedEstimator` -> `MultiZoneCounter`**
  -> **Parallel Branch B — `BeltSpeedEstimator` (Object/Rail Masking + CLAHE + Farneback Dense Flow + Stratified LK/RANSAC Sparse Features + Bayesian Fusion + Stop Hysteresis)**
  -> **PipelineVisualizer (Annotated MP4/HUD)** & **FastAPI HMI Server (`/`, `/health`, `/metrics/latest`, `/metrics/events`)**

---

## Project Layout

- `configs/default.yaml`: Master YAML configuration (calibration, YOLO/fallback detector, tracker, zones, speed smoothing, belt fusion, watchdog, API).
- `src/conveyor_vision/`: Core typed Python modules (`calibrator.py`, `detector.py`, `tracker.py`, `counter.py`, `object_speed.py`, `belt_speed.py`, `pipeline.py`, `visualizer.py`, `api.py`, `synthetic.py`, `config.py`, `types.py`, `logging_utils.py`).
- `scripts/`: CLI tools (`generate_synthetic.py`, `run_pipeline.py`, `serve_dashboard.py`, `record_demo.py`).
- `tests/`: Unit and end-to-end verification suite (`test_calibrator.py`, `test_counter.py`, `test_belt_speed.py`, `test_pipeline_e2e.py`).
- `docs/`: [PLAN_OF_ACTION.md](file:///Users/adi/guardex-assignment/docs/PLAN_OF_ACTION.md) and [TECHNICAL_NOTES.md](file:///Users/adi/guardex-assignment/docs/TECHNICAL_NOTES.md).

---

## Quick Start & Demo Commands

Install dependencies (or use an environment with Python >=3.10 and OpenCV/FastAPI/Pydantic/SciPy):

- Install core dependencies: `pip install -r requirements.txt`

Run the one-command demo recorder (generates synthetic perspective footage + ground truth, runs the full pipeline, renders `data/demo_annotated.mp4`, and prints accuracy metrics):

- `python3 -m scripts.record_demo`

Or run each stage individually:

1. **Generate synthetic test video + exact ground-truth JSON**:
   `python3 -m scripts.generate_synthetic`
2. **Run full pipeline with annotated output video (add `--display` for live OpenCV window)**:
   `python3 -m scripts.run_pipeline --video data/synthetic_conveyor.mp4 --gt data/synthetic_gt.json --output-video data/demo_annotated.mp4 --output-metrics data/demo_metrics.json`
3. **Launch live FastAPI browser HMI dashboard** (open `http://127.0.0.1:8000` in a browser):
   `python3 -m scripts.serve_dashboard --video data/synthetic_conveyor.mp4 --loop`
4. **Run full unit & integration test suite**:
   `python3 -m pytest -v`

---

## Benchmark Results (16 s / 480-Frame Synthetic Perspective Sequence @ 30 FPS)

Measured by `python3 -m scripts.record_demo` on CPU against [synthetic_gt.json](file:///Users/adi/guardex-assignment/data/synthetic_gt.json) (includes touching pairs, a 3-parcel cluster, empty belt intervals, full belt stop + restart, perspective tilt, global brightness swings, and moving shadows):

| Metric | Measured Result |
| --- | --- |
| **Object Count (Predicted / Ground Truth)** | `14 / 14` (**100.00%** counting accuracy) |
| **Belt Speed MAE** | **0.0147 m/s** |
| **Per-Object Speed MAE** | **0.1140 m/s** |
| **Belt Stop-State Accuracy** | **99.37%** |
| **Processing Latency (1280x720 CPU)** | **67.27 ms** mean / **75.42 ms** p95 |

---

## Pointing at a Real CCTV / RTSP / USB Camera

1. **Calibrate the Belt Plane**: Capture a reference frame from your fixed camera, pick 4 corners on the belt surface in `(u, v)` pixels and measure their physical `(X, Y)` coordinates in meters, and update `calibration.image_points`, `calibration.world_points_m`, and `calibration.belt_direction_world` in [configs/default.yaml](file:///Users/adi/guardex-assignment/configs/default.yaml).
2. **Adjust Counting & Belt ROIs**: Set `counter.entry_x_min_m`, `counter.trigger_x_m`, `counter.exit_x_max_m`, and `belt_speed.belt_roi_world_m` in meters to match your camera's field of view.
3. **Select Detector Weights**: Install `ultralytics` (`pip install ultralytics`) and point `detector.model_path` to your fine-tuned `yolo11n.pt` / `yolo12n.pt` (or `.onnx` with `backend: onnx`). If no local weights are present, `backend: auto` falls back automatically to `adaptive_watershed`.
4. **Launch Live Monitoring**:
   - RTSP CCTV stream: `python3 -m scripts.serve_dashboard --video "rtsp://user:pass@camera-ip:554/stream1"`
   - USB camera index `0`: `python3 -m scripts.serve_dashboard --video 0`
