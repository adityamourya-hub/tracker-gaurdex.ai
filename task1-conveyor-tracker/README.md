# Conveyor Vision

**Count parcels, measure each parcel's speed, and measure the belt's own speed, live, from one fixed CCTV camera.**

This is my submission for the GuardeX conveyor-monitoring assignment. It runs on a plain CPU and needs no model downloads to try. I tested it on a synthetic scene with exact ground truth and on three real conveyor videos.

| | Synthetic benchmark (exact ground truth) | Real footage (checked by hand) |
| --- | --- | --- |
| Count | **14 / 14** | 10 against a hand count of 8 on the parcel-sorting clip |
| Belt speed | **0.015 m/s** mean error | Steady 0.34 m/s, and the stop is caught at 16.4 s |
| Per-object speed | **0.10 m/s** mean error | Median matches the belt (0.34 m/s) |
| Belt stopped / running | **99.4 %** of frames correct | Right on all three clips |
| Runtime, 1280x720 | about 115 ms per frame on a 4-core VM | 150 to 205 ms per frame |

| Synthetic scene, belt running | Synthetic scene, belt stopped |
| --- | --- |
| ![synthetic running](docs/images/synthetic_running.jpg) | ![synthetic stopped](docs/images/synthetic_belt_stopped.jpg) |
| **Real footage: parcel-sorting belt** | **Real footage: baggage carousel** |
| ![real parcels](docs/images/real_parcels.jpg) | ![real baggage](docs/images/real_baggage.jpg) |

The annotated demo is in [`data/demo_annotated.mp4`](data/demo_annotated.mp4). Every frame shows the running count, the speed of each tracked object, and the belt speed with its running or stopped state.

---

## The problem

From a camera mounted above or beside a conveyor, report three numbers continuously:

1. **How many objects have gone past.**
2. **How fast each object is moving**, in m/s.
3. **How fast the belt is moving**, in m/s, measured on its own so it still works when the belt is empty.

The brief also listed the cases that break naive solutions: parcels touching each other, uneven gaps, the belt stopping and restarting, a camera at an angle, and lighting that changes. Most of the design below exists because of one of those cases.

---

## Try it in two minutes

```bash
cd task1-conveyor-tracker
pip install -r requirements.txt

# Generates a synthetic conveyor video with ground truth, runs the full
# pipeline, writes data/demo_annotated.mp4 and prints the scores.
python3 -m scripts.record_demo

# Live dashboard in the browser at http://127.0.0.1:8000
python3 -m scripts.serve_dashboard --video data/synthetic_conveyor.mp4 --loop

# Tests (13 tests, including a full end-to-end run on the demo video)
python3 -m pytest -q
```

To run the pipeline on a video and get the annotated output plus per-frame metrics:

```bash
python3 -m scripts.run_pipeline \
  --video data/synthetic_conveyor.mp4 \
  --gt data/synthetic_gt.json \
  --output-video data/demo_annotated.mp4 \
  --output-metrics data/demo_metrics.json
```

To reproduce the real-footage runs (needs `curl` and `ffmpeg`; downloads three free Pexels clips):

```bash
PYTHON=python3 ./scripts/fetch_real_clips.sh
```

---

## How it works

```
camera / RTSP / video file
          │
          ▼
  calibration: pixels → metres on the belt plane
          │
          ▼
  detector: YOLO if weights exist, otherwise a classical detector
          │
          ├──► tracker ──► per-object speed ──► counter
          │
          └──► belt speed from the bare belt surface (parcels masked out)
          │
          ▼
  annotated video  ·  per-frame JSON  ·  FastAPI dashboard and endpoints
```

### Work in metres, not pixels

With a tilted camera, the far end of the belt looks shorter, so a parcel moving at a steady speed seems to slow down as it moves away. I fix this once, at the start. A homography from four belt points (their pixel positions plus their real positions in metres) maps every detection and every optical-flow vector onto the belt plane. After that, all speeds and zones are in real units and the camera angle stops mattering. `calibrator.py`

### Detection that works offline

With `backend: auto`, the detector loads an Ultralytics YOLO model if one is available. If not, it falls back to a classical detector I wrote for this task, so the project runs straight after cloning. That detector models the belt colour in CIELAB, treats anything different as a parcel, and splits touching parcels with a distance transform and watershed. Two details mattered in practice:

- When the belt stops, the background model stops learning. Otherwise a parcel that sits still for a few seconds fades into the background and disappears.
- On real footage, big parcels made the watershed step take several seconds per frame. For large blobs the peaks are now found on a downscaled copy, which brought real footage down to about 150 to 200 ms per frame without changing the synthetic results. A regression test covers it.

`detector.py`

### Tracking and counting without double counts

The tracker follows the ByteTrack idea: a Kalman filter per object, confident detections matched first, then weaker ones used to keep existing tracks alive through short occlusions. Stable IDs matter because both the count and the speed depend on them.

A simple "count when the centre crosses a line" rule counts a jittering box several times. Instead, a track has to be seen before the trigger line, cross it while moving forward, and reach the exit zone, and each ID counts only once. Two more guards came from real footage. A box that sits mostly inside a bigger live track is treated as a fragment of the same parcel. An optional minimum approach distance stops an ID that is re-born right at the line from counting again. `tracker.py`, `counter.py`

### Per-object speed

Each track's recent positions, in metres, are projected onto the belt direction and fitted with a slope over a short window. Single-frame jumps are rejected first with a median-based outlier test, so one bad box doesn't cause a speed spike. `object_speed.py`

### Belt speed, measured independently

This is the part I spent the most time on. Working out belt speed from the parcels fails the moment the belt is empty or a parcel slips, so the estimator only looks at bare belt:

1. Take the belt area inside the rails, cut out every detected parcel with a margin, and even out the lighting with CLAHE.
2. Measure motion in two independent ways: dense Farneback optical flow, and sparse corners tracked with Lucas-Kanade (checked forwards and backwards) and cleaned up with RANSAC.
3. Combine the two, weighted by how consistent each one is, then smooth the result. The smoothing reacts quickly when the speed is clearly changing and slowly when it is steady.
4. Declare a stop only after the speed stays under a threshold for several frames, so one noisy frame can't flip the state.

`belt_speed.py`

### Built to keep running

Every frame is validated. If one stage fails on a bad frame, the error is recorded and the pipeline carries on without losing the running count. The dashboard reconnects when a camera stream drops. The FastAPI service exposes `/health`, `/metrics/latest` and `/metrics/events`, so the numbers can feed a PLC, a SCADA screen or a monitoring stack. `pipeline.py`, `api.py`, `scripts/serve_dashboard.py`

---

## Results

### Synthetic benchmark

There was no labelled real footage, so I wrote a generator (`synthetic.py`) that renders a conveyor through a tilted camera with exact ground truth for every frame. The 16-second, 480-frame clip includes touching pairs, a cluster of three parcels, stretches of empty belt, a full stop and restart, brightness swings and moving shadows.

These numbers are saved in `data/demo_metrics.json` (`python3 -m scripts.record_demo` regenerates the clip and the numbers):

| Metric | Result |
| --- | --- |
| Count (predicted / ground truth) | 14 / 14 |
| Belt speed mean absolute error | 0.015 m/s |
| Per-object speed mean absolute error | 0.10 m/s |
| Belt stopped/running state accuracy | 99.4 % |
| Processing time per 1280x720 frame | 115 ms mean, 126 ms p95 (4-core cloud VM, including drawing the overlay) |

The config was tuned on this kind of scene, so I treat these numbers as proof that the pieces work together, not as proof of real-world accuracy. That is why I also ran it on real video.

### Real footage

I ran the pipeline on three free Pexels clips, using the classical detector and no YOLO weights: an angled parcel-sorting belt, a telephoto shot of totes, and a top-down baggage carousel. They have no ground truth and no measured calibration, so I counted the parcel clip by hand and judged the others by eye. The full write-up, with per-clip configs and timestamps, is in [docs/REAL_FOOTAGE.md](docs/REAL_FOOTAGE.md).

What held up:

- **Belt speed and stop detection.** On the parcel clip the belt reads a steady 0.34 m/s, the median parcel speed agrees with it, and the stop is caught when parcels pile up at the end.
- **Tracking** of light-coloured boxes stays stable for most of their trip.
- **Robustness.** No crashes or stalls on any clip, including the top-down scene where objects fill the frame.

What didn't:

- **Counting is the weak spot.** It counted 10 against a hand count of 8 on the parcel clip, and did worse on the others. Patterned suitcases get split into several boxes, and totes packed tightly together merge into one.
- **Speeds on tall parcels are noisy**, because the homography assumes everything lies flat on the belt.
- **Dark parcels** are only partly detected, even with the optional dark-object setting turned on.

Each of these is a detection problem first. When the boxes are right, the tracker, counter and speed logic do what they should.

---

## What I would do next

1. **Fine-tune a small YOLO model** on parcels, totes and luggage. The detector already supports YOLO and ONNX, and this would fix most of the counting errors above.
2. **Use the bottom edge of each box** instead of its centre for speed. That removes most of the error from tall parcels.
3. **Add a "can't measure" state for belt speed** when too little bare belt or texture is visible, instead of guessing a number or reporting "stopped".
4. **Support reverse travel** with signed speeds and separate forward and reverse counts.
5. **Use real capture timestamps** in live mode, and make `/health` report a stalled capture thread, so the service is safe to put in front of operators.

---

## Using it with a real camera

1. **Calibrate.** Grab a frame and pick four points on the belt (the corners of a known rectangle work well). Measure them in metres and enter both sets of points under `calibration` in `configs/default.yaml`. Set `belt_direction_world` to the direction of travel.
2. **Place the zones.** Set the counter's entry, trigger and exit positions and `belt_speed.belt_roi_world_m`, all in metres. Keep the belt area inside the side rails. The files in `configs/real/` are worked examples.
3. **Choose a detector.** Run `pip install ultralytics` and point `detector.model_path` at a model trained on your items, or use `backend: onnx`. Without weights, the classical detector is used.
4. **Run it.**

   ```bash
   python3 -m scripts.serve_dashboard --video "rtsp://<user>:<password>@<camera-ip>:554/stream1"   # RTSP
   python3 -m scripts.serve_dashboard --video 0                                                    # USB camera
   ```

| Endpoint | Returns |
| --- | --- |
| `/` | Live dashboard |
| `/health` | Pipeline status |
| `/metrics/latest` | Latest count, belt speed and object speeds |
| `/metrics/events` | Recent counting events |

---

## Repository layout

```
configs/default.yaml        settings: calibration, detector, tracker, zones, speeds, API
configs/real/               per-clip configs for the real-footage runs
src/conveyor_vision/
  calibrator.py             homography and lens undistortion
  detector.py               YOLO / ONNX wrapper and the classical fallback detector
  tracker.py                ByteTrack-style tracker
  counter.py                entry, trigger and exit counting, with the fragment guard
  object_speed.py           per-object speed
  belt_speed.py             independent belt-speed estimator
  pipeline.py               wires the stages together and isolates failures
  visualizer.py             annotated video overlay
  api.py                    FastAPI dashboard and endpoints
  synthetic.py              synthetic video and ground-truth generator
scripts/                    record_demo, run_pipeline, serve_dashboard, generate_synthetic, fetch_real_clips.sh
tests/                      unit tests and an end-to-end test on the synthetic video
docs/                       plan of action, technical notes, real-footage results
data/                       demo videos, ground truth and saved metrics
```

More on the design choices: [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) and [docs/PLAN_OF_ACTION.md](docs/PLAN_OF_ACTION.md).
