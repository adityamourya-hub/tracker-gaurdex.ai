# Conveyor Vision: counting parcels and measuring belt speed from a CCTV camera

This repository is my submission for the GuardeX conveyor-monitoring assignment.

The brief was to take a fixed camera looking at a conveyor and, in real time, report three things:

1. **How many objects have passed** (a running count).
2. **How fast each object is moving**, in metres per second.
3. **How fast the belt itself is moving**, measured on its own, so it still works when the belt is empty.

It also had to cope with the awkward cases you get on a real line: parcels touching each other, uneven gaps, the belt stopping and starting again, a camera mounted at an angle, and lighting that changes over the shift.

Everything here runs on a CPU with OpenCV. A YOLO model can be plugged in, but it is optional. If no weights are available, the pipeline falls back to a classical detector, so you can clone the repo and run the demo without downloading anything.

---

## What you get when you run it

- An annotated video with boxes, track IDs, per-object speed, the counting line, belt-motion vectors and a small HUD with the count and belt speed.
- A JSON file with per-frame results and a summary scored against ground truth.
- A small browser dashboard (FastAPI) that shows the live numbers while the video or camera is playing.

The pre-rendered output is already in `data/demo_annotated.mp4` if you just want to look at it.

---

## Quick start

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt

# One command: generate the synthetic test video, run the pipeline,
# write data/demo_annotated.mp4 and print the accuracy numbers.
python3 -m scripts.record_demo
```

If you prefer to run the steps one at a time:

```bash
# 1. Make a synthetic conveyor video plus exact ground truth
python3 -m scripts.generate_synthetic

# 2. Run the pipeline on it (add --display to watch it live)
python3 -m scripts.run_pipeline \
  --video data/synthetic_conveyor.mp4 \
  --gt data/synthetic_gt.json \
  --output-video data/demo_annotated.mp4 \
  --output-metrics data/demo_metrics.json

# 3. Start the dashboard, then open http://127.0.0.1:8000
python3 -m scripts.serve_dashboard --video data/synthetic_conveyor.mp4 --loop

# 4. Run the tests
python3 -m pytest -v

# 5. Optional: run on real Pexels footage (needs curl and ffmpeg)
./scripts/fetch_real_clips.sh
```

The end-to-end test processes the full demo video, so the test run takes a couple of minutes on a laptop.

---

## How it works

The short version: map the image onto the belt in metres, find and track the parcels, and, separately, watch the bare belt surface to see how fast it moves.

```
camera / video file
      │
      ▼
calibration (pixels → metres on the belt plane)
      │
      ▼
detector (YOLO if available, otherwise a classical foreground + watershed detector)
      │
      ├──► tracker ──► per-object speed ──► counter
      │
      └──► belt speed (optical flow on the belt surface, with parcels masked out)
      │
      ▼
annotated video  +  JSON metrics  +  FastAPI dashboard
```

### 1. Calibration: working in metres instead of pixels

A camera looking down at an angle makes the far end of the belt look shorter than the near end, so a parcel moving at constant speed seems to slow down as it moves away. To fix that I compute a homography from four points on the belt. You give it their pixel positions and their real positions in metres, and every centroid and every optical-flow vector is converted into belt coordinates before any speed is calculated. Lens distortion correction is supported if you have the camera intrinsics.

Code: `src/conveyor_vision/calibrator.py`

### 2. Detection

With `backend: auto`, the detector tries to load an Ultralytics YOLO model (`yolo11n.pt` or similar). For a real deployment you would fine-tune that on your own parcels.

When there are no weights, it uses a classical detector that I wrote for this assignment. It models the belt colour in CIELAB space, marks anything that differs as foreground, and then uses a distance transform plus watershed to split parcels that are touching. One detail that mattered: when the belt is stopped, the background model stops updating. Otherwise a parcel that sits still for a few seconds slowly becomes "background" and disappears.

Code: `src/conveyor_vision/detector.py`

### 3. Tracking and counting

The tracker follows the ByteTrack idea. Each object has a Kalman filter, confident detections are matched first, and weaker detections are then used to keep existing tracks alive through short occlusions or confidence dips. That keeps IDs stable, which matters because both the count and the speed depend on them.

The counter does not just look for a single line crossing, because a box jittering on the line would then be counted several times. A track has to be seen before the trigger line, cross it while moving forward, and reach the exit zone. Each ID is counted once, with a short cooldown on top.

Code: `src/conveyor_vision/tracker.py`, `src/conveyor_vision/counter.py`

### 4. Per-object speed

For each track I project its recent positions (in metres) onto the belt direction and fit a slope over a short window. Single-frame jumps are rejected with a median-based outlier test before smoothing, so one bad detection does not produce a speed spike.

Code: `src/conveyor_vision/object_speed.py`

### 5. Belt speed, measured independently

This was the part I spent the most time on. Inferring belt speed from parcel speed breaks as soon as the belt is empty, or a parcel slips. So the belt estimator only looks at the belt surface:

- It takes the belt area (inside the side rails), cuts out every detected parcel with a margin, and evens out the lighting with CLAHE.
- It runs two independent motion estimates on what is left: dense Farneback optical flow, and sparse corners tracked with Lucas-Kanade, checked forwards and backwards, then filtered with RANSAC.
- The two are combined, weighted by how consistent each one is, and smoothed. The smoothing reacts quickly when the speed is clearly changing and slowly when it is steady.
- A stop is only declared after the speed stays under a threshold for several frames, so a single noisy frame does not flip the state.

Code: `src/conveyor_vision/belt_speed.py`

### 6. Keeping it running

Every frame is validated before processing. If one stage throws an error on a bad frame, the error is counted and the pipeline moves on without losing the running count. For live cameras, the dashboard script retries the connection if the stream drops.

Code: `src/conveyor_vision/pipeline.py`, `scripts/serve_dashboard.py`

---

## Results

I tested on a synthetic video because there was no labelled real footage, and a synthetic scene gives exact ground truth for every frame. The generator (`src/conveyor_vision/synthetic.py`) produces a 16-second, 480-frame clip at 30 FPS with a tilted camera, touching pairs, a cluster of three parcels, stretches of empty belt, a full stop and restart, brightness changes and moving shadows.

These numbers come from running the pipeline on `data/synthetic_conveyor.mp4` (`python3 -m scripts.record_demo` regenerates the clip and the numbers) and are saved in `data/demo_metrics.json`:

| Metric | Result |
| --- | --- |
| Count (predicted / ground truth) | 14 / 14 |
| Belt speed mean absolute error | 0.015 m/s |
| Per-object speed mean absolute error | 0.102 m/s |
| Belt stopped/moving state accuracy | 99.4 % |
| Processing time per 1280x720 frame | 67 ms mean, 75 ms p95 (on my laptop CPU) |

Some honest context for these numbers:

- **It is one synthetic clip.** The config was tuned on the same kind of scene, so treat this as a regression check that everything works together, not as proof that it will be this accurate on a real line.
- **Speed depends heavily on hardware.** On a slower 4-core cloud VM the same run took about 130 ms per frame, which is roughly 7 to 8 FPS. Most of that time goes to the dense optical flow for the belt speed.
- **Real footage will be harder.** Real parcels have height, belts can be plain and textureless, and lighting can be worse than in the simulation.

I have since run it on three free real conveyor clips from Pexels. Belt speed and stop detection held up. Counting is the weak spot: 10 against a hand count of 8 on the parcels clip, and worse on the crowded clips, because the classical detector splits or merges objects. Details, numbers and a one-command reproduction are in [docs/REAL_FOOTAGE.md](docs/REAL_FOOTAGE.md).

---

## Known limitations and what I would do next

I would rather list these than have someone find them later. They come from deliberately testing cases that the synthetic video does not cover.

- **Plain belts.** If the belt has almost no texture, optical flow has nothing to latch onto and the system can report "stopped" while the belt is moving. A proper fix is a third state, "can't measure", instead of guessing "stopped".
- **Reverse motion.** Speeds are treated as forward-only, so a belt running backwards reads as stopped, and parcels moving the wrong way are not counted. Signed speeds and separate forward/reverse counts would fix both.
- **Belt stop forces object speed to zero.** That is convenient on the happy path but wrong if the belt-stop decision is wrong, or a parcel is pushed by something else.
- **Dark parcels** on a darker belt can be missed by the classical detector, and long rectangular parcels are sometimes split into two by the watershed step. A fine-tuned YOLO model is the real answer here.
- **Parcel height.** The homography assumes everything lies flat on the belt. The top of a tall box is closer to the camera, so its speed is overestimated slightly. Using the bottom edge of the box instead of its centre would reduce this.
- **Live timestamps.** In the dashboard, time between frames is assumed from the frame rate. If processing is slower than the camera, real capture timestamps should be used instead.
- **Dashboard health.** `/health` should report a problem if the capture thread dies. At the moment it keeps showing the last good values.

---

## Using it with a real camera

1. **Calibrate.** Take a still frame from the camera, pick four points on the belt surface (the corners of a known rectangle work well), measure them in metres, and put both sets of points into `calibration` in `configs/default.yaml`. Set `belt_direction_world` to the direction of travel.
2. **Set the zones.** Adjust the `counter` entry, trigger and exit positions and `belt_speed.belt_roi_world_m` (all in metres) to fit what the camera can see. Keep the belt area inside the side rails.
3. **Pick a detector.** For the best results, `pip install ultralytics` and point `detector.model_path` to a model trained on your parcels. ONNX models are supported with `backend: onnx`. Without a model, the classical detector is used.
4. **Run it.**

   ```bash
   # RTSP camera
   python3 -m scripts.serve_dashboard --video "rtsp://<user>:<password>@<camera-ip>:554/stream1"

   # USB camera
   python3 -m scripts.serve_dashboard --video 0
   ```

The dashboard serves:

| Endpoint | What it returns |
| --- | --- |
| `/` | Live HTML dashboard |
| `/health` | Pipeline status |
| `/metrics/latest` | Latest count, belt speed and object speeds |
| `/metrics/events` | Recent counting events |

---

## Repository layout

```
configs/default.yaml        all settings: calibration, detector, tracker, zones, speed, API
src/conveyor_vision/
  calibrator.py             homography and undistortion
  detector.py               YOLO wrapper and the classical fallback detector
  tracker.py                ByteTrack-style tracker
  counter.py                entry / trigger / exit counting
  object_speed.py           per-object speed
  belt_speed.py             independent belt-speed estimator
  pipeline.py               ties the stages together, handles errors
  visualizer.py             draws the annotated video
  api.py                    FastAPI dashboard and endpoints
  synthetic.py              synthetic video and ground-truth generator
scripts/                    command-line entry points; run_pipeline.py also scores against ground truth
tests/                      unit tests and an end-to-end test on the synthetic video
docs/                       plan of action and technical notes
data/                       demo videos, ground truth and saved metrics
```

More detail on the design choices is in [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md), and the original plan is in [docs/PLAN_OF_ACTION.md](docs/PLAN_OF_ACTION.md).
