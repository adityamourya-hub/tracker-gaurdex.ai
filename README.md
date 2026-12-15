# GuardeX computer-vision assignment

<!-- portfolio-context -->
**Research track — Perception.** Industrial vision case study in calibrated measurement and tracking. [Research index](https://github.com/adityamourya-hub).
<!-- /portfolio-context -->


This repository holds two separate tasks. Each one has its own folder, code, dependencies and README.

| | Task | Folder | Approach |
| --- | --- | --- | --- |
| 1 | Count objects on a conveyor and measure each object's speed and the belt's speed, live | [`task1-conveyor-tracker/`](task1-conveyor-tracker/) | Detection, tracking with a counting line, and belt speed from optical flow on the bare belt, all in metres via calibration |
| 2 | Find and label every apple and orange in one photo, with no training and no pretrained detector | [`task2-fruit-finder/`](task2-fruit-finder/) | Classical CV from one example box per product: colour likelihood, multi-scale centre-surround window search, nearest-example match |

---

## Task 1: Conveyor tracker

**The problem.** A CCTV camera watches a conveyor belt. The plant manager wants three live numbers: how many objects have passed, the speed of each object, and the speed of the belt itself. The system must cope with objects that touch, uneven spacing, a belt that slows or stops, and changing light.

![Conveyor tracker running](task1-conveyor-tracker/docs/images/demo_run.gif)

*Fresh run on 2026-12-12 (`python3 -m scripts.record_demo` on a 2-core CPU, frames downsampled to
6 fps for the GIF). It generates the synthetic belt video, runs the full pipeline and scores it against
exact ground truth: 14/14 counted, belt speed off by 0.0148 m/s on average, running/stopped right on
99.4 % of frames, 115 ms per 1280×720 frame. All 13 tests pass.*

<details><summary>Console output of that run</summary>

![Run log](task1-conveyor-tracker/docs/images/demo_run_log.png)

</details>

| Synthetic scene, belt running | Synthetic scene, belt stopped |
| --- | --- |
| ![synthetic running](task1-conveyor-tracker/docs/images/synthetic_running.jpg) | ![synthetic stopped](task1-conveyor-tracker/docs/images/synthetic_belt_stopped.jpg) |
| **Real footage: parcel-sorting belt** | **Real footage: baggage carousel** |
| ![real parcels](task1-conveyor-tracker/docs/images/real_parcels.jpg) | ![real baggage](task1-conveyor-tracker/docs/images/real_baggage.jpg) |

**How it works, briefly.**
- A calibration maps pixels to metres on the belt plane.
- The detector uses YOLO if weights are present, and otherwise a classical detector.
- A tracker with a counting line counts each object exactly once.
- Each object's speed comes from its tracked motion.
- Belt speed is measured on its own, from optical flow on the bare belt with parcels masked out, so it still works when the belt is empty and catches stops.

**Results.** On a synthetic benchmark with exact ground truth: 14 of 14 counted, belt speed within 0.015 m/s on average, and running/stopped correct on 99.4 % of frames. On real footage: right on all three clips for running/stopped, and the stop is caught at 16.4 s. It takes about 115 ms per 1280×720 frame on a 4-core CPU.

**Run it**

```bash
cd task1-conveyor-tracker
pip install -r requirements.txt
python3 -m scripts.record_demo      # synthetic video + annotated demo + scores
python3 -m pytest -q                # 13 tests, including an end-to-end run
```

Full write-up: [task1-conveyor-tracker/README.md](task1-conveyor-tracker/README.md)

---

## Task 2: Fruit finder (classical CV, no training)

**The problem.** A new product shows up on the line tomorrow. There's no labelled data and no time to train a detector, but every instance still has to be found. The test is to find and label every apple and orange in a photo, without YOLO or any pretrained detector (SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs), and light enough for an edge device.

| Fruit apart: 7/7 apples, 3/3 oranges, no false hits | Fruit piled up: 12 of 13 found, 3 errors |
| --- | --- |
| ![bucket](task2-fruit-finder/out/fruit_bucket.v2.jpg) | ![bowl](task2-fruit-finder/out/fruit_bowl.v2.jpg) |

**How it works, briefly.** An operator draws one box around an example of each product, plus one more if the product varies a lot.
- **Describe:** a Lab a\*/b\* colour histogram (independent of lighting) and a fine-scale texture energy.
- **Search:** back-project the colour model into a per-pixel likelihood map. Then slide a disc-shaped window over 7 sizes, written as convolutions, scoring *centre minus surround*. The score peaks at the object's real size, and two fruits that touch stay two separate peaks.
- **Match:** accept a candidate only if it is close to the nearest example, passes a ratio test against the other product, and is not much rougher than anything it was shown. The label is the product of the nearest example.

It uses only OpenCV and NumPy, with no weights, and runs in about 55–80 ms per image on one CPU core.

**Run it**

```bash
cd task2-fruit-finder
pip install -r requirements.txt
python fruit_finder.py images/fruit_bucket.jpg \
    --exemplar apple:295,343,175,172 --exemplar apple:445,262,142,136 \
    --exemplar orange:380,498,122,125 --out annotated.jpg
python fruit_finder.py my_photo.jpg --pick apple orange   # draw example boxes with the mouse
python benchmark.py                                       # reproduces the results table
```

Full write-up, including the descriptor, search and match rule, every configuration tried, and what didn't work: [task2-fruit-finder/README.md](task2-fruit-finder/README.md)

---

## Layout

```
task1-conveyor-tracker/   Task 1: src/, scripts/, tests/, configs/, data/, docs/, README.md
task2-fruit-finder/       Task 2: fruit_finder.py, evaluate.py, benchmark.py, configs/, images/, out/, README.md
```
