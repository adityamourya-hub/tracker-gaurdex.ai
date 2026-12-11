# Running on real conveyor footage

The headline numbers in the README come from the synthetic clip. To see how the
system behaves on real cameras, I ran it unchanged (classical detector, no YOLO
weights) on three free clips from Pexels. They are not CCTV recordings and have
no ground truth, so the numbers below are checked by eye, not scored.

Reproduce with:

```bash
PYTHON=python3 ./scripts/fetch_real_clips.sh   # downloads to data/real/ (git-ignored)
```

## Clips

| Name | Pexels clip | What it shows | Config |
| --- | --- | --- | --- |
| parcels | [5903898](https://www.pexels.com/video/packages-moving-on-a-conveyor-belt-5903898/) | Oblique side view of a sorting belt, mixed boxes and poly-mailers, belt stops near the end | `configs/real/pexels_5903898_parcels.yaml` |
| crates | [10472351](https://www.pexels.com/video/close-up-on-parcels-on-sorting-lane-10472351/) | Telephoto shot along the belt, blue totes with parcels coming toward the camera | `configs/real/pexels_10472351_crates.yaml` |
| baggage | [3747857](https://www.pexels.com/video/luggage-on-a-conveyer-3747857/) | Top-down baggage carousel, suitcases filling most of the frame | `configs/real/pexels_3747857_baggage.yaml` |

All clips are used under the [Pexels licence](https://www.pexels.com/license/)
and scaled to 1280x720 before processing.

**Calibration is estimated.** None of these clips come with measurements, so each
config assumes a belt size (written at the top of the file) and picks the four
belt corners by eye. Speeds in m/s are therefore only as good as that guess;
relative changes (running vs stopped, faster vs slower) are more trustworthy
than the absolute values.

## What the annotated video shows

Every frame carries all three numbers the brief asks for:

- **Count:** `COUNT` top left, plus `LAST COUNTED: ID n at x m/s` top right. A box
  turns bright green with a `counted` tag once its ID has been counted, so each
  count can be checked against the video.
- **Speed of each object:** `ID n | x.xx m/s` on every tracked box. A new track
  shows `measuring` for its first few frames until there are enough positions
  for a stable speed.
- **Belt speed:** `BELT` top centre, with the two independent estimates (dense
  flow and tracked features) in brackets, a gauge, and the `RUNNING` /
  `BELT_STOPPED` state.

The trigger line and zones are drawn across the calibrated belt width (earlier
they assumed a 1 m wide belt, which drew them too short or too long on other
belts).

## Results

| Clip | Frames | Count (pipeline) | Count (by hand) | Belt speed (median) | Stop detected | Mean latency |
| --- | --- | --- | --- | --- | --- | --- |
| parcels | 607 | 10 | 8 | 0.34 m/s | yes, at 16.4 s when the parcels pile up | ~205 ms |
| crates | 209 | 2 | about 4 to 5 | 0.39 m/s | no (belt never stops) | ~160 ms |
| baggage | 284 | 13 | about 7 to 8 | 0.71 m/s | no (belt never stops) | ~180 ms |

Latency is per 1280x720 frame on a 4-core cloud VM, one clip at a time, and
includes drawing the overlay.

For the parcels clip I counted by hand, frame by frame at 2 fps, which parcels
crossed the trigger line: the DURU box, a blue box, three black mailers, a
small brown box, a large white box and an orange box, so 8. The pipeline's
count times were 2.2, 3.6, 4.7, 8.8, 9.3, 12.6, 15.1, 17.1, 18.1 and 19.9 s.
Two black mailers count as one (8.8 and 9.3 s are the same mailer split in
two; one mailer is missed), and 17.1 and 19.9 s are extra counts while parcels
creep after the belt stops.

### What works

- **Belt speed and stop detection on the parcels clip.** The belt estimate holds
  around 0.34 m/s while the belt runs and the median per-object speed agrees
  with it (0.34 m/s). When parcels pile up at the end of the clip the system
  switches to stopped and freezes object speeds, as designed.
- **Tracking of light-coloured boxes** on the grey belt is stable for most of
  their trip.
- **It does not crash or stall** on any of the clips, including the top-down
  scene with objects that fill the frame.

### What does not

- **Counting is within about 25 % on the parcels clip, and worse elsewhere.**
  Baggage counts 13 for about 7 to 8 items, because suitcases with straps and
  patterns are split into several boxes. Crates counts 2 for about 4 to 5,
  because totes packed close together form one blob in the image.
- **Per-object speeds are noisy on tall parcels.** The homography assumes
  objects lie flat on the belt, and box centres on tall parcels jump when the
  box shape changes, so individual readings range from about 0.2 to 1.0 m/s
  around a correct median of 0.34 m/s.
- **Dark parcels are only partly detected.** A new optional `dark_margin_l`
  setting picks up black mailers (it is on for the parcels clip; without it
  most of them are not detected at all), but their boxes are still patchy.
- **Belt speed on the baggage clip looks high.** A plain whole-frame
  optical-flow check gives about 17 px/frame, which under the same assumed
  calibration is roughly 0.5 m/s, while the pipeline reports about 0.7 m/s.
  With the belt almost fully covered by luggage, there is very little bare belt
  left for the estimator to use.

### Counting changes made for real footage

- A box lying mostly (60 % or more) inside a larger live track's box is treated
  as a fragment of that object and not counted. Side-by-side and touching
  parcels are unaffected (covered by tests).
- Optional `counter.min_approach_m`: a track must be seen this far upstream of
  the trigger line before it can count. It stops IDs that are re-born at the
  line from double counting, but it also drops parcels that are first detected
  late, so it is off by default and only on for the crates and baggage clips.
- `tracker.min_hits_to_confirm: 3` on the real clips, so one-frame flickers
  never become counted tracks.

The synthetic demo is unchanged by all of this: 14 / 14, belt speed MAE
0.015 m/s, object speed MAE 0.095 m/s.

### What I would do next

1. Fine-tune a small YOLO model on parcels and totes. Every counting failure
   above is a detection failure first; the tracker and counter behave sensibly
   when the boxes are right.
2. Use the bottom edge of each box, not its centre, for object speed, which
   removes most of the tall-parcel speed noise.
3. Report "can't measure" for belt speed when the visible bare belt area is too
   small, instead of a number.

## Fix made while doing this

On the first run the real clips took several seconds per frame. The cause was
the touching-parcel splitter in `detector.py`: it dilated the distance map with
a kernel as wide as the blob, which is cheap for the small synthetic parcels and
very slow for a 400 px box. Peaks are now found on a downscaled copy when a blob
is large, which brings real footage down to about 150 to 185 ms per frame. Blobs
smaller than the synthetic parcels are untouched, so the synthetic demo still
scores 14 / 14 with the same speed errors. `tests/test_detector.py` covers this.
