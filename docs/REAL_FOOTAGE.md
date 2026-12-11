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

## Results

| Clip | Frames | Count (pipeline) | Count (by eye) | Belt speed (median) | Stop detected | Mean latency |
| --- | --- | --- | --- | --- | --- | --- |
| parcels | 607 | 10 | about 8 to 10 | 0.34 m/s | yes, at 16.2 s when the parcels pile up | ~185 ms |
| crates | 209 | 3 | about 4 to 5 | 0.39 m/s | no (belt never stops) | ~155 ms |
| baggage | 284 | 18 | about 7 to 8 | 0.71 m/s | no (belt never stops) | ~180 ms |

Latency is per 1280x720 frame on a 4-core cloud VM, one clip at a time.

### What works

- **Belt speed and stop detection on the parcels clip.** The belt estimate holds
  around 0.34 m/s while the belt runs and the per-object speeds agree with it
  (median 0.34 m/s). When parcels pile up at the end of the clip the system
  switches to stopped and freezes object speeds, as designed.
- **Tracking of light-coloured boxes** on the grey belt is stable for most of
  their trip, with readable IDs and speeds in the annotated video.
- **It does not crash or stall** on any of the clips, including the top-down
  scene with objects that fill the frame.

### What does not

- **Over-counting (baggage).** IDs switch when the classical detector splits an
  object into two boxes or merges neighbours, and each new ID can be counted
  again. Large, textured objects (suitcases, straps) are split into several
  boxes, which is why baggage counts 18 for roughly 7 to 8 items.
- **The parcels count is right for partly the wrong reasons.** 10 is inside the
  eye-count range, but the black mailers are mostly not detected (next point),
  so some of that agreement is extra counts from split boxes cancelling out
  missed ones. An earlier, slightly different splitter setting gave 16 on the
  same clip, so treat this number as fragile.
- **Dark parcels are missed.** The detector only treats pixels that are more
  colourful or *brighter* than the belt as foreground, so black poly-mailers on
  a grey belt are mostly invisible. This is the "dark parcels" limitation in the
  README showing up on real data.
- **Under-counting (crates).** The totes are packed so closely that, in the
  image, they form one large blob. The watershed step cannot separate them
  reliably, so most totes are never tracked as individual objects.
- **Belt speed on the baggage clip looks high.** A plain whole-frame optical-flow
  check gives about 17 px/frame, which under the same assumed calibration is
  roughly 0.5 m/s, while the pipeline reports about 0.7 m/s. With the belt
  almost fully covered by luggage, there is very little bare belt left for the
  estimator to use.

### What I would do next

1. Fine-tune a small YOLO model on parcels/totes. Every counting failure above is
   a detection failure first; the tracker and counter behave sensibly when the
   boxes are right.
2. Count on track *exits* with a minimum track length, so a short-lived split
   box cannot add a count.
3. Treat strongly darker-than-belt regions as foreground too, with shadow
   suppression, to pick up black mailers.
4. Report "can't measure" for belt speed when the visible bare belt area is too
   small, instead of a number.

## Fix made while doing this

On the first run the real clips took several seconds per frame. The cause was
the touching-parcel splitter in `detector.py`: it dilated the distance map with
a kernel as wide as the blob, which is cheap for the small synthetic parcels and
very slow for a 400 px box. Peaks are now found on a downscaled copy when a blob
is large, which brings real footage down to about 150 to 185 ms per frame. Blobs
smaller than the synthetic parcels are untouched, so the synthetic demo still
scores 14 / 14 with the same speed errors. `tests/test_detector.py` covers this.
