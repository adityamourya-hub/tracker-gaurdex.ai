# Finding every apple and orange with classical CV, from one example of each

**Scenario.** A new product shows up on the line tomorrow. There's no labelled data and no time to train a detector, but we still have to find every instance of it on camera.

**Approach.** An operator draws one box around one example of each product (the *exemplar*). The system builds a hand-made appearance model from that box and searches the photo for everything that matches it. It uses no learned weights of any kind: no YOLO, SSD, R-CNN, DETR, SAM, OWL-ViT or VLMs. The whole thing is about 400 lines of OpenCV and NumPy, including drawing and the CLI, and it runs in roughly 55–80 ms per image on one CPU core.

| Fruit apart (bucket): 7/7 apples, 3/3 oranges, no false hits | Fruit piled up (bowl): 12 of 13 found, 3 errors |
| --- | --- |
| ![bucket result](out/fruit_bucket.v2.jpg) | ![bowl result](out/fruit_bowl.v2.jpg) |

What the search sees on the bowl photo. Top: per-pixel colour likelihood for each fruit. Middle: multi-scale window score. Bottom: candidates (green = accepted, red = rejected by the match rule).

<img src="out/fruit_bowl.v2_debug.jpg" width="640" alt="debug panel">

## Quick start

```bash
cd task2-fruit-finder
pip install -r requirements.txt
# give exemplars on the command line: label:x,y,w,h in image pixels (repeat for more)
python fruit_finder.py images/fruit_bucket.jpg \
    --exemplar apple:295,343,175,172 --exemplar apple:445,262,142,136 \
    --exemplar orange:380,498,122,125 \
    --out annotated.jpg --json detections.json --debug debug.jpg
# or draw the boxes with the mouse (needs opencv-python, not -headless)
python fruit_finder.py my_photo.jpg --pick apple orange
# reproduce every number in this README
python benchmark.py
```

To use your own photo, run `--pick` once. It prints the exemplar boxes so you can save them as a config.

## How it works

### 1. Describing a region (the descriptor)

| Part | What it is | Why |
|---|---|---|
| **Colour** | 2-D histogram of Lab **a\*/b\*** chroma, 64×64 bins, Gaussian-smoothed | Lightness L\* is dropped, so shading, highlights and shadow move the descriptor very little. Lab chroma stays stable for dark pixels. HSV hue does not: it turns to noise on the shadowed apples. Smoothing the histogram tolerates small white-balance drift. Grey, white and black pixels (chroma < 14) are ignored, which removes the bowl, the napkin and the highlights. |
| **Texture** | Fine-scale texture energy: std of a difference of Gaussians (σ 0.8 vs 2.0), divided by mean brightness | Fruit skin is smooth at this scale. Knitwear, grass and wood grain are not. |
| **Size** | Equivalent radius of the exemplar box | Gives a scale prior for the search. |

### 2. Searching the image

1. **Back-projection.** Every pixel is scored by how likely its chroma is under each product's colour histogram. Scores are normalised so a typical exemplar pixel scores 1, giving one *likelihood map* per product.
2. **Closing.** A small morphological closing fills colourless holes such as highlights, stickers and stems.
3. **Sliding window as convolution.** For radii from 0.45× to 1.4× the exemplar radius (7 scales), the code computes
   `score(x, r) = mean(L inside disc r) − 0.5 · mean(L in ring r…1.35r)`.
   That is a dense sliding window, done as two `filter2D` calls per scale on a 320 px grid. The **centre-surround** term does two jobs. It makes the score peak at the object's real size, and it keeps two *touching* fruits of the same kind as two separate peaks, because each one's neighbour falls in the other's ring.
4. **Peaks and NMS.** Local maxima above 0.30 become candidate circles. Circle-overlap NMS runs across products, so one physical object gets one label.

### 3. Deciding what counts as a match

Each candidate disc is described with the same descriptor and compared with every exemplar:

- The colour distance is the **Bhattacharyya distance to the *nearest* exemplar** of each product. Exemplars are not averaged here, so a red apple is compared with the red exemplar and not with a red/yellow blend.
- A candidate is **accepted** only if all three of these hold:
  1. the best distance is ≤ 0.75 (it looks like *something* we were shown),
  2. the best distance is ≤ 0.8 × the distance to the other product (a Lowe-style ratio test: it is clearly *this* product and not the other one),
  3. its texture energy is ≤ 1.5 × that of the roughest exemplar. This is the rule that rejected the maroon sweater in the bowl photo, whose colour is close to a red apple.
- **Label** = the product of the nearest exemplar. **Score** = ½(1 − colour distance) + ½ · window score.

## Results

There are two CC BY 2.0 photos from Open Images (credits in [images/ATTRIBUTION.md](images/ATTRIBUTION.md)). Ground truth is hand-labelled in `configs/*.gt.json`. The match rule is that a detection's centre lies inside a same-label ground-truth box, each box matched once. The last-but-one column also gives the stricter box IoU ≥ 0.3 rule. Timings are the median of 7 runs on one Xeon 2.3 GHz container.

| image | exemplars | apples found / true (false hits) | oranges found / true (false hits) | precision / recall | recall at IoU≥0.3 | ms |
|---|---|---|---|---|---|---|
| fruit_bowl | 1 click per product | 5/6 (0) | 6/7 (0) | 1.00 / 0.85 | 0.62 | 71 |
| fruit_bowl | 2 clicks per product | 6/6 (2) | 6/7 (1) | 0.80 / 0.92 | 0.69 | 74 |
| fruit_bowl | 2 + 1 extra click on the red/yellow apple | 5/6 (2) | 6/7 (0) | 0.85 / 0.85 | 0.77 | 73 |
| fruit_bucket | 1 click per product | 3/7 (0) | 3/3 (0) | 1.00 / 0.60 | 0.60 | 55 |
| **fruit_bucket** | **2 clicks for apple, 1 for orange** | **7/7 (0)** | **3/3 (0)** | **1.00 / 1.00** | **1.00** | 55 |

Every annotated output and its debug panel (likelihood maps, window scores, accepted and rejected candidates) is in `out/`.

**What the numbers say:**

- **Separated produce (bucket):** with one extra click for the second apple variety, every fruit is found with nothing extra and the right label. With a single apple click (a dark red one), the four red/yellow apples are missed, because their colour is simply not in the model. They are not mislabelled; they are just not found.
- **Piled-up, half-hidden produce (bowl):** this photo is hard on purpose. It has 13 fruits, most touching, several more than half hidden, and warm light from one side that turns one orange almost apple-red. The method finds 11–12 of the 13. The errors it makes:
  - The **red/yellow apple** in the centre is between the two classes in colour. With two red apple exemplars it is called *orange*.
  - A **heavily hidden apple** shows only a crescent, and the crescent can produce two peaks, so it is counted twice.
  - Two **back-row oranges** are largely hidden behind a front one, and can merge into one big circle.

## What I tried and dropped (measured, not guessed)

- **HSV hue histograms.** The bowl's red/yellow apple and the warm-lit orange have the *same* hue (≈ 6 on OpenCV's 0–180 scale). Hue also becomes noise on dark apples. Lab a\*/b\* separated them better.
- **LBP texture histograms (riu2, P=8, R=1).** Measured on this photo, a shadowed apple's LBP histogram was *closer to the orange exemplar* than to the other apple (chi² 0.006 vs 0.053), because noise in dark regions dominates. A defocused orange looked like an apple. So texture is not used to tell apples from oranges. It is kept only as a "much rougher than anything I was shown" rejection gate.
- **Colour mask → distance transform → watershed.** This worked for separated fruit but fell apart in the bowl. Masks of hidden fruit become crescents, and per-class masks fail where the classes' colours overlap. The centre-surround window search replaced it and is simpler.
- **Background normalisation by the image's own colour histogram** (Swain & Ballard ratio). When fruit fills most of the frame, fruit colours *are* the image's most common colours, so this suppressed the targets.

## Limits and what I'd add next

- **Shape prior.** The window is a disc, so it suits round products. For bottles or cartons, swap the disc/ring kernels for a rectangle of the exemplar's aspect ratio, or add a few rotations of it. The rest of the pipeline stays the same.
- **Colour is the main cue.** Two products of the same colour (green apple vs lime) need a stronger second cue, such as edge-orientation histograms (HOG-like) of the exemplar or a shape-context match.
- **Hidden crescents.** Two possible fixes: merge same-label detections when the colour likelihood along the line between them never drops, or fit circles to the edge map (Hough) as a second candidate source.
- **On a real line:** the camera, lighting and belt are fixed, so the exemplars and thresholds are tuned once per product. A grey-card white balance at start-up would make the colour model transfer between shifts.
- **Speed.** About 70% of the time is the multi-scale `filter2D`. Square windows via an integral image would cut that by about 5×. I have not measured that.

## Files

```
fruit_finder.py     the method (descriptor, search, match, drawing, CLI)
evaluate.py         precision / recall against hand-labelled boxes
benchmark.py        runs every config in configs/, writes out/ and the table above
configs/            exemplar boxes per image (*.vN.json) and ground truth (*.gt.json)
images/             input photos + ATTRIBUTION.md
out/                annotated results, debug panels, detection JSON
```
