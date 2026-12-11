"""One-shot, training-free instance finder (classical computer vision only).

Scenario: a new product shows up on the line tomorrow. No labelled data, no time to
train a detector. An operator draws ONE box (or two, if the product varies a lot)
around an example of each product: the "exemplar". From that we build a hand-crafted
appearance model and search the image for every other instance.

No learned weights of any kind: OpenCV + NumPy only.

  1. DESCRIBE  every exemplar region
       colour  : 2-D Lab a*b* chroma histogram (lightness dropped -> shading tolerant)
       texture : fine-scale texture energy (DoG std / mean brightness)
       size    : equivalent radius -> scale prior for the search
  2. SEARCH    the image
       a. back-project the colour model -> per-pixel likelihood map per product
       b. close small colourless holes (specular highlights, stickers, stems)
       c. multi-scale sliding window, done as convolutions with a disc and a ring
          kernel:  score(x, r) = mean(L in disc r) - w * mean(L in ring r..1.35r)
          The centre-surround term makes the score peak at the right size and keeps
          two touching instances as two separate peaks.
       d. local maxima of the score -> candidate circles; circle-overlap NMS
  3. MATCH     each candidate
       - describe the candidate disc with the same descriptor
       - nearest-exemplar Bhattacharyya distance per product
       - accept if  best distance < abs threshold
                and best < ratio * second best      (Lowe-style ratio test)
                and texture energy is not far above the roughest exemplar's
       - label = product of the nearest exemplar
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Params:
    work_size: int = 640            # long side of the image the descriptors are computed on
    search_size: int = 320          # long side of the image the window search runs on
    ab_bins: int = 64               # bins per axis of the a*b* chroma histogram (4 units each)
    hist_blur: int = 7              # Gaussian smoothing of that histogram, in bins
    min_chroma: float = 14.0        # grey / white pixels carry no colour evidence
    min_light: int = 20             # ... nor do near-black pixels
    like_ref: float = 0.5           # pixel likelihood saturates at this * median exemplar likelihood
    close_frac: float = 0.15        # closing size (fraction of exemplar radius) to fill highlights
    scales: tuple = (0.45, 0.55, 0.7, 0.85, 1.0, 1.2, 1.4)  # searched radii, relative to the exemplar's
    ring_out: float = 1.35          # outer radius of the surround ring, relative to r
    surround_w: float = 0.5         # weight of the surround term
    scale_gamma: float = 0.3        # score *= (r / r_exemplar) ** gamma (prefer the larger of ties)
    window_thresh: float = 0.30     # minimum window score for a candidate
    peak_window_frac: float = 0.8   # local-max window, relative to the smallest searched radius
    nms_overlap: float = 0.35       # drop a candidate if this fraction of the smaller circle overlaps a kept one
    match_thresh: float = 0.75      # max Bhattacharyya distance to the nearest exemplar
    ratio_test: float = 0.80        # best distance must be < ratio * distance to the other product
    texture_ratio: float = 1.5      # reject if texture energy > k x the roughest exemplar


# --------------------------------------------------------------------------------------
# Region descriptors
# --------------------------------------------------------------------------------------


@dataclass
class Descriptor:
    ab_hist: np.ndarray   # (ab_bins, ab_bins) float32 chroma histogram, sums to 1
    texture: float        # fine-scale texture energy
    radius: float         # equivalent radius in px (work scale)


class Describer:
    """Colour + texture descriptors for arbitrary masked regions of one image.

    Lab chroma (a*, b*) is used instead of HSV hue: it is perceptually uniform and does
    not turn into noise for dark pixels (shadowed apples). Lightness L* is dropped so
    shading and highlights move the descriptor as little as possible.
    """

    def __init__(self, bgr: np.ndarray, p: Params):
        self.p = p
        self.lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        a = self.lab[..., 1].astype(np.int32)
        b = self.lab[..., 2].astype(np.int32)
        q = 256 // p.ab_bins
        self.ai, self.bi = a // q, b // q  # histogram bin of every pixel (for back-projection)
        chroma = np.hypot(a - 128, b - 128)
        self.valid = ((chroma >= p.min_chroma) & (self.lab[..., 0] >= p.min_light)).astype(np.uint8)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.dog = cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 2.0)
        self.gray = g

    def ab_hist(self, mask: np.ndarray) -> np.ndarray:
        m = (self.valid & (mask > 0)).astype(np.uint8)
        h = cv2.calcHist([self.lab], [1, 2], m, [self.p.ab_bins] * 2, [0, 256, 0, 256])
        h = cv2.GaussianBlur(h, (self.p.hist_blur,) * 2, 0)  # tolerate white-balance / lighting drift
        return (h / max(float(h.sum()), 1e-6)).astype(np.float32)

    def texture(self, mask: np.ndarray) -> float:
        m = mask > 0
        return float(np.std(self.dog[m]) / max(float(np.mean(self.gray[m])), 1.0) * 100)

    def describe(self, mask: np.ndarray) -> Descriptor:
        area = float((mask > 0).sum())
        return Descriptor(self.ab_hist(mask), self.texture(mask), float(np.sqrt(area / np.pi)))

    def backproject(self, hist: np.ndarray) -> np.ndarray:
        return hist[self.ai, self.bi]


def bhattacharyya(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def ellipse_mask(shape, box, shrink=0.85) -> np.ndarray:
    x, y, w, h = box
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(x + w / 2), int(y + h / 2)), (max(1, int(w / 2 * shrink)), max(1, int(h / 2 * shrink))),
                0, 0, 360, 1, -1)
    return m


def disc_ring_kernels(r: float, ring_out: float):
    R = int(np.ceil(r * ring_out)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(xx, yy)
    disc = (d <= r).astype(np.float32)
    ring = ((d > r) & (d <= r * ring_out)).astype(np.float32)
    return disc / disc.sum(), ring / max(float(ring.sum()), 1.0)


def circle_overlap(a, b) -> float:
    """Intersection area of two circles (x, y, r), divided by the area of the smaller one."""
    (x1, y1, r1), (x2, y2, r2) = a, b
    d = float(np.hypot(x1 - x2, y1 - y2))
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0
    a1 = r1 * r1 * np.arccos(np.clip((d * d + r1 * r1 - r2 * r2) / (2 * d * r1), -1, 1))
    a2 = r2 * r2 * np.arccos(np.clip((d * d + r2 * r2 - r1 * r1) / (2 * d * r2), -1, 1))
    a3 = 0.5 * np.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return float((a1 + a2 - a3) / (np.pi * min(r1, r2) ** 2))


# --------------------------------------------------------------------------------------
# Finder
# --------------------------------------------------------------------------------------


@dataclass
class Detection:
    label: str
    centre: tuple[int, int]   # original-image pixels
    radius: int
    box: Box
    score: float              # 0.5 * (1 - colour distance) + 0.5 * window score
    window_score: float
    colour_dist: dict         # nearest-exemplar Bhattacharyya distance for every product
    texture: float


class ExemplarFinder:
    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self.timings: dict[str, float] = {}
        self.debug: dict = {}

    def _lap(self, name: str):
        now = time.perf_counter()
        self.timings[name] = round((now - self._t) * 1000, 1)
        self._t = now

    def find(self, bgr_full: np.ndarray, exemplars: dict[str, list[Box]]) -> list[Detection]:
        p = self.p
        self.timings, self.debug = {}, {"candidates": []}
        self._t = time.perf_counter()

        H0, W0 = bgr_full.shape[:2]
        s = p.work_size / max(H0, W0)
        bgr = cv2.resize(bgr_full, (round(W0 * s), round(H0 * s)), interpolation=cv2.INTER_AREA)
        bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
        H, W = bgr.shape[:2]
        D = Describer(bgr, p)
        self._lap("preprocess")

        # ---- 1. DESCRIBE the exemplars ---------------------------------------------------
        labels = list(exemplars)
        ex_desc: dict[str, list[Descriptor]] = {}
        ex_mask: dict[str, np.ndarray] = {}
        for l in labels:
            m_all = np.zeros((H, W), np.uint8)
            ex_desc[l] = []
            for b in exemplars[l]:
                m = ellipse_mask((H, W), tuple(v * s for v in b))
                m_all |= m
                d = D.describe(m)
                d.radius = float(np.sqrt(b[2] * b[3]) * s / 2)
                ex_desc[l].append(d)
            ex_mask[l] = m_all
        radius = {l: float(np.mean([d.radius for d in ex_desc[l]])) for l in labels}
        max_tex = max(d.texture for l in labels for d in ex_desc[l])
        self.exemplar_descriptors = ex_desc
        self._lap("describe_exemplars")

        # ---- 2a/b. colour likelihood maps ------------------------------------------------
        likes = {}
        for l in labels:
            pooled = np.mean([d.ab_hist for d in ex_desc[l]], 0).astype(np.float32)
            bp = D.backproject(pooled)
            ref = float(np.median(bp[(ex_mask[l] > 0) & (D.valid > 0)]))
            q = np.clip(bp / (ref * p.like_ref + 1e-9), 0, 1) * D.valid
            k = max(3, int(radius[l] * p.close_frac) | 1)
            q = cv2.morphologyEx(q.astype(np.float32), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            likes[l] = q
            self.debug[f"L({l})"] = q
        self._lap("likelihood")

        # ---- 2c/d. multi-scale centre-surround window search (on a smaller grid) ----------
        ss = p.search_size / p.work_size
        hs, ws = round(H * ss), round(W * ss)
        cands = []  # (score, x, y, r, label) in work-image pixels
        for l in labels:
            q = cv2.resize(likes[l], (ws, hs), interpolation=cv2.INTER_AREA)
            r0 = radius[l] * ss
            best = np.full((hs, ws), -1.0, np.float32)
            best_r = np.zeros((hs, ws), np.float32)
            for f in p.scales:
                disc, ring = disc_ring_kernels(r0 * f, p.ring_out)
                sc = cv2.filter2D(q, -1, disc, borderType=cv2.BORDER_CONSTANT) \
                    - p.surround_w * cv2.filter2D(q, -1, ring, borderType=cv2.BORDER_CONSTANT)
                sc *= f ** p.scale_gamma
                upd = sc > best
                best[upd] = sc[upd]
                best_r[upd] = r0 * f
            self.debug[f"S({l})"] = cv2.resize(best, (W, H))
            win = max(3, int(r0 * p.scales[0] * p.peak_window_frac) * 2 + 1)
            peak = (best >= cv2.dilate(best, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))) - 1e-6) \
                & (best >= p.window_thresh)
            for y, x in zip(*np.nonzero(peak)):
                cands.append((float(best[y, x]), (x + 0.5) / ss, (y + 0.5) / ss, float(best_r[y, x]) / ss, l))
        cands.sort(key=lambda c: -c[0])
        kept = []
        for c in cands:  # circle NMS across products: one physical object gets one label
            if all(circle_overlap(c[1:4], k[1:4]) < p.nms_overlap for k in kept):
                kept.append(c)
        self._lap("search")

        # ---- 3. MATCH decision -----------------------------------------------------------
        dets: list[Detection] = []
        inv = 1 / s
        for wscore, x, y, r, _ in kept:
            reg = np.zeros((H, W), np.uint8)
            cv2.circle(reg, (int(x), int(y)), max(2, int(r * 0.8)), 1, -1)
            d = D.describe(reg)
            # nearest exemplar per product: a red apple is compared with the red exemplar,
            # not with a red/yellow blend of both apple exemplars
            cd = {l: min(bhattacharyya(d.ab_hist, e.ab_hist) for e in ex_desc[l]) for l in labels}
            order = sorted(cd, key=cd.get)
            label = order[0]
            second = cd[order[1]] if len(order) > 1 else 1.0
            # texture gate: reject regions much rougher than anything the operator showed us
            # (knitwear, grass, wood grain). One-sided: smooth/defocused fruit is fine.
            tex_ok = d.texture <= p.texture_ratio * max_tex
            ok = cd[label] <= p.match_thresh and cd[label] <= p.ratio_test * second and tex_ok
            self.debug["candidates"].append(dict(
                centre=(int(x * inv), int(y * inv)), r=int(r * inv), window_score=round(wscore, 3),
                label=label, colour_dist={k: round(v, 3) for k, v in cd.items()},
                texture=round(d.texture, 2), texture_ok=bool(tex_ok), accepted=bool(ok)))
            if not ok:
                continue
            cx, cy, R = int(x * inv), int(y * inv), int(r * inv)
            dets.append(Detection(
                label=label, centre=(cx, cy), radius=R, box=(cx - R, cy - R, 2 * R, 2 * R),
                score=round(0.5 * (1 - cd[label]) + 0.5 * min(1.0, wscore), 3),
                window_score=round(wscore, 3), colour_dist={k: round(v, 3) for k, v in cd.items()},
                texture=round(d.texture, 2)))
        dets.sort(key=lambda d: -d.score)
        self._lap("match")
        self.timings["total"] = round(sum(v for k, v in self.timings.items()), 1)
        return dets


# --------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------

COLOURS = {"apple": (40, 40, 220), "orange": (0, 150, 255)}


def draw(bgr: np.ndarray, dets: list[Detection], exemplars: dict | None = None, title: str = "") -> np.ndarray:
    out = bgr.copy()
    th = max(2, round(max(out.shape[:2]) / 400))
    fs = max(out.shape[:2]) / 1500
    if exemplars:
        for lab, boxes in exemplars.items():
            for (x, y, w, h) in boxes:
                cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 0), 1, cv2.LINE_AA)
    counts: dict[str, int] = {}
    for d in sorted(dets, key=lambda d: (d.label, d.centre[1], d.centre[0])):
        counts[d.label] = counts.get(d.label, 0) + 1
        col = COLOURS.get(d.label, (0, 200, 0))
        cv2.circle(out, d.centre, d.radius, col, th + 1, cv2.LINE_AA)
        txt = f"{d.label} {counts[d.label]}  {d.score:.2f}"
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        tx, ty = d.centre[0] - tw // 2, d.centre[1] + tht // 2
        cv2.rectangle(out, (tx - 5, ty - tht - 6), (tx + tw + 5, ty + 7), col, -1)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    banner = (title + "   " if title else "") + "   ".join(f"{k}s: {v}" for k, v in sorted(counts.items()))
    (tw, tht), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, th)
    cv2.rectangle(out, (0, 0), (tw + 24, tht + 24), (0, 0, 0), -1)
    cv2.putText(out, banner, (12, tht + 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (255, 255, 255), th, cv2.LINE_AA)
    if exemplars:
        note = "thin cyan boxes = exemplars given by the operator"
        cv2.putText(out, note, (12, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 255, 0),
                    max(1, th - 1), cv2.LINE_AA)
    return out


def debug_panel(img: np.ndarray, f: ExemplarFinder) -> np.ndarray:
    tiles = []
    for name, q in f.debug.items():
        if isinstance(q, np.ndarray):
            v = cv2.applyColorMap((np.clip(q, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            tiles.append((name + (" colour likelihood" if name[0] == "L" else " window score"), v))
    h, w = tiles[0][1].shape[:2]
    over = cv2.resize(img, (w, h))
    sc = w / img.shape[1]
    for c in f.debug["candidates"]:
        col = (0, 255, 0) if c["accepted"] else (0, 0, 255)
        cx, cy = int(c["centre"][0] * sc), int(c["centre"][1] * sc)
        cv2.circle(over, (cx, cy), int(c["r"] * sc), col, 2, cv2.LINE_AA)
        cv2.putText(over, f'{c["window_score"]:.2f}', (cx - 15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                    cv2.LINE_AA)
    tiles.append(("candidates (green = accepted, red = rejected)", over))
    out = []
    for name, t in tiles:
        t = t.copy()
        cv2.rectangle(t, (0, 0), (t.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(t, name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(t)
    while len(out) % 2:
        out.append(np.zeros_like(out[0]))
    return np.vstack([np.hstack(out[i:i + 2]) for i in range(0, len(out), 2)])


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def load_exemplars(config: str | None, cli: list[str]) -> dict[str, list[Box]]:
    ex: dict[str, list[Box]] = {}
    if config:
        ex = {k: [tuple(b) for b in v] for k, v in json.load(open(config))["exemplars"].items()}
    for item in cli:
        label, rest = item.split(":", 1)
        ex.setdefault(label, []).append(tuple(int(v) for v in rest.split(",")))
    return ex


def main():
    ap = argparse.ArgumentParser(description="Find every instance of each exemplar product (classical CV).")
    ap.add_argument("image")
    ap.add_argument("--exemplar", action="append", default=[], help="label:x,y,w,h in image pixels (repeatable)")
    ap.add_argument("--config", help="JSON file: {\"exemplars\": {label: [[x, y, w, h], ...]}}")
    ap.add_argument("--out", default="annotated.jpg")
    ap.add_argument("--json", help="write detections + timings here")
    ap.add_argument("--debug", help="write a debug panel (likelihood maps, window scores, candidates) here")
    ap.add_argument("--pick", nargs="+", metavar="LABEL",
                    help="draw exemplar boxes with the mouse, e.g. --pick apple orange (needs a desktop OpenCV build)")
    ap.add_argument("--runs", type=int, default=5, help="timed runs (median reported)")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        ap.error(f"cannot read {a.image}")
    exemplars = load_exemplars(a.config, a.exemplar)
    for label in a.pick or []:
        # drag a box, ENTER/SPACE to confirm it, drag another for a second exemplar, ESC when done
        boxes = cv2.selectROIs(f"exemplar(s) for '{label}': drag, ENTER to add, ESC to finish", img, False)
        exemplars.setdefault(label, []).extend(tuple(int(v) for v in b) for b in boxes)
        cv2.destroyAllWindows()
    if a.pick:
        print("exemplars:", json.dumps({"exemplars": exemplars}))
    if not exemplars:
        ap.error("give at least one --exemplar, --config or --pick")

    f = ExemplarFinder()
    times = []
    for _ in range(max(1, a.runs)):
        dets = f.find(img, exemplars)
        times.append(f.timings["total"])
    counts = {l: sum(d.label == l for d in dets) for l in exemplars}
    cv2.imwrite(a.out, draw(img, dets, exemplars, title=Path(a.image).stem), [cv2.IMWRITE_JPEG_QUALITY, 92])
    report = {"image": a.image, "counts": counts, "median_ms": float(np.median(times)), "stage_ms": f.timings}
    print(json.dumps(report, indent=2))
    if a.json:
        report.update(exemplars=exemplars, detections=[asdict(d) for d in dets], candidates=f.debug["candidates"])
        json.dump(report, open(a.json, "w"), indent=2)
    if a.debug:
        cv2.imwrite(a.debug, debug_panel(img, f), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
