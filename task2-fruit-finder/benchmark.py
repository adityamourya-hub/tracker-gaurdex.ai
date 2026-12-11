"""Run every exemplar configuration in configs/ and score it against the hand labels.

    python benchmark.py            -> prints a markdown table, writes out/benchmark.json
"""
import glob
import json
import os

import cv2
import numpy as np

from evaluate import evaluate
from fruit_finder import ExemplarFinder, draw, debug_panel

os.makedirs("out", exist_ok=True)
rows = []
for cfg_path in sorted(glob.glob("configs/*.v*.json")):
    stem = os.path.basename(cfg_path).split(".")[0]
    variant = os.path.basename(cfg_path).split(".")[1]
    cfg = json.load(open(cfg_path))
    ex = {k: [tuple(b) for b in v] for k, v in cfg["exemplars"].items()}
    img = cv2.imread(f"images/{stem}.jpg")
    f = ExemplarFinder()
    times = []
    for _ in range(7):
        dets = f.find(img, ex)
        times.append(f.timings["total"])
    tag = f"{stem}.{variant}"
    cv2.imwrite(f"out/{tag}.jpg", draw(img, dets, ex, title=stem), [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(f"out/{tag}_debug.jpg", debug_panel(img, f), [cv2.IMWRITE_JPEG_QUALITY, 85])
    det_json = f"out/{tag}.json"
    from dataclasses import asdict
    json.dump({"image": stem, "config": cfg, "detections": [asdict(d) for d in dets],
               "candidates": f.debug["candidates"], "stage_ms": f.timings}, open(det_json, "w"), indent=2)
    res, errs = evaluate(det_json, f"configs/{stem}.gt.json", rule="centre")
    res_iou, _ = evaluate(det_json, f"configs/{stem}.gt.json", rule="iou", thr=0.3)
    rows.append(dict(image=stem, variant=variant, config=cfg["name"], clicks=sum(len(v) for v in ex.values()),
                     result=res, result_iou=res_iou, errors=errs, median_ms=float(np.median(times))))

print("| image | exemplars | apples found / true (FP) | oranges found / true (FP) | P / R (centre rule) | R at IoU>=0.3 | ms |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    a, o = r["result"]["apple"], r["result"]["orange"]
    tp = a["tp"] + o["tp"]; fp = a["fp"] + o["fp"]; gt = a["gt"] + o["gt"]
    tpi = r["result_iou"]["apple"]["tp"] + r["result_iou"]["orange"]["tp"]
    print(f"| {r['image']} | {r['config']} | {a['tp']}/{a['gt']} ({a['fp']}) | {o['tp']}/{o['gt']} ({o['fp']}) "
          f"| {tp / max(tp + fp, 1):.2f} / {tp / gt:.2f} | {tpi / gt:.2f} | {r['median_ms']:.0f} |")
json.dump(rows, open("out/benchmark.json", "w"), indent=2)
for r in rows:
    if r["errors"]:
        print(f"\n{r['image']} / {r['config']}:")
        for e in r["errors"]:
            print("  ", e)
