"""Score fruit_finder detections against hand-labelled boxes.

Two matching rules (greedy, highest score first, each ground-truth box used once):
  centre : the detection's centre lies inside a ground-truth box of the SAME label
           (the right rule for "find and count every instance": boxes of half-hidden
           fruit only show the visible part, while the detector outputs a full circle)
  iou    : box IoU >= --iou with a ground-truth box of the SAME label (stricter, localisation) Detections whose centre falls
in an 'ignore' region are dropped. Prints per-class precision / recall and count error.
"""
import argparse
import json


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def evaluate(det_json, gt_json, thr=0.3, rule="centre"):
    det = json.load(open(det_json))
    gt = json.load(open(gt_json))
    labels = [k for k in gt if k not in ("note", "ignore")]
    out, errors = {}, []
    for lab in labels:
        g = [list(b) for b in gt[lab]]
        used = [False] * len(g)
        tp = fp = 0
        for d in sorted((d for d in det["detections"] if d["label"] == lab), key=lambda d: -d["score"]):
            x, y, w, h = d["box"]
            box = [x, y, x + w, y + h]
            cx, cy = d["centre"]
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in gt.get("ignore", [])):
                continue
            best, bi = -1.0, -1
            for i, b in enumerate(g):
                if used[i]:
                    continue
                if rule == "iou":
                    v = iou(box, b) if iou(box, b) >= thr else -1.0
                else:
                    inside = b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                    v = -((cx - (b[0] + b[2]) / 2) ** 2 + (cy - (b[1] + b[3]) / 2) ** 2) if inside else -1e18
                    v = v if inside else -1.0
                if v != -1.0 and (bi < 0 or v > best):
                    best, bi = v, i
            if bi >= 0:
                used[bi] = True
                tp += 1
            else:
                fp += 1
                errors.append(f"FP {lab} at centre {d['centre']} r={d['radius']}")
        fn = used.count(False)
        errors += [f"FN {lab} {b}" for b, u in zip(g, used) if not u]
        out[lab] = dict(gt=len(g), tp=tp, fp=fp, fn=fn,
                        precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(len(g), 1), 3))
    return out, errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("detections")
    ap.add_argument("ground_truth")
    ap.add_argument("--rule", choices=["centre", "iou"], default="centre")
    ap.add_argument("--iou", type=float, default=0.3)
    a = ap.parse_args()
    res, errs = evaluate(a.detections, a.ground_truth, a.iou, a.rule)
    print(json.dumps(res, indent=2))
    for e in errs:
        print(e)
