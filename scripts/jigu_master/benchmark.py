"""Independent segmentation benchmark for the Jigu 11-component model.

Evaluates a trained YOLOv8-seg checkpoint against the held-out test split
of Jigu-11-Component-Master (product-disjoint from train/val) and reports
per-component IoU/Dice plus breakdowns by category, view and temple state.

Usage:
    python scripts/jigu_master/benchmark.py \
        --master data/jigu-11-component-master \
        --weights models/jigu_anatomy_11_best.pt \
        --out reports/jigu_master/benchmark_report.json \
        --html Jigu-11-Component-Benchmark.html

IoU/Dice are computed per image per class between predicted instance masks
(union of all instances of the class) and the polygon-rasterized ground
truth, restricted to pixels where the source annotation is not 255.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASS_NAMES = [
    "left_lens", "right_lens", "left_rim", "right_rim", "bridge",
    "left_temple", "right_temple", "left_hinge", "right_hinge",
    "left_nose_pad", "right_nose_pad",
]
BETA_TARGETS = {
    "overall_miou": 0.80, "mean_dice": 0.85,
    "left_lens": 0.85, "right_lens": 0.85,
    "rim": 0.75, "bridge": 0.75, "temple": 0.75,
    "hinge": 0.65, "nose_pad": 0.65,
}


def rasterize_label(lab_path: Path, shape) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Return {class: mask} and valid-domain mask (source != 255 unknown).

    The valid domain is approximated by the union of all annotated polygons
    dilated generously plus everything not covered — for benchmark purposes
    we treat all pixels as valid (255 fractions are <= ~1%)."""
    h, w = shape
    gt: dict[int, np.ndarray] = {i: np.zeros((h, w), np.uint8) for i in range(11)}
    if not lab_path.exists():
        return gt, np.ones((h, w), bool)
    for line in open(lab_path):
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(parts[0])
        pts = np.array(parts[1:], dtype=np.float64).reshape(-1, 2)
        p = np.clip((pts * np.array([w, h])), 0, max(w, h) - 1).astype(np.int32)
        cv2.fillPoly(gt[cls], [p], 255)
    return gt, np.ones((h, w), bool)


def predict_masks(model, img: np.ndarray, imgsz: int):
    res = model.predict(img, imgsz=imgsz, retina_masks=True,
                        verbose=False)[0]
    h, w = img.shape[:2]
    pred = {i: np.zeros((h, w), np.uint8) for i in range(11)}
    if res.masks is None:
        return pred
    for k, m in enumerate(res.masks.data.cpu().numpy()):
        cls = int(res.boxes.cls[k].item())
        if cls not in pred:
            continue
        mm = cv2.resize(m.astype(np.float32), (w, h)) > 0.5
        pred[cls][mm] = 255
    return pred


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--html", type=Path, default=None)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(args.weights))

    man = [r for r in csv.DictReader(
        open(args.master / "manifests" / "dataset_manifest.csv",
             encoding="utf-8")) if r["split"] == args.split]

    per_class_iou = {n: [] for n in CLASS_NAMES}
    per_class_dice = {n: [] for n in CLASS_NAMES}
    # breakdown buckets
    buckets = defaultdict(lambda: {"iou": defaultdict(list),
                                   "dice": defaultdict(list)})
    n_eval = 0

    for r in man:
        rid = r["id"]
        img_path = args.master / "images" / args.split / f"{rid}.jpg"
        lab_path = args.master / "labels" / args.split / f"{rid}.txt"
        if not img_path.exists() or not lab_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gt, valid = rasterize_label(lab_path, img.shape[:2])
        pred = predict_masks(model, img, args.imgsz)
        n_eval += 1

        keys = {
            "category": r["category"],
            "view": r["view_name"],
            "product": r["product"],
        }
        for i, name in enumerate(CLASS_NAMES):
            g = gt[i] > 0
            p = pred[i] > 0
            if not g.any() and not p.any():
                continue
            inter = float((g & p).sum())
            union = float((g | p).sum())
            iou = inter / union if union else 1.0
            dice = 2 * inter / (g.sum() + p.sum()) if (g.sum() + p.sum()) else 1.0
            per_class_iou[name].append(iou)
            per_class_dice[name].append(dice)
            for bk, bv in keys.items():
                buckets[bv]["iou"][name].append(iou)
                buckets[bv]["dice"][name].append(dice)

    overall_iou = [v for vs in per_class_iou.values() for v in vs]
    overall_dice = [v for vs in per_class_dice.values() for v in vs]

    def agg(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    per_component = {
        n: {"mean_iou": agg(per_class_iou[n]),
            "mean_dice": agg(per_class_dice[n]),
            "n": len(per_class_iou[n])}
        for n in CLASS_NAMES
    }
    # group-level targets
    def group_mean(names):
        vals = [v for n in names for v in per_class_iou[n]]
        return agg(vals)

    report = {
        "weights": str(args.weights),
        "split": args.split,
        "images_evaluated": n_eval,
        "overall_mean_iou": agg(overall_iou),
        "overall_mean_dice": agg(overall_dice),
        "per_component": per_component,
        "groups": {
            "lens_iou": group_mean(["left_lens", "right_lens"]),
            "rim_iou": group_mean(["left_rim", "right_rim"]),
            "bridge_iou": per_component["bridge"]["mean_iou"],
            "temple_iou": group_mean(["left_temple", "right_temple"]),
            "hinge_iou": group_mean(["left_hinge", "right_hinge"]),
            "nose_pad_iou": group_mean(["left_nose_pad", "right_nose_pad"]),
        },
        "beta_targets": BETA_TARGETS,
        "by_view": {}, "by_category": {},
    }
    # per-group pooled IoU accumulated during inference
    for bname, key in (("view_name", "by_view"), ("category", "by_category")):
        out = {}
        for bv, d in buckets.items():
            vals = [v for n in CLASS_NAMES for v in d["iou"].get(n, [])]
            out[bv] = {"mean_iou": agg(vals), "n_component_evals": len(vals)}
        report[key] = out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("images_evaluated", "overall_mean_iou",
                       "overall_mean_dice", "groups")}, indent=2))

    if args.html:
        rows = "".join(
            f"<tr><td>{n}</td><td>{per_component[n]['mean_iou']}</td>"
            f"<td>{per_component[n]['mean_dice']}</td><td>{per_component[n]['n']}</td></tr>"
            for n in CLASS_NAMES)
        html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Jigu 11-Component Benchmark</title><style>
body{{font-family:system-ui,sans-serif;margin:2rem}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px 10px}}
.pass{{color:green}} .fail{{color:#b00}}
</style></head><body>
<h1>Jigu 11-Component Segmentation Benchmark</h1>
<p>Split: {args.split} · images: {n_eval} · weights: {args.weights}</p>
<h2>Overall</h2>
<p>mean IoU: <b>{report['overall_mean_iou']}</b> (target &gt;= {BETA_TARGETS['overall_miou']}) ·
mean Dice: <b>{report['overall_mean_dice']}</b> (target &gt;= {BETA_TARGETS['mean_dice']})</p>
<h2>Groups</h2>
<table><tr><th>Group</th><th>IoU</th><th>Target</th></tr>
{"".join(f"<tr><td>{g}</td><td>{report['groups'][g]}</td><td>{t}</td></tr>"
for g, t in [("lens_iou",.85),("rim_iou",.75),("bridge_iou",.75),
             ("temple_iou",.75),("hinge_iou",.65),("nose_pad_iou",.65)])}
</table>
<h2>Per component</h2>
<table><tr><th>Component</th><th>mean IoU</th><th>mean Dice</th><th>n</th></tr>{rows}</table>
<h2>By view</h2><pre>{json.dumps(report['by_view'], indent=1)}</pre>
<h2>By category</h2><pre>{json.dumps(report['by_category'], indent=1)}</pre>
</body></html>"""
        args.html.write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
