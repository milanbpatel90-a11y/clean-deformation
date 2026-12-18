"""JIGU Task 02 — verify and consolidate the 11-component annotation set.

Reads the canonical V2 package (Jigu-V2 directory and/or repo
annotations/jigu-v2 zips), the V1 draft package (Jigu-1000-drafts /
Jigu-V2/previous), audits integrity, coverage and quality, runs a
YOLOv8-seg polygon conversion pilot, and writes deliverables under
reports/jigu_task02/.

Read-only with respect to the annotation packages. Synthetic evidence
only where noted; no model training is performed.
"""
import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DL = Path.home() / "Downloads"
V2_DIR = DL / "Jigu-V2"
DRAFTS_DIR = DL / "Jigu-1000-drafts"
REPO_ANN = ROOT / "annotations" / "jigu-v2"
OUT = ROOT / "reports" / "jigu_task02"
OUT.mkdir(parents=True, exist_ok=True)

# Canonical schema: annotation ID -> name (0 background, 255 ignore).
CLASS_NAMES = {
    1: "left_lens", 2: "right_lens", 3: "left_rim", 4: "right_rim",
    5: "bridge", 6: "left_temple", 7: "right_temple",
    8: "left_hinge", 9: "right_hinge", 10: "left_nose_pad",
    11: "right_nose_pad",
}
VALID_IDS = set(CLASS_NAMES) | {0, 255}
# YOLO class index = annotation ID - 1 (IDs 1..11 -> 0..10).
VIEW_NAMES = {"0": "front", "1": "angled", "2": "side", "3": "folded/alternate"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mask_array(path):
    with Image.open(path) as im:
        return np.array(im)


def main():
    report = {"checks": {}, "errors": []}
    rows = load_index(V2_DIR / "Jigu-V2-index.csv")
    report["checks"]["index_rows"] = len(rows)
    if len(rows) != 1000:
        report["errors"].append(f"index has {len(rows)} rows, expected 1000")

    # ---------- Phase A: package/version comparison ----------
    masks_dir = V2_DIR / "masks"
    prev_dir = V2_DIR / "previous"
    drafts_masks = DRAFTS_DIR / "masks"
    ids = [r["id"] for r in rows]
    idx_by_id = {r["id"]: r for r in rows}

    ver = {"v2_files": 0, "prev_files": 0, "draft_files": 0,
           "v2_hash_ok": 0, "v2_hash_bad": [], "prev_hash_ok": 0,
           "prev_hash_bad": [], "draft_eq_prev": 0, "draft_ne_prev": 0,
           "draft_hash_eq_prev_index": 0}
    for rid in ids:
        p = masks_dir / f"{rid}.png"
        pp = prev_dir / f"{rid}.png"
        dp = drafts_masks / f"{rid}.png"
        row = idx_by_id[rid]
        if p.exists():
            ver["v2_files"] += 1
            if sha256_file(p) == row["mask_sha256"]:
                ver["v2_hash_ok"] += 1
            else:
                ver["v2_hash_bad"].append(rid)
        if pp.exists():
            ver["prev_files"] += 1
            if sha256_file(pp) == row["previous_mask_sha256"]:
                ver["prev_hash_ok"] += 1
            else:
                ver["prev_hash_bad"].append(rid)
        if dp.exists():
            ver["draft_files"] += 1
            if sha256_file(dp) == row["previous_mask_sha256"]:
                ver["draft_hash_eq_prev_index"] += 1
            if pp.exists() and sha256_file(dp) == sha256_file(pp):
                ver["draft_eq_prev"] += 1
            else:
                ver["draft_ne_prev"] += 1
    report["checks"]["version_comparison"] = ver

    # Repo zips vs V2 dir spot/full check via verify.py already exists;
    # confirm repo index.csv is identical to V2 index.
    repo_index = REPO_ANN / "index.csv"
    if repo_index.exists():
        same = repo_index.read_bytes() == (V2_DIR / "Jigu-V2-index.csv").read_bytes()
        report["checks"]["repo_index_identical"] = same

    # ---------- Phase B: integrity ----------
    integ = {"unique_ids": len(set(ids)), "dim_mismatch": [],
             "invalid_class_ids": Counter(), "empty_masks": [],
             "image_hash_ok": 0, "image_hash_bad": [],
             "dup_source_sha": [], "dup_images_across_splits": []}
    src_seen = {}
    masks_cache = {}
    for r in rows:
        rid = r["id"]
        arr = mask_array(masks_dir / f"{rid}.png")
        masks_cache[rid] = arr
        if arr.shape != (int(r["height"]), int(r["width"])):
            integ["dim_mismatch"].append(rid)
        vals = set(np.unique(arr).tolist())
        bad = vals - VALID_IDS
        for b in bad:
            integ["invalid_class_ids"][str(b)] += 1
        if not (arr > 0).any() and not (arr == 255).any():
            integ["empty_masks"].append(rid)
        img = V2_DIR / "images" / f"{rid}.jpg"
        if img.exists():
            if sha256_file(img) == r["source_sha256"]:
                integ["image_hash_ok"] += 1
            else:
                integ["image_hash_bad"].append(rid)
        s = r["source_sha256"]
        if s in src_seen and src_seen[s] != r["product"]:
            integ["dup_source_sha"].append((s[:12], src_seen[s], r["product"]))
        src_seen.setdefault(s, r["product"])
    # image-level duplicates across splits (same sha, different row)
    by_sha = defaultdict(list)
    for r in rows:
        by_sha[r["source_sha256"]].append(r)
    for s, rs in by_sha.items():
        if len(rs) > 1:
            splits = {x["split"] for x in rs}
            if len(splits) > 1:
                integ["dup_images_across_splits"].append(
                    [(x["id"], x["product"], x["split"]) for x in rs])
    integ["invalid_class_ids"] = dict(integ["invalid_class_ids"])
    report["checks"]["integrity"] = integ

    # ---------- Phase C: split/product integrity ----------
    prod_split = defaultdict(set)
    for r in rows:
        prod_split[r["product"]].add(r["split"])
    leakage = {p: sorted(s) for p, s in prod_split.items() if len(s) > 1}
    split_products = {s: len({r["product"] for r in rows if r["split"] == s})
                      for s in ("train", "val", "test")}
    split_rows = Counter(r["split"] for r in rows)
    report["checks"]["splits"] = {
        "rows": dict(split_rows), "products": split_products,
        "product_split_leakage": leakage,
        "expected": {"train": (175, 700), "val": (37, 148), "test": (38, 152)},
    }

    # ---------- Phase D: coverage & quality audit ----------
    comp_pixels = Counter()
    comp_present = Counter()
    per_view_comp = defaultdict(Counter)   # view -> comp -> present count
    small_comp = []   # components < 200 px (suspect)
    absent_expected = []  # view-expected components missing entirely
    unknown_rows = []
    for r in rows:
        rid = r["id"]
        arr = masks_cache[rid]
        view = r["view"]
        counts = Counter(arr.flatten().tolist())
        nz = sum(v for k, v in counts.items() if k not in (0,))
        for cid in CLASS_NAMES:
            px = int(counts.get(cid, 0))
            comp_pixels[cid] += px
            if px > 0:
                comp_present[cid] += 1
                per_view_comp[view][cid] += 1
                if px < 200:
                    small_comp.append((rid, CLASS_NAMES[cid], px))
        # expected components per view (heuristic, for triage only)
        expected = {0: [1, 2, 3, 4, 5], 1: [1, 2, 3, 4, 5, 6, 7],
                    2: [6, 7, 8, 9], 3: [1, 2, 3, 4, 5]}
        missing = [CLASS_NAMES[c] for c in expected.get(view, [])
                   if counts.get(c, 0) == 0]
        if missing:
            absent_expected.append({"id": rid, "view": view,
                                    "category": r["category"],
                                    "missing": missing,
                                    "flags": r["flags"]})
        up = float(r["unknown_pct"] or 0)
        if up > 0:
            unknown_rows.append({"id": rid, "unknown_pct": up})
    coverage = {
        "component_pixels_total": {CLASS_NAMES[c]: comp_pixels[c]
                                   for c in CLASS_NAMES},
        "component_present_images": {CLASS_NAMES[c]: comp_present[c]
                                     for c in CLASS_NAMES},
        "present_by_view": {VIEW_NAMES[v]: {CLASS_NAMES[c]: n
                                            for c, n in sorted(vc.items())}
                            for v, vc in sorted(per_view_comp.items())},
        "tiny_components_lt200px": len(small_comp),
        "tiny_component_examples": small_comp[:25],
        "missing_view_expected_examples": absent_expected[:60],
        "missing_view_expected_count": len(absent_expected),
        "rows_with_unknown_255": len(unknown_rows),
        "unknown_pct_max": max((u["unknown_pct"] for u in unknown_rows),
                               default=0.0),
        "flag_counts": dict(Counter(
            f for r in rows for f in r["flags"].split("|") if f)),
        "source_status": dict(Counter(r["source_status"] for r in rows)),
        "draft_status": dict(Counter(r["draft_status"] for r in rows)),
    }
    (OUT / "coverage_report.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")
    report["checks"]["coverage_summary"] = {
        "present_images": {CLASS_NAMES[c]: comp_present[c]
                           for c in CLASS_NAMES},
        "missing_expected_count": len(absent_expected),
    }

    # ---------- unresolved / needs-correction list ----------
    needs = []
    for r in rows:
        rid = r["id"]
        reasons = []
        if r["flags"]:
            reasons += [f"flag:{f}" for f in r["flags"].split("|") if f]
        if float(r["unknown_pct"] or 0) > 0:
            reasons.append(f"unknown_pct={r['unknown_pct']}")
        for item in absent_expected:
            if item["id"] == rid:
                reasons.append("missing:" + ",".join(item["missing"]))
        if reasons:
            needs.append({"id": rid, "product": r["product"],
                          "split": r["split"], "view": r["view"],
                          "category": r["category"],
                          "source_status": r["source_status"],
                          "reasons": reasons})
    (OUT / "unresolved_annotations.csv").write_text(
        "id,product,split,view,category,source_status,reasons\n" +
        "\n".join(f"{n['id']},{n['product']},{n['split']},{n['view']},"
                  f"{n['category']},{n['source_status']},"
                  f"{';'.join(n['reasons'])}" for n in needs),
        encoding="utf-8")
    report["checks"]["needs_correction_count"] = len(needs)

    # ---------- Phase E: YOLO conversion pilot ----------
    rng = random.Random(20261217)
    # stratified sample: 8 per view x category cell where possible
    cells = defaultdict(list)
    for r in rows:
        cells[(r["view"], r["category"])].append(r["id"])
    sample = []
    for key, lst in sorted(cells.items()):
        rng.shuffle(lst)
        sample += lst[:6]  # 8 cells x 6 = 48, covers every view x category
    sample = sample[:48]
    by_id = {r["id"]: r for r in rows}
    overlay_pick = []
    seen_views = set()
    for rid in sample:
        v = by_id[rid]["view"]
        if v not in seen_views:
            seen_views.add(v)
            overlay_pick.append(rid)
        if len(overlay_pick) >= 8:
            break

    def mask_to_yolo(arr):
        """Return list of (class_idx, polygon_pts) YOLO lines."""
        lines = []
        h, w = arr.shape
        for cid in sorted(CLASS_NAMES):
            ys, xs = np.nonzero(arr == cid)
            if len(xs) < 3:
                continue
            comp = np.zeros(arr.shape, np.uint8)
            comp[ys, xs] = 255
            contours, _ = cv2.findContours(
                comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if len(c) < 3:
                    continue
                pts = c[:, 0, :].astype(np.float64)
                pts[:, 0] /= w
                pts[:, 1] /= h
                lines.append((cid - 1, pts))
        return lines

    def rasterize_per_class(lines, shape):
        """Rasterize each class into its own binary layer.

        YOLO segmentation instances are independent masks; overlapping
        classes must not overwrite each other, so each class ID gets a
        separate layer rather than one shared label image.
        """
        h, w = shape
        layers = {}
        for cls, pts in lines:
            if cls + 1 not in layers:
                layers[cls + 1] = np.zeros(shape, np.uint8)
            p = (pts * np.array([w, h])).astype(np.int32)
            cv2.fillPoly(layers[cls + 1], [p], 255)
        return layers

    pilot = {"sample_size": len(sample), "overlay_ids": overlay_pick,
             "per_class": defaultdict(
        lambda: {"ious": [], "instances": 0, "dropped": 0,
                 "holes_lost_px": 0}), "topology": Counter()}
    for rid in sample:
        arr = masks_cache[rid]
        lines = mask_to_yolo(arr)
        layers = rasterize_per_class(lines, arr.shape)
        for cid in CLASS_NAMES:
            orig = (arr == cid)
            if not orig.any():
                continue
            rec = layers.get(cid, np.zeros(arr.shape, bool)) > 0
            inter = np.logical_and(orig, rec).sum()
            union = np.logical_or(orig, rec).sum()
            iou = inter / union if union else 1.0
            pilot["per_class"][cid]["instances"] += 1
            pilot["per_class"][cid]["ious"].append(float(iou))
            extra_px = int(np.logical_and(rec, ~orig).sum())
            pilot["per_class"][cid]["holes_lost_px"] += extra_px
            if extra_px > 0.05 * orig.sum():
                pilot["topology"]["hole_fill_defect"] += 1
        # topology stats: contours per class, degenerate drops
        h, w = arr.shape
        for cid in CLASS_NAMES:
            comp = (arr == cid).astype(np.uint8) * 255
            n, _ = cv2.connectedComponents(comp)
            if n - 1 > 1:
                pilot["topology"]["disjoint_components"] += 1
            if comp.any() and comp.sum() < 30:
                pilot["topology"]["tiny_region"] += 1
        # overlay_ids precomputed above; nothing to do per sample here

    per_class_out = {}
    for cid, d in pilot["per_class"].items():
        ious = d["ious"]
        per_class_out[CLASS_NAMES[cid]] = {
            "instances": d["instances"],
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "min_iou": round(float(np.min(ious)), 4) if ious else None,
            "p10_iou": round(float(np.percentile(ious, 10)), 4)
            if ious else None,
            "extra_pixels_from_fill": d["holes_lost_px"],
        }
    pilot_out = {
        "sample_ids": sample,
        "sample_size": len(sample),
        "overlay_ids": pilot["overlay_ids"],
        "per_component": per_class_out,
        "topology_flags": dict(pilot["topology"]),
        "note": ("YOLO polygons use external contours only; holes inside "
                 "components (e.g. lens openings inside rims) are filled "
                 "on rasterization. IoU measures conversion fidelity, not "
                 "annotation accuracy."),
    }
    (OUT / "yolo_conversion_pilot.json").write_text(
        json.dumps(pilot_out, indent=2), encoding="utf-8")
    # save pilot labels for inspection
    yolo_dir = OUT / "yolo_pilot_labels"
    yolo_dir.mkdir(exist_ok=True)
    for rid in sample:
        arr = masks_cache[rid]
        h, w = arr.shape
        with open(yolo_dir / f"{rid}.txt", "w") as f:
            for cls, pts in mask_to_yolo(arr):
                flat = " ".join(f"{v:.6f}" for xy in pts for v in xy)
                f.write(f"{cls} {flat}\n")

    # ---------- overlays for evidence ----------
    overlay_dir = OUT / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    palette = {cid: tuple(int(x) for x in np.random.default_rng(cid).integers(
        60, 255, 3)) for cid in CLASS_NAMES}
    for rid in pilot["overlay_ids"]:
        arr = masks_cache[rid]
        img = np.array(Image.open(V2_DIR / "images" / f"{rid}.jpg")
                       .convert("RGB"))
        if img.shape[:2] != arr.shape:
            img = np.array(Image.open(V2_DIR / "images" / f"{rid}.jpg")
                           .convert("RGB").resize(
                               (arr.shape[1], arr.shape[0])))
        over = img.copy()
        alpha = 0.45
        for cid, col in palette.items():
            m = arr == cid
            over[m] = (over[m] * (1 - alpha) + np.array(col) * alpha).astype(
                np.uint8)
        Image.fromarray(over).save(overlay_dir / f"{rid}_overlay.png")

    # ---------- unified manifest ----------
    manifest_path = OUT / "dataset_manifest.csv"
    fields = ["id", "product", "split", "view", "view_name", "category",
              "source_status", "draft_status", "classes", "width", "height",
              "source_sha256", "mask_sha256", "previous_mask_sha256",
              "unknown_pct", "flags", "annotation_version",
              "verification_status"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=fields)
        wcsv.writeheader()
        for r in rows:
            wcsv.writerow({
                "id": r["id"], "product": r["product"], "split": r["split"],
                "view": r["view"], "view_name": VIEW_NAMES.get(r["view"], ""),
                "category": r["category"],
                "source_status": r["source_status"],
                "draft_status": r["draft_status"], "classes": r["classes"],
                "width": r["width"], "height": r["height"],
                "source_sha256": r["source_sha256"],
                "mask_sha256": r["mask_sha256"],
                "previous_mask_sha256": r["previous_mask_sha256"],
                "unknown_pct": r["unknown_pct"], "flags": r["flags"],
                "annotation_version": "v2_proposal_unreviewed",
                "verification_status": "NOT_HUMAN_VERIFIED",
            })

    (OUT / "verification_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["checks"], indent=2)[:6000])
    print("\nPilot per-component IoU:")
    for k, v in per_class_out.items():
        print(f"  {k}: mean={v['mean_iou']} min={v['min_iou']} "
              f"n={v['instances']}")
    print(f"\nDeliverables in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
