"""Jigu 11-component master dataset consolidation.

Builds ``Jigu-11-Component-Master`` from the recovered annotation packages:

- Base layer: Jigu-V2 masks (canonical 11-component schema, IDs 1-11,
  255 = unknown/ignore), verified against Jigu-V2-index.csv SHA-256 hashes.
- Human review overlays: ``jigu_v83_reviews*.json`` (status=approved) and
  ``jigu_phase2a_reviews*.json`` (status=draft) exports from Downloads. The
  newest export per image id wins. Review masks are 1000x500 label PNGs
  (channel 0 carries the V2 annotation IDs) upscaled to the source
  resolution with nearest-neighbour interpolation.
- Evidence-only comparisons (never auto-merged): V1 drafts
  (Jigu-1000-drafts / Jigu-V2/previous), Jigu-V5 fused front-view masks and
  pad-only references, V9-CUDA folded-view pad labels.

Merge policy (evidence hierarchy):
  1. v83 approved human masks override V2 wherever the reviewer supplied a
     non-255 label.
  2. phase2a draft human masks override V2 the same way but are flagged
     ``human_draft_unapproved`` for review.
  3. Everything else stays V2. Specialist pad outputs are recorded as
     agreement/conflict flags, not merged, because no independent human
     ground truth exists at scale.

Rows whose ``source_status`` marks a rejected gate are quarantined.

Outputs (under --out):
  images/<split>/<id>.jpg        hard-linked source photos
  original_masks/<id>.png        consolidated master masks
  manifests/*.csv                dataset/provenance/hash manifests
  quarantine/<id>.png            rejected annotations (+ reason in csv)
  reports/consolidation_report.json
  data/staging for the YOLO converter (labels are produced separately)
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DL = Path.home() / "Downloads"
STAGING = DL / "jigu_staging"

CLASS_NAMES = {
    1: "left_lens", 2: "right_lens", 3: "left_rim", 4: "right_rim",
    5: "bridge", 6: "left_temple", 7: "right_temple",
    8: "left_hinge", 9: "right_hinge", 10: "left_nose_pad",
    11: "right_nose_pad",
}
ANATOMY_IDS = list(range(1, 12))
VALID_IDS = set(ANATOMY_IDS) | {0, 255}
VIEW_NAMES = {"0": "front", "1": "angled", "2": "side", "3": "folded"}

# Evidence tiers (higher wins).
TIER_V2 = 3            # automated proposal, unverified
TIER_V1 = 2            # earlier automated draft
TIER_V5_PAD = 3        # specialist automated pad output
TIER_V9_PAD = 3        # specialist automated folded pad output
TIER_HUMAN_DRAFT = 4   # human-drawn but unapproved
TIER_HUMAN_APPROVED = 5
TIER_REJECTED = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_index(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def decode_review_mask(entry: dict, width: int, height: int) -> np.ndarray | None:
    """Decode a review-export mask_png_b64 to a uint8 label image.

    Review exports store an RGBA PNG whose RGB channels all carry the V2
    annotation IDs (0-11, 255) at 1000x500. Returns an array at the target
    (height, width) using nearest-neighbour upscaling.
    """
    b64 = entry.get("mask_png_b64")
    if not b64:
        return None
    try:
        raw = base64.b64decode(b64)
        im = Image.open(io.BytesIO(raw))
        arr = np.array(im)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        arr = arr.astype(np.uint8)
        if arr.shape != (height, width):
            arr = np.array(
                Image.fromarray(arr).resize((width, height), Image.Resampling.NEAREST)
            )
        return arr
    except Exception:
        return None


def load_human_reviews(downloads: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (approved, drafts) review exports keyed by image id.

    ``jigu_v83_reviews*.json`` entries with status=approved are tier-1 human
    evidence. ``jigu_phase2a_reviews*.json`` entries are human-drawn drafts
    (status=draft) kept as evidence only — they are never auto-merged because
    they are unapproved and at least two show zero lens overlap with V2
    (suspect alignment). Latest file per id wins inside each group.
    """
    approved: dict[str, dict] = {}
    drafts: dict[str, dict] = {}

    def scan(pattern: str, kind: str, target: dict[str, dict],
             want_status: str) -> None:
        files = sorted(downloads.glob(pattern), key=lambda p: p.stat().st_mtime)
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            for e in data.get("entries", []):
                rid = e.get("id")
                if not rid or not e.get("mask_png_b64"):
                    continue
                if (e.get("status") or "").lower() != want_status:
                    continue
                target[rid] = {
                    "kind": kind,
                    "status": e.get("status", ""),
                    "reviewer": e.get("reviewer", ""),
                    "entry": e,
                    "source_file": f.name,
                }

    scan("jigu_v83_reviews*.json", "v83", approved, "approved")
    scan("jigu_phase2a_reviews*.json", "phase2a", drafts, "draft")
    # An approved review supersedes a draft for the same image.
    for rid in list(drafts):
        if rid in approved:
            del drafts[rid]
    return approved, drafts


def component_pixels(arr: np.ndarray) -> dict[int, int]:
    counts = Counter(arr.ravel().tolist())
    return {cid: int(counts.get(cid, 0)) for cid in ANATOMY_IDS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", type=Path, default=DL / "Jigu-V2")
    ap.add_argument("--downloads", type=Path, default=DL)
    ap.add_argument("--staging", type=Path, default=STAGING)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reports", type=Path, required=True)
    args = ap.parse_args()

    v2 = args.v2_dir
    out = args.out
    reports = args.reports
    out.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (out / "original_masks").mkdir(exist_ok=True)
    (out / "manifests").mkdir(exist_ok=True)
    (out / "quarantine").mkdir(exist_ok=True)
    (out / "reports").mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    index_path = v2 / "Jigu-V2-index.csv"
    rows = load_index(index_path)
    by_id = {r["id"]: r for r in rows}

    report: dict = {"checks": {}, "errors": []}

    # ---------- integrity: verify every image + mask hash ----------
    integ = {"image_hash_ok": 0, "image_hash_bad": [],
             "mask_hash_ok": 0, "mask_hash_bad": [],
             "prev_hash_ok": 0, "prev_hash_bad": []}
    masks_dir = v2 / "masks"
    prev_dir = v2 / "previous"
    images_dir = v2 / "images"
    for r in rows:
        rid = r["id"]
        img = images_dir / f"{rid}.jpg"
        msk = masks_dir / f"{rid}.png"
        prv = prev_dir / f"{rid}.png"
        if img.exists() and sha256_file(img) == r["source_sha256"]:
            integ["image_hash_ok"] += 1
        elif img.exists():
            integ["image_hash_bad"].append(rid)
        if msk.exists():
            if sha256_file(msk) == r["mask_sha256"]:
                integ["mask_hash_ok"] += 1
            else:
                integ["mask_hash_bad"].append(rid)
        if prv.exists():
            if sha256_file(prv) == r["previous_mask_sha256"]:
                integ["prev_hash_ok"] += 1
            else:
                integ["prev_hash_bad"].append(rid)
    report["checks"]["integrity"] = integ
    if integ["image_hash_bad"] or integ["mask_hash_bad"]:
        report["errors"].append("hash mismatches detected")

    # ---------- load human reviews ----------
    approved_reviews, draft_reviews = load_human_reviews(args.downloads)
    reviews = dict(draft_reviews)
    reviews.update(approved_reviews)  # approved wins
    report["checks"]["human_review_ids"] = sorted(reviews)
    report["checks"]["human_approved_ids"] = sorted(approved_reviews)
    report["checks"]["human_draft_only_ids"] = sorted(draft_reviews)
    report["checks"]["human_review_status"] = dict(
        Counter(f"{k}:{v['status']}" for k, v in reviews.items()))

    # ---------- load V5 fused masks (front views only) ----------
    v5_fused_dir = args.staging / "Jigu-V5" / "fused"
    v5_ids = {p.stem for p in v5_fused_dir.glob("*.png")} if v5_fused_dir.is_dir() else set()
    report["checks"]["v5_fused_count"] = len(v5_ids)

    # ---------- load V9-CUDA folded pad labels (audit only) ----------
    v9_labels_dir = args.staging / "cuda9" / "cuda9" / "labels"
    v9_notes: dict[str, dict] = {}
    v9_notes_csv = v9_labels_dir / "notes.csv"
    if v9_notes_csv.exists():
        with open(v9_notes_csv, newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                v9_notes[rec["id"]] = rec
    report["checks"]["v9_label_rows"] = len(v9_notes)

    # ---------- consolidation ----------
    master_masks: dict[str, np.ndarray] = {}
    quarantined: list[dict] = []
    prov_rows: list[dict] = []
    manifest_rows: list[dict] = []
    v1_delta = Counter()           # per-class pixel deltas V1->V2
    v5_pad_stats = Counter()
    v9_flags = Counter()
    human_adoptions = []
    rejected_rows = [r for r in rows if "REJECTED" in r["source_status"].upper()]
    report["checks"]["rejected_gate_rows"] = [r["id"] for r in rejected_rows]

    for r in rows:
        rid = r["id"]
        w, h = int(r["width"]), int(r["height"])
        v2_arr = np.array(Image.open(masks_dir / f"{rid}.png"))
        if "REJECTED" in r["source_status"].upper():
            quarantined.append({"id": rid, "reason": r["source_status"],
                                "product": r["product"], "split": r["split"]})
            Image.fromarray(v2_arr).save(out / "quarantine" / f"{rid}.png")
            continue

        master = v2_arr.copy()
        comp_prov = {cid: {"source": "jigu_v2", "tier": TIER_V2,
                           "pixels": int((master == cid).sum())}
                     for cid in ANATOMY_IDS}

        # V1 draft comparison (evidence only)
        prv_path = prev_dir / f"{rid}.png"
        if prv_path.exists():
            prv = np.array(Image.open(prv_path))
            for cid in ANATOMY_IDS:
                v1_delta[cid] += int((prv == cid).sum()) - int((v2_arr == cid).sum())

        # Human review overlay — approved masks only. Drafts stay evidence.
        rev = approved_reviews.get(rid)
        if rev is not None:
            hm = decode_review_mask(rev["entry"], w, h)
            if hm is not None:
                # Verify alignment: compare lens overlap with V2.
                lens_iou = None
                for cid in (1, 2):
                    a = (hm == cid) & (hm != 255)
                    b = (v2_arr == cid)
                    u = (a | b).sum()
                    if u:
                        lens_iou = float((a & b).sum() / u)
                adopt = lens_iou is None or lens_iou >= 0.5
                human_adoptions.append({
                    "id": rid, "kind": rev["kind"], "status": rev["status"],
                    "reviewer": rev["reviewer"], "source_file": rev["source_file"],
                    "tier": TIER_HUMAN_APPROVED, "adopted": adopt,
                    "lens_iou_vs_v2": lens_iou,
                })
                if adopt:
                    # Overlay: human label wins wherever != 255 and valid.
                    known = np.isin(hm, ANATOMY_IDS + [0])
                    master[known] = hm[known]
                    for cid in ANATOMY_IDS:
                        new_px = int((master == cid).sum())
                        old_px = int((v2_arr == cid).sum())
                        if new_px != old_px:
                            comp_prov[cid] = {
                                "source": "human_v83_approved",
                                "tier": TIER_HUMAN_APPROVED,
                                "pixels": new_px,
                                "v2_pixels": old_px,
                                "note": "human review overlay",
                            }
                else:
                    for cid in ANATOMY_IDS:
                        comp_prov[cid].setdefault("flags", []).append(
                            "human_mask_alignment_suspect")
        elif rid in draft_reviews:
            d = draft_reviews[rid]
            for cid in ANATOMY_IDS:
                comp_prov[cid].setdefault("flags", []).append(
                    "human_draft_available_not_adopted")

        # V5 fused pad comparison (front views; evidence only)
        if r["view"] == "0" and rid in v5_ids:
            f5 = np.array(Image.open(v5_fused_dir / f"{rid}.png"))
            for cid in (10, 11):
                a = master == cid
                b = f5 == cid
                inter = int((a & b).sum())
                union = int((a | b).sum())
                iou = inter / union if union else None
                if a.any() and b.any():
                    v5_pad_stats["both_present"] += 1
                    if iou is not None and iou < 0.25:
                        v5_pad_stats["conflict"] += 1
                        comp_prov[cid].setdefault("flags", []).append("v5_pad_conflict")
                    elif iou is not None:
                        v5_pad_stats["agree"] += 1
                elif b.any() and int(b.sum()) >= 800:
                    v5_pad_stats["v5_only_candidate"] += 1
                    comp_prov[cid].setdefault("flags", []).append("v5_pad_candidate")
                elif a.any() and not b.any():
                    v5_pad_stats["v2_only"] += 1
                    comp_prov[cid].setdefault("flags", []).append("v5_pad_absent")

        # V9 folded pad presence (evidence only)
        if rid in v9_notes:
            rec = v9_notes[rid]
            if rec.get("pads_present") == "1":
                has_pad = any((master == cid).any() for cid in (10, 11))
                v9_flags["pads_predicted"] += 1
                if not has_pad:
                    v9_flags["v9_pad_candidate_no_v2_pad"] += 1

        master_masks[rid] = master

        # per-component provenance rows
        for cid in ANATOMY_IDS:
            p = comp_prov[cid]
            prov_rows.append({
                "id": rid, "product": r["product"], "split": r["split"],
                "view": r["view"], "component_id": cid,
                "component": CLASS_NAMES[cid], "source": p["source"],
                "tier": p["tier"], "pixels": p["pixels"],
                "v2_pixels": p.get("v2_pixels", p["pixels"]),
                "flags": "|".join(p.get("flags", [])),
            })

        # manifest row
        unknown_px = int((master == 255).sum())
        manifest_rows.append({
            "id": rid, "product": r["product"], "split": r["split"],
            "view": r["view"], "view_name": VIEW_NAMES.get(r["view"], r["view"]),
            "category": r["category"], "source_status": r["source_status"],
            "draft_status": r["draft_status"], "classes": r["classes"],
            "width": w, "height": h, "source_sha256": r["source_sha256"],
            "v2_mask_sha256": r["mask_sha256"],
            "previous_mask_sha256": r["previous_mask_sha256"],
            "unknown_px": unknown_px,
            "unknown_pct": round(100.0 * unknown_px / (w * h), 4),
            "v2_flags": r["flags"],
            "annotation_version": "jigu-11-component-master/v1",
            "verification_status": (
                "HUMAN_APPROVED" if rid in approved_reviews
                else "HUMAN_DRAFT_AVAILABLE_NOT_ADOPTED" if rid in draft_reviews
                else "AUTO_PSEUDOLABEL_NOT_HUMAN_VERIFIED"),
        })

        # write outputs: mask + hard-linked image
        Image.fromarray(master).save(out / "original_masks" / f"{rid}.png")
        dst_img = out / "images" / r["split"] / f"{rid}.jpg"
        src_img = images_dir / f"{rid}.jpg"
        if not dst_img.exists():
            try:
                os.link(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)

    # ---------- manifests ----------
    mfields = ["id", "product", "split", "view", "view_name", "category",
               "source_status", "draft_status", "classes", "width", "height",
               "source_sha256", "v2_mask_sha256", "previous_mask_sha256",
               "unknown_px", "unknown_pct", "v2_flags",
               "annotation_version", "verification_status"]
    with open(out / "manifests" / "dataset_manifest.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=mfields)
        wcsv.writeheader()
        wcsv.writerows(manifest_rows)

    pfields = ["id", "product", "split", "view", "component_id", "component",
               "source", "tier", "pixels", "v2_pixels", "flags"]
    with open(out / "manifests" / "component_provenance.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=pfields)
        wcsv.writeheader()
        wcsv.writerows(prov_rows)

    with open(out / "manifests" / "quarantine.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=["id", "reason", "product", "split"])
        wcsv.writeheader()
        wcsv.writerows(quarantined)

    # image + master-mask hashes
    with open(out / "manifests" / "image_hashes.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["id", "split", "sha256"])
        for r in rows:
            if r["id"] in master_masks:
                p = out / "images" / r["split"] / f"{r['id']}.jpg"
                wcsv.writerow([r["id"], r["split"], sha256_file(p)])
    with open(out / "manifests" / "mask_hashes.csv", "w", newline="",
              encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["id", "sha256"])
        for rid in sorted(master_masks):
            wcsv.writerow([rid, sha256_file(out / "original_masks" / f"{rid}.png")])

    # ---------- report ----------
    split_counts = Counter(r["split"] for r in manifest_rows)
    split_products = {s: len({r["product"] for r in manifest_rows if r["split"] == s})
                      for s in split_counts}
    report["checks"]["splits"] = {
        "usable_rows": dict(split_counts),
        "usable_products": split_products,
        "quarantined": len(quarantined),
        "expected": {"train": (175, 700), "val": (37, 148),
                     "test": (38, 152)},
    }
    report["checks"]["v1_to_v2_pixel_delta"] = {
        CLASS_NAMES[c]: v1_delta[c] for c in ANATOMY_IDS}
    report["checks"]["v5_pad_stats"] = dict(v5_pad_stats)
    report["checks"]["v9_folded_pad_stats"] = dict(v9_flags)
    report["checks"]["human_adoptions"] = human_adoptions
    report["checks"]["component_source_counts"] = dict(Counter(
        p["source"] for p in prov_rows))

    (reports / "consolidation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    (out / "reports" / "consolidation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["checks"], indent=2)[:8000])
    print(f"\nMaster dataset: {len(master_masks)} masks, "
          f"{len(quarantined)} quarantined -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
