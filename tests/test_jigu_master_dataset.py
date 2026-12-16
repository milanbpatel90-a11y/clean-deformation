"""Tests for the Jigu 11-component master dataset pipeline.

Covers the pieces that do not require the (gitignored, large) consolidated
dataset: schema gate, review-mask decoding, YOLO polygon conversion
(including hole/topology preservation), round-trip validation, and
checkpoint identity when the trained weights are present.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "jigu_master"))

from convert_yolo import (  # noqa: E402
    iou_per_class,
    mask_to_polygons,
    rasterize,
)
from consolidate_dataset import decode_review_mask  # noqa: E402
from backend.segmentation.segmenter import _schema_supported  # noqa: E402
from backend.segmentation.anatomy_schema import build_class_map  # noqa: E402

V2_LABELS = [
    "left_lens", "right_lens", "left_rim", "right_rim", "bridge",
    "left_temple", "right_temple", "left_hinge", "right_hinge",
    "left_nose_pad", "right_nose_pad",
]


def _mask_with_ring(shape=(120, 240)) -> np.ndarray:
    """Synthetic V2 mask: two lenses, two rim rings, bridge."""
    arr = np.zeros(shape, np.uint8)
    for cx in (60, 180):
        cv2.circle(arr, (cx, 60), 30, 1, -1)      # left_lens-ish blob
        cv2.circle(arr, (cx, 60), 40, 3, 6)       # rim ring around it
    arr[55:65, 95:145] = 5                        # bridge
    return arr


# ---------- schema gate ----------

def test_schema_supported_accepts_v2_11class():
    assert _schema_supported(set(V2_LABELS))


def test_schema_supported_accepts_legacy_6class():
    assert _schema_supported({"left_lens", "right_lens", "bridge",
                              "eyewear_rim", "eyewear_temple", "nose_pad"})


def test_schema_supported_rejects_unknown_and_empty():
    assert not _schema_supported(set())
    assert not _schema_supported({"cat", "dog"})
    assert not _schema_supported({"left_lens"})  # missing right_lens


def test_v2_class_map_full_ai():
    m = build_class_map(V2_LABELS)
    assert len(m) == 11
    assert all(v.provenance == "ai" for v in m.values())
    assert m["left_hinge"].annotation_id == 8
    assert m["right_nose_pad"].annotation_id == 11


# ---------- review mask decoding ----------

def _review_entry(mask_arr: np.ndarray) -> dict:
    buf = io.BytesIO()
    rgba = np.stack([mask_arr] * 3 + [np.full(mask_arr.shape, 255, np.uint8)],
                    axis=-1)
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return {"mask_png_b64": base64.b64encode(buf.getvalue()).decode()}


def test_decode_review_mask_upscales_and_reads_channel0():
    small = np.zeros((50, 100), np.uint8)
    small[10:20, 30:60] = 7
    small[40:45, 70:90] = 255
    entry = _review_entry(small)
    out = decode_review_mask(entry, width=200, height=100)
    assert out.shape == (100, 200)
    assert (out == 7).sum() > 0
    assert (out == 255).sum() > 0
    # channel-0 labels survive the round trip
    assert set(np.unique(out)) <= {0, 7, 255}


def test_decode_review_mask_missing_returns_none():
    assert decode_review_mask({}, 10, 10) is None
    assert decode_review_mask({"mask_png_b64": "!!!"}, 10, 10) is None


# ---------- YOLO polygon conversion ----------

def test_solid_component_single_polygon():
    arr = np.zeros((100, 200), np.uint8)
    cv2.rectangle(arr, (20, 20), (60, 60), 5, -1)
    polys, _ = mask_to_polygons(arr)
    assert 4 in polys and len(polys[4]) == 1  # class idx = 5-1
    ious = iou_per_class(arr, polys)
    assert ious[5]["iou"] > 0.95


def test_ring_hole_not_filled_by_slabs():
    """A rim ring must not rasterize back as a filled disc."""
    arr = np.zeros((240, 480), np.uint8)
    cv2.circle(arr, (120, 120), 80, 0, -1)
    cv2.circle(arr, (120, 120), 100, 3, 20)  # ring, id 3 -> class 2
    polys, stats = mask_to_polygons(arr, slab_px=60)
    assert stats.get("slab_decomposed", 0) >= 1
    ious = iou_per_class(arr, polys)
    # hole-preserving: IoU must be far above the ~0.6 filled-disc baseline
    assert ious[3]["iou"] > 0.85


def test_disjoint_regions_stay_separate_instances():
    arr = np.zeros((100, 300), np.uint8)
    cv2.circle(arr, (40, 50), 15, 6, -1)
    cv2.circle(arr, (200, 50), 15, 6, -1)
    polys, _ = mask_to_polygons(arr)
    assert 5 in polys and len(polys[5]) == 2  # two temple instances


def test_tiny_components_dropped_not_corrupted():
    arr = np.zeros((100, 200), np.uint8)
    arr[10:12, 10:12] = 8   # 4 px hinge speck
    cv2.rectangle(arr, (50, 50), (90, 90), 8, -1)  # real hinge
    polys, stats = mask_to_polygons(arr)
    assert stats.get("dropped_tiny", 0) >= 1
    ious = iou_per_class(arr, polys)
    assert ious[8]["iou"] > 0.9


def test_ignore_255_excluded_from_iou_domain():
    arr = np.zeros((100, 200), np.uint8)
    cv2.rectangle(arr, (20, 20), (60, 60), 2, -1)
    arr[0:50, 0:50] = 255  # unknown region overlapping nothing
    polys, _ = mask_to_polygons(arr)
    ious = iou_per_class(arr, polys)
    assert ious[2]["iou"] > 0.95


def test_all_11_classes_convert():
    arr = _mask_with_ring((200, 400))
    arr[150:170, 40:70] = 6
    arr[150:170, 330:360] = 7
    arr[100:115, 60:75] = 8
    arr[100:115, 325:340] = 9
    arr[80:95, 150:170] = 10
    arr[80:95, 230:250] = 11
    polys, _ = mask_to_polygons(arr)
    present = {c for c, v in polys.items() if v}
    # classes present in mask must all produce polygons
    for cid in range(1, 12):
        if (arr == cid).sum() >= 8:
            assert cid - 1 in present, f"class {cid} lost"


def test_rasterize_layers_do_not_overlap():
    arr = np.zeros((80, 160), np.uint8)
    cv2.circle(arr, (40, 40), 20, 1, -1)
    cv2.circle(arr, (120, 40), 20, 2, -1)
    polys, _ = mask_to_polygons(arr)
    layers = rasterize(polys, arr.shape)
    assert set(layers) == {1, 2}
    assert not (layers[1] & layers[2]).any()


# ---------- checkpoint identity (only when weights exist) ----------

def test_trained_checkpoint_identity_if_present():
    ckpt = ROOT / "models" / "jigu_anatomy_11_best.pt"
    if not ckpt.exists():
        pytest.skip("jigu_anatomy_11_best.pt not installed")
    from ultralytics import YOLO
    model = YOLO(str(ckpt))
    assert set(model.names.values()) == set(V2_LABELS)
    assert model.task == "segment"
