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


def test_jigu_default_and_override(monkeypatch, tmp_path):
    from backend.segmentation import segmenter
    from backend.segmentation.anatomy_segmenter import AnatomySegmenter

    monkeypatch.delenv("DEFIRM_YOLO_MODEL", raising=False)
    anatomy = AnatomySegmenter()
    assert anatomy.supports_full_v2
    assert anatomy._model.names == dict(enumerate(V2_LABELS))
    assert anatomy.model_type == "yolo:jigu_anatomy_11_best.pt"
    monkeypatch.setenv("DEFIRM_YOLO_MODEL", str(ROOT / "models/best.pt"))
    assert not AnatomySegmenter().supports_full_v2
    damaged = tmp_path / segmenter.JIGU_FILE
    damaged.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        segmenter.GlassesSegmenter(damaged)


def test_all_components_reach_segment_and_anatomy(monkeypatch):
    import torch
    from ultralytics.engine.results import Results
    from backend.segmentation import segmenter
    from backend.segmentation.anatomy_segmenter import AnatomySegmenter

    image = np.zeros((40, 220, 3), np.uint8)
    masks = torch.zeros((11, 40, 220))
    boxes = []
    for i in range(11):
        masks[i, 5:25, i*20:i*20+12] = 1
        boxes.append([i*20, 5, i*20+12, 25, .9, i])

    class Fake:
        names = dict(enumerate(V2_LABELS))
        task = "segment"

        def __call__(self, img, **kwargs):
            assert kwargs["imgsz"] == 1280 and kwargs["retina_masks"]
            return [Results(img, "test", self.names, boxes=torch.tensor(boxes), masks=masks)]

    monkeypatch.setattr(segmenter, "YOLO", lambda path: Fake())
    seg = segmenter.GlassesSegmenter(ROOT / "models" / segmenter.JIGU_FILE)
    results = seg.infer(image)
    obs = AnatomySegmenter(seg).segment_anatomy(image, results=results)
    legacy = seg.segment(image, results=results)
    assert obs.ai_detected == set(range(1, 12))
    for i, name in enumerate(V2_LABELS):
        np.testing.assert_array_equal(legacy["components"][name], obs.masks[i+1])
    assert cv2.countNonZero(legacy["full"]) == 11 * 12 * 20


@pytest.mark.parametrize("component", V2_LABELS)
def test_isolated_component_influence(component):
    """Hold silhouette fixed to distinguish direct mask use from union effects."""
    from backend.measurement.extractor import MeasurementExtractor
    from backend.geometry_fitting.wire_frame import build
    from backend.models import Measurements

    image = np.zeros((300, 675, 3), np.uint8)
    silhouette = np.full(image.shape[:2], 255, np.uint8)
    parts = {k: np.zeros_like(silhouette) for k in V2_LABELS}
    for i, mask in enumerate(parts.values()):
        cv2.ellipse(mask, (167 if i % 2 else 507, 150), (125, 110), 0, 0, 360, 255, -1)

    def inspect():
        m, _ = MeasurementExtractor().extract_from_images(image, mask=silhouette, components=parts)
        target = Measurements(frame_width=135, lens_width=m.lens_width, lens_height=m.lens_height,
                              bridge_width=m.bridge_width, temple_length=140)
        return m, build(target, parts)

    before, original = inspect()
    parts[component][:, :] = cv2.erode(parts[component], np.ones((7, 7), np.uint8))
    after, changed = inspect()
    affected = {name for name, mesh in original.geometry.items()
                if not np.allclose(mesh.vertices, changed.geometry[name].vertices)}
    if component.endswith("_lens"):
        assert before.lens_width != after.lens_width
        assert {"LeftLens", "RightLens", "LeftRim", "RightRim"} <= affected
    else:
        assert before == after
        assert not affected


@pytest.mark.parametrize("key", ["left_rim", "right_rim", "left_hinge", "right_hinge"])
def test_disconnected_front_uses_bilateral_span(key):
    from backend.measurement.extractor import MeasurementExtractor
    from backend.geometry_fitting.wire_frame import build
    from backend.models import Measurements

    image = np.zeros((300, 750, 3), np.uint8)
    parts = {name: np.zeros(image.shape[:2], np.uint8) for name in V2_LABELS}
    for side, x in (("left", 80), ("right", 420)):
        parts[side+"_lens"][40:260, x:x+250] = 255
        parts[side+"_rim"][30:270, x-30:x+280] = 255
    silhouette = np.maximum(parts["left_rim"], parts["right_rim"])

    def measure():
        m, _ = MeasurementExtractor().extract_from_images(
            image, mask=silhouette, components=parts, known_frame_width_mm=132)
        target = Measurements(frame_width=132, lens_width=m.lens_width, lens_height=m.lens_height,
                              bridge_width=m.bridge_width, temple_length=140)
        return m, build(target, parts)

    before, original = measure()
    assert before.lens_width == 50.8
    assert before.bridge_width == 18.3
    start = 40 if key.startswith("left") else 699
    parts[key][120:140, start:start+11] = 255
    after, updated = measure()
    assert after.frame_width == before.frame_width == 132
    assert after.lens_width == 50
    assert after.bridge_width == 18
    assert not np.allclose(original.geometry["Bridge"].vertices, updated.geometry["Bridge"].vertices)


def test_semantic_benchmark_counts_opening_and_ignores_unknown(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import ultralytics
    from scripts.jigu_master import benchmark

    for folder in ("manifests", "images/test", "original_masks"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "manifests/dataset_manifest.csv").write_text(
        "id,split,category,view_name,product\na,test,eyeglasses,front,sample\n")
    gt = np.array([[3, 3, 3], [3, 1, 3], [3, 3, 255]], np.uint8)
    cv2.imwrite(str(tmp_path / "images/test/a.jpg"), np.zeros((3, 3, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "original_masks/a.png"), gt)
    model = SimpleNamespace(task="segment", names=dict(enumerate(V2_LABELS)))
    monkeypatch.setattr(ultralytics, "YOLO", lambda path: model)
    predictions = {k: np.zeros_like(gt) for k in range(11)}
    predictions[2][:] = 255
    monkeypatch.setattr(benchmark, "predict_masks", lambda *args: predictions)
    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--master", str(tmp_path),
                                     "--weights", "fixture.pt", "--out", str(out)])
    assert benchmark.main() == 0
    scores = json.loads(out.read_text())
    assert scores["rim_pixels_inside_lenses"] == scores["lens_pixels"] == 1
    assert scores["per_component"]["left_rim"]["mean_iou"] == .875
    assert set(scores["by_view"]) == {"front"}
    assert set(scores["by_category"]) == {"eyeglasses"}
