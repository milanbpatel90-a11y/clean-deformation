"""Integration tests for the canonical 11-component anatomy repair.

All pipeline-level fixtures are SYNTHETIC: fake segmenter/model/pipeline
collaborators are used to prove wiring (anatomy invoked per accepted view,
evidence-based merging, measurement/deformation flow, diagnostics). They do
NOT prove real-image segmentation accuracy — the trained 11-class checkpoint
remains a separate blocker.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
import torch

from backend.measurement.extractor import MeasurementExtractor
from backend.models import (
    BridgeType,
    FrameFamily,
    FrameMaterial,
    FrameShape,
    LensContour,
    Measurements,
    RimType,
    StyleClassification,
    TemplateDimensions,
)
from backend.segmentation.anatomy_schema import (
    ANATOMY_IDS,
    LEFT_LENS,
    RIGHT_LENS,
    STATUS_AI_DETECTED,
    STATUS_GEOMETRY_PROPOSED,
    STATUS_UNAVAILABLE,
    STATUS_UNRESOLVED_ORIENTATION,
    AnatomyObservation,
)
from backend.segmentation.anatomy_segmenter import AnatomySegmenter, _split_for_pair
from backend.segmentation.multi_view import fuse_views

# --------------------------------------------------------------------------
# Synthetic fakes (no real model inference)
# --------------------------------------------------------------------------

SIX_CLASS_NAMES = {
    0: "eyewear_rim", 1: "eyewear_temple", 2: "bridge",
    3: "left_lens", 4: "right_lens", 5: "nose_pad",
}


class _Box:
    def __init__(self, cls, conf, xyxy):
        self.cls = torch.tensor([[float(cls)]])
        self.conf = torch.tensor([[float(conf)]])
        self.xyxy = torch.tensor([list(xyxy)], dtype=torch.float32)


class _MaskData:
    def __init__(self, arrays):
        self.data = [torch.from_numpy(a.astype(np.float32)) for a in arrays]


class _Result:
    def __init__(self, mask_arrays, boxes):
        self.masks = _MaskData(mask_arrays) if mask_arrays else None
        self.boxes = boxes if boxes is not None else []


class FakeModel:
    """Callable stand-in for a ultralytics YOLO model."""

    task = "segment"

    def __init__(self, names, results):
        self.names = names
        self._results = results
        self.calls = 0

    def __call__(self, image, verbose=False, retina_masks=True):
        self.calls += 1
        return self._results


class FakeSegmenter:
    """Stand-in for GlassesSegmenter with the same public surface."""

    def __init__(self, model, mask):
        self._model = model
        self.model_type = "yolo:fake"
        self._mask = mask
        self.infer_calls = 0
        self.segment_calls = 0

    def infer(self, image):
        self.infer_calls += 1
        return self._model(image)

    def segment(self, image, results=None):
        self.segment_calls += 1
        mask = self._mask if image is not None and image.any() else np.zeros_like(self._mask)
        return {
            "front": mask, "side": mask, "full": mask,
            "model_type": self.model_type, "components": {},
            "component_detections": [], "detections": 1,
        }


def _mask(h, w, box):
    m = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = 255
    return m


def _obs(view, masks, ai=(), geo=(), status=None, unpaired=None):
    return AnatomyObservation(
        view=view, masks=masks, ai_detected=set(ai),
        geometry_proposed=set(geo),
        unavailable=set(ANATOMY_IDS) - set(masks),
        component_status=status or {},
        unpaired_masks=unpaired or {},
    )


def _write_jpg(path, seed=0):
    rng = np.random.default_rng(seed)
    img = (rng.random((120, 200, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(path), img)
    return path


# --------------------------------------------------------------------------
# Task 3/4 — schema, orientation, status handling
# --------------------------------------------------------------------------

def test_to_legacy_components_includes_hinges():
    seg = AnatomySegmenter.__new__(AnatomySegmenter)
    m = np.zeros((10, 10), np.uint8)
    obs = _obs("front", {8: m, 9: m, 1: m}, ai={1, 8, 9})
    comp = seg.to_legacy_components(obs)
    assert comp["left_hinge"] is m and comp["right_hinge"] is m
    assert comp["left_lens"] is m


def test_side_view_does_not_apply_front_orientation_assumption():
    h, w = 100, 200
    rim = _mask(h, w, (10, 10, 90, 90))
    rim2 = _mask(h, w, (110, 10, 190, 90))
    combined = cv2.bitwise_or(rim, rim2)
    model = FakeModel(SIX_CLASS_NAMES, [_Result([combined], [_Box(0, 0.9, (10, 10, 190, 90))])])
    seg = AnatomySegmenter(FakeSegmenter(model, combined))

    side_obs = seg.segment_anatomy(combined, view="side")
    assert 3 not in side_obs.masks and 4 not in side_obs.masks
    assert side_obs.unpaired_masks  # evidence preserved, not discarded
    assert side_obs.component_status[3] == STATUS_UNRESOLVED_ORIENTATION

    front_obs = seg.segment_anatomy(combined, view="front")
    assert 3 in front_obs.masks and 4 in front_obs.masks
    assert front_obs.orientation_assumption == "unmirrored_front_photo"
    assert 3 in front_obs.geometry_proposed and 3 not in front_obs.ai_detected


def test_missing_components_are_unavailable_not_fabricated():
    model = FakeModel(SIX_CLASS_NAMES, [_Result([], [])])
    seg = AnatomySegmenter(FakeSegmenter(model, np.zeros((10, 10), np.uint8)))
    obs = seg.segment_anatomy(np.zeros((10, 10, 3), np.uint8), view="front")
    assert obs.masks == {}
    assert obs.unavailable == set(ANATOMY_IDS)
    assert all(s == STATUS_UNAVAILABLE for s in obs.component_status.values())


def test_split_failure_is_reported_not_silent():
    single = _mask(100, 200, (60, 10, 140, 90))  # one blob -> cannot split
    split = _split_for_pair(single, (3, 4))
    assert split == {}
    model = FakeModel(SIX_CLASS_NAMES, [_Result([single], [_Box(0, 0.9, (60, 10, 140, 90))])])
    seg = AnatomySegmenter(FakeSegmenter(model, single))
    obs = seg.segment_anatomy(single, view="front")
    assert obs.component_status[3] == "split_failed"
    assert obs.component_status[4] == "split_failed"


def test_six_class_checkpoint_never_reported_as_full_v2():
    model = FakeModel(SIX_CLASS_NAMES, [_Result([], [])])
    seg = AnatomySegmenter(FakeSegmenter(model, np.zeros((4, 4), np.uint8)))
    assert seg.supports_full_v2 is False
    assert seg.checkpoint_classes == sorted(SIX_CLASS_NAMES.values())


# --------------------------------------------------------------------------
# Task 2 — evidence-based merging
# --------------------------------------------------------------------------

def _pipeline_merge(components, detections, obs):
    from backend.pipeline.deformation_pipeline import DeformationPipeline

    p = DeformationPipeline.__new__(DeformationPipeline)
    masks = {"components": components, "component_detections": detections}
    return p._merge_anatomy_components(masks, obs), masks


def test_anatomy_ai_replaces_inferior_legacy_mask():
    h, w = 100, 200
    legacy = _mask(h, w, (10, 10, 60, 90))
    better = _mask(h, w, (100, 10, 190, 90))
    components = {"left_lens": legacy}
    detections = [{"class_name": "left_lens", "confidence": 0.5, "bbox": [0, 0, 1, 1]}]
    lens_mask = _mask(h, w, (95, 15, 185, 85))
    det = {"class_label": "left_lens", "confidence": 0.95, "bbox": [95, 15, 185, 85],
           "view": "front", "annotation_id": 1, "provenance": "ai"}
    obs = _obs("front", {1: lens_mask}, ai={1})
    obs.detections = [det]
    _, masks = _pipeline_merge(components, detections, obs)
    assert masks["components"]["left_lens"] is lens_mask
    assert masks["anatomy_provenance"]["left_lens"]["replaced_legacy"] is True
    # detections consistent: legacy entry removed, anatomy entry present
    assert all(d.get("class_name") != "left_lens" or d.get("source") == "anatomy"
               for d in masks["component_detections"])


def test_inferior_anatomy_does_not_replace_reliable_legacy():
    h, w = 100, 200
    legacy = _mask(h, w, (10, 10, 60, 90))
    weak = _mask(h, w, (100, 10, 190, 90))
    components = {"left_lens": legacy}
    detections = [{"class_name": "left_lens", "confidence": 0.95, "bbox": [0, 0, 1, 1]}]
    obs = _obs("front", {1: weak}, ai={1})
    obs.detections = [{"class_label": "left_lens", "confidence": 0.4,
                       "bbox": [0, 0, 1, 1], "view": "front",
                       "annotation_id": 1, "provenance": "ai"}]
    _, masks = _pipeline_merge(components, detections, obs)
    assert masks["components"]["left_lens"] is legacy
    assert masks["anatomy_provenance"]["left_lens"]["replaced_legacy"] is False


def test_empty_anatomy_mask_cannot_overwrite():
    legacy = _mask(50, 100, (5, 5, 40, 45))
    components = {"left_lens": legacy}
    detections = [{"class_name": "left_lens", "confidence": 0.9, "bbox": [0, 0, 1, 1]}]
    obs = _obs("front", {})  # no masks at all
    _, masks = _pipeline_merge(components, detections, obs)
    assert masks["components"]["left_lens"] is legacy
    assert masks["component_detections"] == detections


# --------------------------------------------------------------------------
# Task 5/9 — multi-view fusion provenance
# --------------------------------------------------------------------------

def test_fuse_views_prefers_relevant_view_and_keeps_provenance():
    front_lens = _mask(50, 50, (5, 5, 20, 45))
    side_lens = _mask(50, 50, (30, 5, 45, 45))
    temple = _mask(50, 50, (0, 40, 50, 48))
    obs_front = _obs("front", {LEFT_LENS: front_lens}, ai={LEFT_LENS})
    obs_side = _obs("side", {LEFT_LENS: side_lens, 6: temple}, ai={LEFT_LENS, 6})
    fused = fuse_views([obs_front, obs_side])
    # front is authoritative for lens components
    assert fused.component_sources[LEFT_LENS]["view"] == "front"
    assert fused.component_sources[LEFT_LENS]["provenance"] == STATUS_AI_DETECTED
    # side view supplies temple evidence with its own provenance
    assert fused.component_sources[6]["view"] == "side"
    assert LEFT_LENS in fused.ai_detected and 6 in fused.ai_detected


def test_fuse_views_rejected_views_recorded():
    obs = _obs("front", {LEFT_LENS: _mask(10, 10, (0, 0, 5, 5))}, ai={LEFT_LENS})
    fused = fuse_views([obs], rejected_views=[{"path": "bad.jpg", "reason": "no_foreground_mask"}])
    assert fused.rejected_views[0]["reason"] == "no_foreground_mask"


# --------------------------------------------------------------------------
# Task 6/7 — measurement consumption + pipeline diagnostics (synthetic)
# --------------------------------------------------------------------------

def test_anatomy_masks_change_extracted_measurements():
    """Synthetic evidence: left/right lens component masks drive lens metrics."""
    extractor = MeasurementExtractor()
    img = np.zeros((200, 400, 3), np.uint8)
    mask = np.zeros((200, 400), np.uint8)
    mask[40:160, 40:360] = 255

    def components(lx, lw, rx, rw):
        c = {}
        for name, (x, w) in (("left_lens", (lx, lw)), ("right_lens", (rx, rw))):
            m = np.zeros((200, 400), np.uint8)
            m[60:140, x:x + w] = 255
            c[name] = m
        return c

    dets = [{"class_name": "left_lens", "confidence": 0.9},
            {"class_name": "right_lens", "confidence": 0.9}]

    m_small, _ = extractor.extract_from_images(
        img, mask=mask, known_frame_width_mm=140.0,
        components=components(70, 80, 200, 80), component_detections=dets)
    m_wide, _ = extractor.extract_from_images(
        img, mask=mask, known_frame_width_mm=140.0,
        components=components(50, 110, 180, 110), component_detections=dets)
    assert m_wide.lens_width > m_small.lens_width
    assert m_wide.bridge_width != m_small.bridge_width
    assert m_small.measurement_evidence["lens_width"]["source"] == "projected_lens_masks"


def _style():
    return StyleClassification(
        shape=FrameShape.GEOMETRIC, material=FrameMaterial.METAL, nose_pads=True,
        frame_family=FrameFamily.GEOMETRIC, rim_type=RimType.FULL_RIM,
        bridge_type=BridgeType.STRAIGHT, lens_aspect_ratio=1.3, confidence=0.9)


def _measurements():
    return Measurements(
        measurement_evidence={}, frame_width=140.0, lens_width=50.0,
        lens_height=36.0, bridge_width=18.0, temple_length=140.0,
        rim_thickness=1.5, material=FrameMaterial.METAL, shape=FrameShape.GEOMETRIC,
        nose_pads=True, color="#d9a7a2")


def _fake_template_info():
    return SimpleNamespace(
        name="fake_template",
        glb_path="fake.glb",
        dimensions=TemplateDimensions(
            frame_width=140.0, lens_width=52.0, lens_height=38.0,
            bridge_width=18.0, temple_length=140.0, rim_thickness=1.5),
        shape=FrameShape.GEOMETRIC, material=FrameMaterial.METAL)


def test_multiview_pipeline_runs_anatomy_per_accepted_view(tmp_path):
    """Synthetic: anatomy segmentation runs once per accepted photograph."""
    from backend.pipeline import deformation_pipeline as dp
    from backend.pipeline.deformation_pipeline import DeformationPipeline

    mask = np.zeros((120, 200), np.uint8)
    mask[20:100, 20:180] = 255
    model = FakeModel(SIX_CLASS_NAMES, [
        _Result([mask], [_Box(3, 0.9, (20, 20, 180, 100)),
                         _Box(0, 0.9, (10, 10, 190, 110))])
    ])
    seg = FakeSegmenter(model, mask)

    good1 = _write_jpg(tmp_path / "front.jpg", 1)
    good2 = _write_jpg(tmp_path / "side.jpg", 2)
    bad = tmp_path / "bad.jpg"
    cv2.imwrite(str(bad), np.zeros((120, 200, 3), np.uint8))

    p = DeformationPipeline.__new__(DeformationPipeline)
    p.segmenter = seg
    p._anatomy_segmenter = AnatomySegmenter(seg)
    p.classifier = SimpleNamespace(
        classify_style=lambda *a, **k: _style(),
        _infer_family=lambda *a: FrameFamily.GEOMETRIC,
        _infer_rim_type=lambda *a: RimType.FULL_RIM,
        _infer_bridge_type=lambda *a: BridgeType.STRAIGHT)
    p.measurer = SimpleNamespace(
        extract_from_images=lambda *a, **k: (_measurements(), LensContour()))
    p.feature_extractor = SimpleNamespace(
        from_measurements=lambda *a, **k: SimpleNamespace(model_dump=lambda **k: {}))
    p.descriptor_loader = SimpleNamespace(load=lambda *a, **k: SimpleNamespace(raw={}))
    recorded = []
    real_seg_anatomy = p._anatomy_segmenter.segment_anatomy

    def spy(image, view="front", **kw):
        recorded.append(view)
        return real_seg_anatomy(image, view=view, **kw)

    p._anatomy_segmenter.segment_anatomy = spy

    with mock.patch.object(dp.MeasurementFuser, "fuse",
                           side_effect=RuntimeError("stop_after_extraction")):
        with pytest.raises(RuntimeError, match="stop_after_extraction"):
            p.run_from_multiple_images(
                [good1, good2, bad], view_roles=["front", "side", "folded"])

    # Anatomy ran for the two accepted views, not the rejected one.
    assert sorted(recorded) == ["front", "side"]
    # Exactly one model inference per photo — shared by legacy segmenter and
    # anatomy layer (no duplicate inference).
    assert seg.infer_calls == model.calls == 3


def test_multiview_pipeline_records_diagnostics_and_provenance(tmp_path):
    """Synthetic end-to-end through GLB export with mocked heavy stages."""
    from backend.pipeline import deformation_pipeline as dp
    from backend.pipeline.deformation_pipeline import DeformationPipeline

    h, w = 120, 200
    mask = np.zeros((h, w), np.uint8)
    mask[20:100, 20:180] = 255
    lens_l = _mask(h, w, (30, 30, 80, 90))
    lens_r = _mask(h, w, (120, 30, 170, 90))
    model = FakeModel(SIX_CLASS_NAMES, [
        _Result([lens_l, lens_r, mask],
                [_Box(3, 0.9, (30, 30, 80, 90)),
                 _Box(4, 0.9, (120, 30, 170, 90)),
                 _Box(0, 0.9, (10, 10, 190, 110))])
    ])
    seg = FakeSegmenter(model, mask)

    front = _write_jpg(tmp_path / "front.jpg", 3)
    side = _write_jpg(tmp_path / "side.jpg", 4)

    p = DeformationPipeline.__new__(DeformationPipeline)
    p.segmenter = seg
    p._anatomy_segmenter = AnatomySegmenter(seg)
    p.classifier = SimpleNamespace(
        classify_style=lambda *a, **k: _style(),
        _infer_family=lambda *a: FrameFamily.GEOMETRIC,
        _infer_rim_type=lambda *a: RimType.FULL_RIM,
        _infer_bridge_type=lambda *a: BridgeType.STRAIGHT)
    p.measurer = SimpleNamespace(
        extract_from_images=lambda *a, **k: (_measurements(), LensContour()))
    p.feature_extractor = SimpleNamespace(
        from_measurements=lambda *a, **k: SimpleNamespace(model_dump=lambda **k: {}))
    p.descriptor_loader = SimpleNamespace(load=lambda *a, **k: SimpleNamespace(raw={}))
    p.matcher = SimpleNamespace(match=lambda *a, **k: SimpleNamespace(
        best=SimpleNamespace(template=_fake_template_info(), score=1.0,
                             reason="synthetic", breakdown={}),
        candidates=[]))
    p.library = SimpleNamespace(rim_pull_strength=lambda name: 1.0)
    p.exporter = SimpleNamespace(
        export=lambda scene, path, m, n: Path(path).write_bytes(b"glb"),
        export_metadata_json=lambda *a, **k: None,
        _compute_anchors=lambda *a, **k: {})
    captured_ctx = {}

    class _FakeQuality:
        passed = True
        warnings = []

        def to_dict(self):
            return {"passed": True}

    class _FakeDeformer:
        def __init__(self, *a, **k):
            pass

        def deform(self, ctx, contour):
            captured_ctx["measurements"] = ctx.measurements
            return SimpleNamespace(template_scene=SimpleNamespace(geometry={}, metadata={})), _FakeQuality()

    fake_scene = SimpleNamespace(geometry={}, metadata={})

    with mock.patch.object(dp, "ViewClassifier", lambda: SimpleNamespace(classify_view=lambda i, m: "front")), \
         mock.patch.object(dp, "OpacityDetector", lambda: SimpleNamespace(detect=lambda *a: (0.5, "#ffffff"))), \
         mock.patch.object(dp, "require_confirmation", lambda m: None), \
         mock.patch.object(dp.trimesh, "load", lambda *a, **k: fake_scene), \
         mock.patch.object(dp, "DeformationContext",
                           lambda **kw: SimpleNamespace(**kw)), \
         mock.patch.object(dp, "MeshDeformer", _FakeDeformer), \
         mock.patch.object(dp, "apply_materials", lambda s, m: s):
        out = p.run_from_multiple_images(
            [front, side], view_roles=["front", "side"], output_path=tmp_path / "out.glb")

    # Measurements flowed into the deformation context.
    assert captured_ctx["measurements"].frame_width == 140.0
    # Anatomy diagnostics present with per-view and fused provenance.
    anatomy = out["anatomy"]
    assert anatomy["schema"] == "jigu-v2-11-component"
    assert anatomy["supports_full_v2_schema"] is False  # 6-class checkpoint
    assert {v["view"] for v in anatomy["per_view"]} == {"front", "side"}
    fused = anatomy["fused"]
    assert fused["component_sources"]["left_lens"]["provenance"] == STATUS_AI_DETECTED
    assert fused["component_sources"]["left_lens"]["view"] == "front"
    # side view cannot resolve unpaired rim/temple sides
    assert "left_rim" in fused["unresolved"] or "right_rim" in fused["unresolved"]


def test_anatomy_failure_is_reported_not_silent(tmp_path):
    """Synthetic: anatomy errors surface in diagnostics, pipeline continues."""
    from backend.pipeline import deformation_pipeline as dp
    from backend.pipeline.deformation_pipeline import DeformationPipeline

    mask = np.zeros((120, 200), np.uint8)
    mask[20:100, 20:180] = 255
    model = FakeModel(SIX_CLASS_NAMES, [_Result([mask], [_Box(0, 0.9, (10, 10, 190, 110))])])
    seg = FakeSegmenter(model, mask)
    front = _write_jpg(tmp_path / "front.jpg", 5)

    class _Boom:
        model_type = "yolo:fake"
        checkpoint_classes = []
        supports_full_v2 = False

        def segment_anatomy(self, *a, **k):
            raise RuntimeError("synthetic anatomy failure")

    p = DeformationPipeline.__new__(DeformationPipeline)
    p.segmenter = seg
    p._anatomy_segmenter = _Boom()
    p.classifier = SimpleNamespace(
        classify_style=lambda *a, **k: _style(),
        _infer_family=lambda *a: FrameFamily.GEOMETRIC,
        _infer_rim_type=lambda *a: RimType.FULL_RIM,
        _infer_bridge_type=lambda *a: BridgeType.STRAIGHT)
    p.measurer = SimpleNamespace(
        extract_from_images=lambda *a, **k: (_measurements(), LensContour()))
    p.feature_extractor = SimpleNamespace(
        from_measurements=lambda *a, **k: SimpleNamespace(model_dump=lambda **k: {}))
    p.descriptor_loader = SimpleNamespace(load=lambda *a, **k: SimpleNamespace(raw={}))
    p.matcher = SimpleNamespace(match=lambda *a, **k: SimpleNamespace(
        best=SimpleNamespace(template=_fake_template_info(), score=1.0,
                             reason="synthetic", breakdown={}),
        candidates=[]))
    p.library = SimpleNamespace(rim_pull_strength=lambda name: 1.0)
    p.exporter = SimpleNamespace(
        export=lambda scene, path, m, n: Path(path).write_bytes(b"glb"),
        export_metadata_json=lambda *a, **k: None,
        _compute_anchors=lambda *a, **k: {})
    fake_scene = SimpleNamespace(geometry={}, metadata={})

    class _FakeQuality:
        passed = True
        warnings = []

        def to_dict(self):
            return {"passed": True}

    class _FakeDeformer:
        def __init__(self, *a, **k):
            pass

        def deform(self, ctx, contour):
            return SimpleNamespace(template_scene=fake_scene), _FakeQuality()

    with mock.patch.object(dp, "ViewClassifier", lambda: SimpleNamespace(classify_view=lambda i, m: "front")), \
         mock.patch.object(dp, "OpacityDetector", lambda: SimpleNamespace(detect=lambda *a: (0.5, "#ffffff"))), \
         mock.patch.object(dp, "require_confirmation", lambda m: None), \
         mock.patch.object(dp.trimesh, "load", lambda *a, **k: fake_scene), \
         mock.patch.object(dp, "DeformationContext", lambda **kw: SimpleNamespace(**kw)), \
         mock.patch.object(dp, "MeshDeformer", _FakeDeformer), \
         mock.patch.object(dp, "apply_materials", lambda s, m: s):
        out = p.run_from_multiple_images(
            [front], view_roles=["front"], output_path=tmp_path / "out.glb")

    anatomy = out["anatomy"]
    assert "synthetic anatomy failure" in (anatomy["error"] or "")
    assert "synthetic anatomy failure" in anatomy["anatomy_errors"][0]["error"]
    assert anatomy["fused"] is not None  # fusion still ran on surviving views
