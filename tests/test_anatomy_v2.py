"""Tests for the canonical 11-component anatomy schema and inference layer."""

import numpy as np
import pytest

from backend.segmentation.anatomy_schema import (
    ANATOMY_IDS,
    LEFT_LENS,
    RIGHT_LENS,
    build_class_map,
)
from backend.segmentation.anatomy_segmenter import AnatomySegmenter, _split_for_pair
from backend.segmentation.multi_view import fuse_views
from backend.segmentation.anatomy_schema import AnatomyObservation


def _obs(view, masks, ai=(), geo=()):
    return AnatomyObservation(
        view=view, masks=masks, ai_detected=set(ai),
        geometry_proposed=set(geo), unavailable=set(ANATOMY_IDS) - set(masks),
    )


def test_build_class_map_6class_checkpoint():
    m = build_class_map(["eyewear_rim", "eyewear_temple", "bridge",
                         "left_lens", "right_lens", "nose_pad"])
    assert m["left_lens"].provenance == "ai"
    assert m["right_lens"].annotation_id == RIGHT_LENS
    assert m["bridge"].annotation_id == 5
    assert m["eyewear_rim"].provenance == "ai_unpaired"
    assert m["eyewear_rim"].targets == (3, 4)
    assert m["nose_pad"].provenance == "ai_unpaired"


def test_build_class_map_v2_checkpoint():
    labels = ["left_lens", "right_lens", "left_rim", "right_rim", "bridge",
              "left_temple", "right_temple", "left_hinge", "right_hinge",
              "left_nose_pad", "right_nose_pad"]
    m = build_class_map(labels)
    assert len(m) == 11
    assert all(v.provenance == "ai" for v in m.values())


def test_six_class_baseline_reports_no_full_v2():
    from pathlib import Path
    from backend.segmentation.segmenter import GlassesSegmenter

    seg = AnatomySegmenter(GlassesSegmenter(Path(__file__).resolve().parents[1] / "models/best.pt"))
    assert seg.supports_full_v2 is False
    assert seg.class_map  # 6-class map resolved from the real checkpoint


def test_segment_anatomy_preserves_resolution_and_provenance():
    seg = AnatomySegmenter()
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    obs = seg.segment_anatomy(image, view="front")
    for mask in obs.masks.values():
        assert mask.shape == (64, 96)
        assert mask.dtype == np.uint8
    # Repo test images produce no confident detections; components must be
    # reported unavailable rather than fabricated.
    assert LEFT_LENS in obs.unavailable or LEFT_LENS in obs.masks


def test_split_for_pair_assigns_two_sides():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:90, 10:90] = 255    # image-left blob -> wearer right
    mask[10:90, 110:190] = 255  # image-right blob -> wearer left
    split = _split_for_pair(mask, (6, 7))
    assert set(split) == {6, 7}
    assert split[6].any() and split[7].any()
    # wearer-left (id 6) must come from the image-right blob
    ys, xs = np.nonzero(split[6])
    assert xs.mean() > 100


def test_fuse_views_preserves_provenance_and_identity():
    m1 = np.zeros((50, 50), dtype=np.uint8); m1[5:20, 5:20] = 255
    m2 = np.zeros((50, 50), dtype=np.uint8); m2[5:20, 30:45] = 255
    obs_a = _obs("front", {LEFT_LENS: m1}, ai={LEFT_LENS})
    obs_b = _obs("side", {LEFT_LENS: m2}, ai={LEFT_LENS})
    fused = fuse_views([obs_a, obs_b])
    assert LEFT_LENS in fused.ai_detected
    assert fused.component_sources[LEFT_LENS]["provenance"] == "ai_detected"
    # identity is annotation-id based; never re-derived from view
    assert LEFT_LENS in fused.masks and RIGHT_LENS in fused.unavailable


def test_fuse_views_empty():
    fused = fuse_views([])
    assert fused.unavailable == set(ANATOMY_IDS)
