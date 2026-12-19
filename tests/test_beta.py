import pytest

from backend.models import Measurements
from backend.pipeline.beta import SPEC, BetaPipeline, check_target, fit
from backend.segmentation.segmenter import JIGU_NAMES
from backend.template_library.loader import TemplateLibrary


def test_beta_isolation():
    assert SPEC["id"] not in TemplateLibrary().production_names()
    assert not SPEC["commercially_approved"] and not SPEC["vto_approved"]
    assert set(SPEC["components"]) == set(JIGU_NAMES.values())
    assert {k for k, v in SPEC["components"].items() if not v} == {
        "left_nose_pad",
        "right_nose_pad",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"material": "metal"},
        {"nose_pads": True},
        {"bridge_width": 30},
        {"lens_width": 58},
        {"frame_width": 145},
        {"rim_thickness": 0.5},
    ],
)
def test_no_clipping_or_forced_match(change):
    valid = Measurements(
        **SPEC["assumed_mm"],
        lens_width=50,
        lens_height=40,
        bridge_width=18,
        rim_thickness=3,
        material="plastic",
        nose_pads=False,
    )
    check_target(valid)
    with pytest.raises(ValueError):
        check_target(valid.model_copy(update=change))


def test_no_fallback(tmp_path):
    with pytest.raises(ValueError, match="frontal"):
        fit([{"masks": {}, "detections": []} for _ in range(4)])
    photo = tmp_path / "input"
    photo.write_bytes(b"same")
    with pytest.raises(ValueError, match="distinct"):
        BetaPipeline.run(None, [photo] * 4, tmp_path / "failed.glb")
    assert not (tmp_path / "failed.glb").exists()


def test_paired_pad_mounts_and_registry(monkeypatch):
    import cv2
    import numpy as np
    import trimesh

    from backend.geometry_fitting.wire_frame import _assemble
    from backend.pipeline.beta import add_pads

    target = Measurements(
        **SPEC["assumed_mm"],
        lens_width=52,
        lens_height=43,
        bridge_width=17,
        rim_thickness=1.35,
        material="metal",
        nose_pads=True,
        nose_pad_height=11,
        nose_pad_distance=18,
    )
    check_target(target)
    mask = np.zeros((160, 180), np.uint8)
    cv2.ellipse(mask, (90, 80), (70, 60), 0, 0, 360, 255, -1)
    scene = _assemble(
        target,
        {"left_lens": mask, "right_lens": mask},
        1,
        12,
        "#aaaaaa",
        hinge_fraction=0.2,
    )
    add_pads(scene, target, -4)
    assert len(scene.geometry) == 11
    for side in ("Left", "Right"):
        pad = scene.geometry[side + "NosePad"]
        assert pad.is_volume
        rim = scene.geometry[side + "Rim"]
        assert (
            trimesh.proximity.closest_point_naive(rim, pad.vertices[:24])[1].min()
            <= 0.1
        )
    monkeypatch.setitem(SPEC["padded_profile"], "beta_approved", False)
    with pytest.raises(ValueError, match="disabled"):
        check_target(target)
