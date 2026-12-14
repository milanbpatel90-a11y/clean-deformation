from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from backend.deformer.scene import prepare_scene, prepare_template
from backend.deformer.temple_deformer import TempleDeformer
from backend.exporter.final_validation import validate_bytes
from backend.exporter.glb_exporter import GLBExporter
from backend.models import Measurements
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.template_library.loader import TemplateLibrary
from backend.template_library.contract import read_bundle


def request():
    return Measurements(frame_width=140, lens_width=50, lens_height=36, bridge_width=18, temple_length=140)


def fixture_scene():
    scene = trimesh.Scene()
    for name, size, offset in (
        ("Frame", [140, 4, 2], [0, 24, 0]), ("Bridge", [18, 2, 2], [0, 6, 0]),
        ("LeftLens", [50, 36, 1], [-34, 0, 0]), ("RightLens", [50, 36, 1], [34, 0, 0]),
        ("LeftTemple", [2, 2, 140], [-69, 20, -70]), ("RightTemple", [2, 2, 140], [69, 20, -70]),
    ):
        mesh = trimesh.creation.box(size)
        mesh.apply_translation(offset)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.metadata["landmarks_mm"] = dict(NoseBridge=[0, 6, 0], LeftHinge=[-69, 20, 0],
        RightHinge=[69, 20, 0], LeftLensCenter=[-34, 0, 0], RightLensCenter=[34, 0, 0])
    return scene


def test_units_serialized_geometry_and_anchors():
    scene = fixture_scene()
    assert GLBExporter()._compute_anchors(scene, request())["LeftHinge"] == pytest.approx([-.069, .02, 0])
    scene.apply_scale(.001)
    actual = validate_bytes(scene.export(file_type="glb"), scene, request())
    assert actual["frame_width"] == pytest.approx(140, abs=.001)
    assert prepare_scene(scene).geometry["Frame"].extents[0] == pytest.approx(.140)
    with pytest.raises(ValueError, match="frame_width"):
        validate_bytes(scene.export(file_type="glb"), scene, request().model_copy(update={"frame_width": 144}))


def test_failed_export_preserves_destination(tmp_path):
    path = tmp_path/"old.glb"
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="Missing calibrated"):
        GLBExporter().export(fixture_scene(), path, request(), "test")
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_instanced_parent_world_coordinates_and_units():
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box([.002]*3), geom_name="shared", node_name="LeftTemple")
    translate = trimesh.transformations.translation_matrix
    scene.graph.update(frame_to="parent", matrix=translate([.1, 0, 0]))
    scene.graph.update(frame_from="parent", frame_to="RightTemple", geometry="shared", matrix=translate([0, .02, 0]))
    prepared = prepare_template(scene, {"geometry_units": "m"})
    np.testing.assert_allclose(prepared.geometry["RightTemple"].bounds.mean(0), [100, 20, 0])
    prepared.geometry["LeftTemple"].apply_translation([-50, 0, 0])
    np.testing.assert_allclose(prepared.geometry["RightTemple"].bounds.mean(0), [100, 20, 0])
    with pytest.raises(ValueError, match="Overlapping"):
        prepare_scene(scene, {"Bridge":"LeftTemple", "LeftRim":"LeftTemple"})


def test_tip_ownership_and_ambiguity():
    scene = fixture_scene()
    names = ["RightTemple", "LeftTemple", "LeftTemple"]
    ctx = SimpleNamespace(descriptor=SimpleNamespace(vertex_groups={"temple_tips":names}), mesh=scene.geometry.__getitem__)
    deformer = TempleDeformer()
    assert deformer._tip_part_for_side(ctx,"right") == ("RightTemple",)
    assert deformer._tip_part_for_side(ctx,"left") == ("LeftTemple",)
    names.append("Frame")
    with pytest.raises(ValueError, match="ambiguous"):
        deformer._tip_part_for_side(ctx,"left")


@pytest.mark.parametrize("override", [None, "rectangle_plastic", "missing", "../outside", "GT_001"])
def test_registry_blocks_unapproved_generation(tmp_path, override):
    assert TemplateLibrary().production_names() == []
    with pytest.raises(ValueError, match="approved"):
        DeformationPipeline().run_from_measurements(request(), tmp_path/"output.glb", override)
    assert not list(tmp_path.iterdir())


def test_stale_bundle_rejected(tmp_path):
    import shutil
    from pathlib import Path
    source = Path("templates/production/browline_orange")
    root = tmp_path/source.name
    shutil.copytree(source, root)
    assert read_bundle(root)["state"] == "draft"
    (root/"descriptor.json").write_text("{}")
    with pytest.raises(ValueError, match="stale descriptor"):
        read_bundle(root)


def test_browline_native_and_independent_parameters():
    from scripts.verify_deformation import browline_case
    info = TemplateLibrary().load("browline_orange")
    native = info.dimensions.model_dump()
    base = browline_case(info, native, export_sample=False)
    assert base["max_native_displacement_mm"] == 0
    for key in ("frame_width", "lens_width", "lens_height", "bridge_width"):
        case = browline_case(info, native | {key: native[key]+1}, export_sample=False)
        assert max(map(abs, case["error_mm"].values())) <= .5
