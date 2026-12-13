from pathlib import Path
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from backend.deformer.interface_geometry import arc_length, fit_temple_length, lens_seating, temple_centerline
from backend.deformer.scene import prepare_scene
from backend.exporter.final_validation import triangles_intersect, validate_intersections
from backend.segmentation import segmenter
from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.template_library.loader import TemplateLibrary


@pytest.fixture(scope="module")
def review():
    # Generate the serialized review mesh from the authenticated source on every run.
    from tempfile import TemporaryDirectory
    from backend.models import Measurements
    from backend.pipeline.review_generation import generate_review

    info = TemplateLibrary().load("browline_orange")
    target = Measurements(**info.dimensions.model_dump(), shape=info.shape, material=info.material)
    root = Path(__file__).resolve().parents[1] / "output/internal-review"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "browline_review.glb"
        generate_review(target, path)
        return prepare_scene(trimesh.load_scene(path, process=False), scale=1000)


@pytest.mark.parametrize("length", [135, 140, 145, 150])
def test_temple_lengths_and_rigid_end_zones(review,length):
    arm = review.geometry["LeftTemple"].copy()
    before = arm.vertices.copy()
    fit_temple_length(arm,length)
    assert arc_length(temple_centerline(arm,96)) == pytest.approx(length,abs=1)
    shifts = arm.vertices-before
    depth = before[:,2].max()-before[:,2]
    np.testing.assert_allclose(shifts[depth < 7], 0, atol=1e-8)
    assert np.ptp(shifts[depth > 75],axis=0).max() < 1e-8


def test_seat_is_independent_in_three_dimensions(review):
    rim, glass = review.geometry["LeftRim"], review.geometry["LeftLens"].copy()
    native = lens_seating(rim,glass,64)
    glass.apply_translation([0,0,12])
    displaced = lens_seating(rim,glass,64)
    assert native["gap_mm"] == displaced["gap_mm"]
    assert displaced["max_depth_gap_mm"] > 8
    glass.apply_translation([2,0,0])
    assert lens_seating(rim,glass,64)["gap_mm"] > 1


def test_only_measured_contact_whitelisted():
    a = trimesh.creation.box()
    b = a.copy()
    b.apply_translation([.2,.2,.2])
    scene = trimesh.Scene()
    scene.add_geometry(a,geom_name="LeftRim")
    validate_intersections(scene)
    scene.add_geometry(b,geom_name="LeftLens")
    with pytest.raises(ValueError,match="contact"):
        validate_intersections(scene)
    validate_intersections(scene,{frozenset(("LeftRim","LeftLens"))})
    with pytest.raises(ValueError,match="self-intersecting"):
        validate_intersections(trimesh.Scene(trimesh.util.concatenate([a,b])))


def test_reject_generic_and_label_single_class(tmp_path,monkeypatch):
    path = tmp_path/"weights.pt"
    path.touch()
    for label in ("person","eyewear"):
        monkeypatch.setattr(segmenter,"YOLO",lambda path:SimpleNamespace(task="segment",names={0:label}))
        if label=="person":
            with pytest.raises(ValueError,match="schema"):
                segmenter.GlassesSegmenter(path)
        else:
            instance = segmenter.GlassesSegmenter(path)
            assert not instance.segment_detailed(np.zeros((12,20,3),np.uint8))["semantic_model_available"]


def test_self_declared_license_cannot_enable_release(tmp_path):
    source = Path("templates/production/browline_orange")
    bundle = tmp_path/"production"/source.name
    shutil.copytree(source,bundle)
    record = json.loads((bundle/"validation.json").read_text())
    record["state"] = "production"
    (bundle/"validation.json").write_text(json.dumps(record))
    entry = dict(name=source.name,state="production",schema_version=1,license="commercial",validation_passed=True)
    (tmp_path/"registry.json").write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match="rights evidence"):
        TemplateLibrary(tmp_path).production_names()


# Exercise the checked-in anatomical checkpoint on non-square real video frames.
# Include the original pilot photograph when the local dataset is installed.
ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "storage/video_extraction/d25f97fb27c344408fdbaef6b85f78c4/extracted"
PILOT = Path.home() / "Desktop/glasses sample/000407_f_3.avif"
REFERENCES = [FRAMES / "review_1240.png", FRAMES / "review_1550.png"]
if PILOT.is_file():
    REFERENCES.append(PILOT)


@pytest.mark.parametrize("path", REFERENCES, ids=lambda path: path.name)
def test_pilot_photo_mask_is_in_source_coordinates(path):
    image = DeformationPipeline._imread(path)
    assert image is not None
    detector = segmenter.GlassesSegmenter(ROOT / "models/best.pt")
    result = detector.segment_detailed(image)
    assert result["semantic_model_available"]
    assert result["masks"]["rim"].shape == image.shape[:2]
    assert result["masks"]["rim"].any()


def test_coplanar_separation_and_contact_are_distinct():
    tri = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    assert triangles_intersect(tri,tri+[1.,0.,0.])
    assert not triangles_intersect(tri,tri+[np.nextafter(1.,2.),0.,0.])
    assert not triangles_intersect(tri,tri+[0.,0.,1e-12])


def test_supported_combined_export_and_unsupported_request(tmp_path):
    from backend.deformer.deformation_context import DeformationContext
    from backend.deformer.descriptor_loader import DescriptorLoader
    from backend.deformer.engine import MeshDeformer
    from backend.exporter.glb_exporter import GLBExporter
    from backend.models import Measurements
    info = TemplateLibrary().load("browline_orange")
    values = info.dimensions.model_dump() | dict(frame_width=144,temple_length=145,temple_curve_angle=10)
    for width in (144,143):
        m = Measurements(**(values|dict(frame_width=width)))
        desc = DescriptorLoader().load(info.name,measurements=m,template_info=info)
        scene = trimesh.load_scene(info.glb_path,process=False)
        ctx = DeformationContext(info,scene,desc,m)
        engine = MeshDeformer(scene,info.dimensions)
        if width==143:
            with pytest.raises(ValueError,match="Unsupported"):
                engine.deform(ctx)
            continue
        ctx,quality = engine.deform(ctx)
        assert quality.passed
        GLBExporter().export(ctx.template_scene,tmp_path/"review.glb",m,info.name)
        actual = ctx.template_scene.metadata["actual_final_measurements"]
        for side in ("left","right"):
            assert actual[side+"_hinge_drift"] <= .5
            assert actual[side+"_temple_length"] == pytest.approx(145,abs=1)
