import numpy as np
import pytest

from backend.measurement.calibration import Calibration,apply_calibration,front_pixel_spans,require_confirmation
from backend.measurement.calibration import fuse_front_spans
from backend.fusion.measurement_fuser import MeasurementFuser
from backend.models import Measurements,LensContour
from backend.pipeline.review_generation import generate_review
from backend.template_library.loader import TemplateLibrary


def native():
    info=TemplateLibrary().load("browline_orange")
    return Measurements(**info.dimensions.model_dump(),shape=info.shape,material=info.material)


def test_merchant_dimensions_and_size_markings():
    m=apply_calibration(native(),Calibration(frame_width=135,lens_height=45,size_marking="50-18-145"))
    require_confirmation(m)
    assert (m.lens_width,m.bridge_width,m.temple_length)==(50,18,145)
    with pytest.raises(ValueError,match="Conflicting"):
        Calibration(lens_width=55,size_marking="50-18-145").anchors()


@pytest.mark.parametrize("factor",[1,2,3])
def test_resolution_and_pose(factor):
    mask=np.zeros((80*factor,160*factor),np.uint8)
    mask[20*factor:60*factor,5*factor:155*factor]=255
    components={}
    for key,x in (("left_lens",15),("right_lens",85)):
        v=np.zeros_like(mask)
        v[20*factor:60*factor,x*factor:(x+50)*factor]=255
        components[key]=v
    spans=front_pixel_spans(mask,components)
    m=apply_calibration(native(),Calibration(marker_mm=10,marker_pixels=10*factor,marker_coplanar=True),spans)
    assert (m.lens_width,m.lens_height,m.bridge_width)==(50,40,20)
    with pytest.raises(ValueError,match="confirmation"):
        require_confirmation(m)
    components["left_lens"][:,:35*factor]=0
    assert not front_pixel_spans(mask,components)


def test_missing_or_conflicting_scale():
    with pytest.raises(ValueError,match="coplanar"):
        apply_calibration(native(),Calibration(marker_mm=10))
    with pytest.raises(ValueError,match="disagree"):
        apply_calibration(native(),Calibration(frame_width=140,lens_width=50),dict(frame_width=280,lens_width=60))


def test_multiview_uses_relative_scale_and_rejects_outlier():
    views=[dict(frame_width=w,lens_width=l) for w,l in ((200,70),(400,140),(300,150))]
    assert fuse_front_spans(views,Calibration(frame_width=140))==dict(frame_width=200,lens_width=70)


def test_front_never_overrules_side_temple():
    base=native()
    fuser=MeasurementFuser()
    fused=fuser.fuse([("front",base.model_copy(update={"temple_length":155})),("left_side",base.model_copy(update={"temple_length":137}))])
    assert fused.temple_length==137


def test_random_review_preserves_release_hold():
    from pathlib import Path
    rng=np.random.default_rng(452)
    m=native().model_copy(update={"frame_width":float(rng.uniform(141,143)), "temple_length":146., "ear_bend_delta":1.})
    path=Path("output/internal-review/test-phase3.glb")
    try:
        actual=generate_review(m,path)
        assert path.is_file() and abs(actual["left_temple_length"]-146)<1
        assert TemplateLibrary().production_names()==[]
        with pytest.raises(ValueError,match="Contour"):
            generate_review(m,path,LensContour(left=[[0,0],[1,1]]))
    finally:
        path.unlink(missing_ok=True)


def test_gold_physical_review_preserves_order_and_original_basis():
    from pathlib import Path
    from backend.deformer.basis_deformer import BasisDeformer
    gold=BasisDeformer(Path("templates/review/GT_001"))
    requested=Measurements(**gold.reference_measurements)
    raw,_=gold.deform(requested)
    review,_=gold.deform_for_review(requested)
    for name,mesh in raw.geometry.items():
        assert len(review.geometry[name].vertices)==len(mesh.vertices)
        np.testing.assert_array_equal(review.geometry[name].faces,mesh.faces)
    for _,length in review.metadata["physical_arc_mm"].values():
        assert abs(length-requested.temple_length)<=1


def test_analytic_viewer_tracking():
    import subprocess
    subprocess.run(["node","scripts/phase3_tracking.cjs"],check=True)
