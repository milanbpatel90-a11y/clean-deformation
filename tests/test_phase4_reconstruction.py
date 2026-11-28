import cv2
import numpy as np
import pytest
import trimesh

from backend.api import asset_access
from backend.geometry_fitting.jobs import Jobs
from backend.geometry_fitting.observations import temple_trace
from backend.geometry_fitting.optimizer import fit_review
from backend.geometry_fitting.projection import Camera,project_mask,register,similarity
from backend.geometry_fitting.wire_frame import optical_loop
from backend.measurement.calibration import Calibration,apply_calibration
from backend.models import Measurements


def test_camera_and_silhouette():
    scene=trimesh.Scene(trimesh.creation.box([20,10,4]))
    camera=Camera(np.array([7,4,2,3,65,64]),(128,128),"known")
    mask=project_mask(scene,camera)
    corners=next(iter(scene.geometry.values())).vertices
    measured=register(scene,mask,"front",list(zip(corners,camera.project(corners))))
    assert measured.error_px < .001
    assert similarity(mask,project_mask(scene,measured))["iou"]==1
    assert similarity(mask,np.roll(mask,10,axis=0))["boundary_distance_px"]>1


def test_temple_projection_requires_side_and_scale():
    mask=np.zeros((32,112),np.uint8)
    cv2.line(mask,(4,12),(104,12),255,3)
    result=temple_trace(mask,(4,12),.5,True)
    assert result["projected_length_mm"]==pytest.approx(50,abs=2)
    assert result["physical_temple_length_mm"] is None
    with pytest.raises(ValueError):
        temple_trace(mask,(4,12),.5,True,view="front")


def test_invalid_optical_topology_and_missing_front(tmp_path):
    mask=np.zeros((50,50),np.uint8)
    cv2.circle(mask,(25,25),15,255,2)
    with pytest.raises(ValueError,match="holes"):
        optical_loop(mask,1)
    with pytest.raises(ValueError,match="frontal"):
        fit_review(None,{},[],tmp_path/"model.glb","#ffffff")


def test_merchant_corrections_are_attributed():
    m=Measurements(frame_width=135,lens_width=50,lens_height=45,bridge_width=18,temple_length=140)
    result=apply_calibration(m,Calibration(rim_thickness=2.2,material="plastic"))
    assert result.rim_thickness==2.2 and result.material=="plastic"
    assert result.measurement_evidence["rim_thickness"]["source"]=="merchant_provided"


def test_durable_queue_recovery_and_cancellation(tmp_path):
    path=tmp_path/"queue.db"
    q=Jobs(path,limit=1)
    j=q.create("a","1",[1])
    assert Jobs(path).create("a","1",[1])==j
    with pytest.raises(ValueError):
        q.create("a","1",[2])
    with pytest.raises(KeyError):
        q.get(j,"b")
    expired=q.claim(-1)
    active=q.claim()
    assert expired["lease"]!=active["lease"] and q.claim() is None
    for state in ("validating_references","segmenting","measuring","awaiting_confirmation"):
        q.advance(j,active["lease"],state)
    q.action(j,"a","confirm",values={"lens_width":50})
    resumed=q.claim()
    q.advance(j,resumed["lease"],"failed",error="validation_failed")
    q.action(j,"a","retry")
    lease=q.claim()["lease"]
    q.action(j,"a","cancel")
    with pytest.raises(ValueError):
        q.advance(j,lease,"deforming")
    assert Jobs(path).get(j,"a")["state"]=="cancelled"


def test_official_access_requires_current_rights_and_ownership(tmp_path):
    name="123456abcdef.glb"
    (tmp_path/name).write_bytes(b"fixture")
    approved={"wire"}
    asset_access.record(tmp_path,name,1,"wire",approved)
    for role,id_,download,rights in [("viewer",2,False,approved),("viewer",1,True,approved),("owner",9,True,set())]:
        with pytest.raises(KeyError):
            asset_access.resolve(tmp_path,name,{"id":id_,"role":role},rights,download)
    assert asset_access.resolve(tmp_path,name,{"id":1,"role":"viewer"},approved,False)==tmp_path/name
    (tmp_path/name).write_bytes(b"changed")
    with pytest.raises(KeyError):
        asset_access.resolve(tmp_path,name,{"id":9,"role":"owner"},approved,True)


def test_browline_product_fit_preserves_authenticated_source():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from backend.deformer.scene import prepare_scene
    from backend.geometry_fitting.optimizer import Observation
    from backend.template_library.loader import TemplateLibrary
    template=TemplateLibrary().load("browline_orange")
    scene=prepare_scene(trimesh.load_scene(template.glb_path,process=False))
    target=Measurements(**template.dimensions.model_dump(),shape=template.shape,material=template.material)
    bounds=scene.bounds
    scale=110/(bounds[1,0]-bounds[0,0])
    cx,cy=bounds.mean(0)[:2]
    camera=Camera(np.array([0,0,0,scale,64-scale*cx,64+scale*cy]),(128,128),"analytic fixture")
    mask=project_mask(scene,camera)
    lenses={side.lower()+"_lens":project_mask(scene,camera,[side+"Lens"]) for side in ("Left","Right")}
    root=Path(__file__).resolve().parents[1]/"output/internal-review"
    root.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        path=Path(folder)/"fit.glb"
        fit=fit_review(target,lenses,[Observation("front",mask)],path,target.color,"browline_orange")
        assert len(fit["trials"])==9 and fit["commercially_approved"] is False
        assert path.read_bytes()[:4]==b"glTF"


def test_planar_side_arc_is_invariant_to_image_scale():
    from backend.geometry_fitting.projection import temple_plane_arc
    pts=np.array([[65,0,0],[65,0,-100],[65,-12,-138]])
    expected=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
    for scale in (.7,2.1):
        camera=Camera(np.array([-81,12,2,scale,160,160,450]),(320,320),"synthetic perspective")
        assert temple_plane_arc(camera,camera.project(pts),65)==pytest.approx(expected,abs=.01)
