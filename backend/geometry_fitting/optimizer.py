"""Compare validated geometry candidates using fixed per-view cameras."""
from dataclasses import dataclass,field
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import cv2
import numpy as np
import trimesh

from backend.deformer.scene import prepare_scene
from backend.geometry_fitting.projection import Camera, VIEWS, project_mask, register, similarity
from backend.geometry_fitting.wire_frame import build, optical_loop
from backend.pipeline.review_generation import export_review, generate_review


@dataclass
class Observation:
    name: str
    mask: np.ndarray
    components: dict=field(default_factory=dict)
    confidence: float=1.
    held_out: bool=False
    landmarks: list=field(default_factory=list)
    optical_areas_filled: bool=True


def observed_parts(scene,obs):
    return None if obs.optical_areas_filled else [name for name in scene.geometry if not name.endswith("Lens")]


def camera_for(scene,obs):
    cam=register(scene,obs.mask,obs.name,obs.landmarks)
    if obs.held_out or obs.landmarks:
        return cam
    # Register pose on the validated starting template once; do not independently
    # refit cameras for each candidate or optimize against the held-out view.
    points=np.vstack([m.vertices for m in scene.geometry.values()])
    x,y,w,h=cv2.boundingRect(obs.mask)
    best=(-1.,cam)
    yaw,pitch=VIEWS[obs.name]
    angles=(0,) if obs.name=="front" else (-12,0,12)
    for dy in angles:
        for dp in ((0,) if obs.name=="front" else (-12,0,12)):
            for roll in ((0,) if obs.name=="front" else (-10,0,10)):
                camera=Camera(np.array([yaw+dy,pitch+dp,roll,1,0,0],float),obs.mask.shape,"silhouette registration")
                projected=camera.project(points)
                scale=min(np.array([w,h])/np.maximum(np.ptp(projected,axis=0),1e-6))
                camera.pose[3:]=[scale,*(np.array([x+w/2,y+h/2])-scale*(projected.min(0)+projected.max(0))/2)]
                score=similarity(obs.mask,project_mask(scene,camera,observed_parts(scene,obs)))["iou"]
                if score>best[0]: best=(score,camera)
    return best[1]


def evaluate(scene,observations,cameras):
    scores=[]
    for obs,cam in zip(observations,cameras):
        metrics=similarity(obs.mask,project_mask(scene,cam,observed_parts(scene,obs)))
        components={}
        for part,mask in obs.components.items():
            if part in scene.geometry and mask.any():
                components[part]=similarity(mask,project_mask(scene,cam,[part]))
        scores.append(dict(view=obs.name,held_out=obs.held_out,confidence=obs.confidence,
            camera=cam.pose.tolist(),camera_registration=cam.calibration,landmark_rmse_px=cam.error_px,
            components=components,**metrics))
    return scores


def fit_review(target,optical_masks,observations,destination,frame_color,template="wire_reference_v1"):
    if not any(o.name=="front" and not o.held_out for o in observations):
        raise ValueError("A frontal fitting reference is required")
    if template not in ("wire_reference_v1","browline_orange"):
        raise ValueError("Unsupported internal template")
    browline=template=="browline_orange"
    if browline:
        from backend.template_library.loader import TemplateLibrary
        from backend.deformer.interface_geometry import projected_surface
        from backend.models import LensContour
        info=TemplateLibrary().load(template)
        native=prepare_scene(trimesh.load_scene(info.glb_path,process=False))
        curves={}
        for side in ("Left","Right"):
            points=np.asarray(projected_surface(native.geometry[side+"Lens"]).exterior.coords)[:-1]
            points=(points-points.min(0))/np.ptp(points,axis=0)
            observed=optical_loop(optical_masks[side.lower()+"_lens"],1)
            vector=points-.5
            angles=np.arctan2(vector[:,1],vector[:,0])
            direction=vector/np.linalg.norm(vector,axis=1)[:,None]
            radius=np.interp(angles,np.arctan2(observed[:,1],observed[:,0]),np.linalg.norm(observed,axis=1),period=2*np.pi)
            curves[side.lower()]=(points,.5+radius[:,None]*direction)
    destination=Path(destination).resolve()
    root=Path(__file__).resolve().parents[2]
    if destination.suffix!=".glb" or not any(p in destination.parents for p in
            (root/"output/internal-review",root/"reports/production_hardening_phase4/samples")):
        raise ValueError("Review output requires an isolated internal directory")
    destination.parent.mkdir(exist_ok=True,parents=True)
    work=root/"output/internal-review"
    work.mkdir(exist_ok=True,parents=True)
    rows=[];cameras=None;best=None
    with TemporaryDirectory(dir=destination.parent if work in destination.parents else work) as folder:
        for mix in ((0.,.12,.25) if browline else (0.,.5,1.)):
            for bend in ((-1.,0.,1.) if browline else (8.,14.,20.)):
                path=Path(folder)/f"{mix}_{bend}.glb"
                try:
                    if browline:
                        contours=LensContour(**{side:((1-mix)*a+mix*b).tolist() for side,(a,b) in curves.items()})
                        requested=target.model_copy(update={"ear_bend_delta":bend})
                        actual=generate_review(requested,path,contours if mix else None)
                    else:
                        scene=build(target,optical_masks,mix,bend,frame_color)
                        actual=export_review(scene,path,target,template)
                except ValueError as exc:
                    rows.append(dict(blend=mix,bend=bend,rejection=str(exc)))
                    continue
                reloaded=prepare_scene(trimesh.load_scene(path,process=False),scale=1000)
                if cameras is None:
                    cameras=[camera_for(reloaded,o) for o in observations]
                scores=evaluate(reloaded,observations,cameras)
                train=[s for s in scores if not s["held_out"]]
                objective=np.average([s["iou"]-.15*s["normalized_contour_error"] for s in train],
                                     weights=[s["confidence"] for s in train])
                rows.append(dict(blend=mix,bend=bend,objective=float(objective),scores=scores))
                if best is None or objective>best[0]:
                    best=(objective,path,actual,len(rows)-1)
        if best is None: raise ValueError("No candidate passed the serialized geometry gates")
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=destination.parent,delete=False) as out:
            tmp=Path(out.name)
        try:
            shutil.copyfile(best[1],tmp);tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)
    return dict(template=template,trials=rows,selected=best[3],actual_mm=best[2],commercially_approved=False)
