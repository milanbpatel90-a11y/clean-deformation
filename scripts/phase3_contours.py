"""Evaluate independent unit-box optical contours through the real GLB exporter."""
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from backend.deformer.interface_geometry import projected_surface
from backend.deformer.scene import prepare_scene
from backend.models import LensContour,Measurements
from backend.pipeline.review_generation import generate_review
from backend.template_library.loader import TemplateLibrary

OUT=Path("reports/production_hardening_phase3")


def main():
    info=TemplateLibrary().load("browline_orange")
    scene=prepare_scene(trimesh.load_scene(info.glb_path,process=False))
    native={}
    for side in ("Left","Right"):
        pts=np.asarray(projected_surface(scene.geometry[side+"Lens"]).exterior.coords)[:-1]
        native[side.lower()]=(pts-pts.min(0))/np.ptp(pts,axis=0)
    angle=np.linspace(0,2*np.pi,80,endpoint=False)
    circle=np.array([np.cos(angle),np.sin(angle)]).T
    cases={"native_outline":native, "oval":dict(left=(circle+1)/2,right=(circle+1)/2)}
    for power in (2.8,3.5):
        loop=(np.sign(circle)*abs(circle)**(2/power)+1)/2
        cases[f"rounded_rectangle_{power}"]=dict(left=loop,right=loop)
    for power in (2.,2.8):
        for mix in (.20,.45):
            loops={}
            for side,points in native.items():
                v=points-.5
                radius=(abs(v[:,0])**power+abs(v[:,1])**power)**(1/power)
                boundary=.5+v*(.5/radius[:,None])
                loops[side]=points*(1-mix)+boundary*mix
            cases[f"browline_superellipse_{power}_{mix}"]=loops
    for factor in (.02,.08):
        points=native["left"].copy()
        points[:,0]+=factor*np.sin(np.pi*points[:,0])*np.sin(2*np.pi*points[:,1])
        cases[f"asymmetric_{factor}"]=dict(left=points,right=native["right"])
    cases["crossed"]=dict(left=np.array([[0,0],[1,1],[1,0],[0,1]]*2),right=[])
    rows={}
    for name,contours in cases.items():
        start=time.perf_counter()
        try:
            result=generate_review(Measurements(**info.dimensions.model_dump(),shape=info.shape,material=info.material),
                OUT/"samples"/(name+".glb"),LensContour(**{k:np.asarray(v).tolist() for k,v in contours.items()}))
            row=dict(valid=True,geometry=result)
        except ValueError as exc:
            row=dict(valid=False,reason=str(exc))
            previous=OUT/"samples"/(name+".glb")
            if previous.is_file():
                previous.replace(Path("output/internal-review")/(name+"_previous.glb"))
        row["seconds"]=time.perf_counter()-start
        rows[name]=row
    (OUT/"custom_contour_validation.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
