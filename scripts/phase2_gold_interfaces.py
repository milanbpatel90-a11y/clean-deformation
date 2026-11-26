"""Evaluate the Gold frame's own left and right apertures, including the native side convention."""
import json
from pathlib import Path
import numpy as np
import trimesh

from scripts.phase2_geometry import OUT, BasisDeformer, Measurements, prepare_scene, pairs, save
from backend.deformer.interface_geometry import lens_seating,temple_centerline,arc_length
from backend.exporter.final_validation import triangles_intersect


def main():
    report=json.loads((OUT/"gt001_certification.json").read_text())
    gold=BasisDeformer(Path("templates/review/GT_001"))
    cases={"native":{}, "combined":{"frame_width":142,"lens_width":56,"lens_height":37,"bridge_width":18,"temple_length":155}}
    for key,changes in cases.items():
        target=Measurements(**(gold.reference_measurements|changes))
        scene,_=gold.deform(target)
        world=prepare_scene(scene)
        row=report["cases"][key]
        row["interface_inspection"]={}
        for side in ("Left","Right"):
            values={}
            lens,arm,hinge=[world.geometry[side+n] for n in ("Lens","Temple","Hinge")]
            sign=np.sign(lens.bounds.mean(0)[0])
            rim=trimesh.intersections.slice_mesh_plane(world.geometry["Frame"],[sign,0,0],[0,0,0])
            try:
                values["seat"]=lens_seating(rim,lens,128)
            except ValueError as exc:
                values["seat_rejection"]=str(exc)
            try:
                centers=temple_centerline(arm,96,hinge.bounds.mean(0))
                values["arc_error_mm"]=arc_length(centers)-target.temple_length
            except ValueError as exc:
                values["centerline_rejection"]=str(exc)
            row["interface_inspection"][side]=values
        world.apply_scale(.001)
        confirmed={}
        for name,mesh in world.geometry.items():
            welded,candidates=pairs(mesh)
            confirmed[name]=[ij.tolist() for ij in candidates if triangles_intersect(*welded.triangles[ij])]
        row["exact_self_pairs"]=confirmed
    report["reason"]="Independent physical seating and hinge-to-tip length require validation; see native and combined interface inspections."
    save("gt001_certification",report)


if __name__=="__main__":
    main()
