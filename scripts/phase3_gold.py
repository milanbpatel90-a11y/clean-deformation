"""Inspect a topology-preserving Gold correction in native and combined basis poses."""
from pathlib import Path
import hashlib
import json

import numpy as np
import trimesh

from scripts.phase2_geometry import BasisDeformer, Measurements, prepare_scene
from backend.deformer.interface_geometry import arc_length, fit_temple_length, lens_seating, temple_centerline

OUT=Path("reports/production_hardening_phase3")
ROOT=Path("templates/review/GT_001")


def main():
    gold=BasisDeformer(ROOT)
    cases={}
    for label,delta in (("native",{}),("combined",dict(frame_width=142,lens_width=56,lens_height=37,bridge_width=18,temple_length=155))):
        target=Measurements(**(gold.reference_measurements|delta))
        scene,_=gold.deform(target)
        world,_=gold.deform_for_review(target)
        faces={n:m.faces.copy() for n,m in world.geometry.items()}
        row={}
        for side in ("Left","Right"):
            arm,hinge,lens=[world.geometry[side+part] for part in ("Temple","Hinge","Lens")]
            pivot=hinge.bounds.mean(0)
            lengths=world.metadata["physical_arc_mm"][side]
            rim=trimesh.intersections.slice_mesh_plane(world.geometry["Frame"],[np.sign(lens.bounds.mean(0)[0]),0,0],[0,0,0])
            metrics=lens_seating(rim,lens,128)
            # Keep all vertices and faces. Test moving the entire optical solid
            # forward in depth; distinguish residual collisions from a floating lens.
            trials=[]
            for z in (2.,3.,4.):
                probe=lens.copy()
                probe.apply_translation([0,0,z])
                trials.append(dict(shift_mm=z,fit=lens_seating(rim,probe,128)))
            row[side]=dict(target_arc_mm=target.temple_length,arc_before_after_mm=lengths,native_fit=metrics,
                           rigid_depth_trials=trials)
        row["faces_equal"]=all(np.array_equal(faces[k],v.faces) for k,v in world.geometry.items())
        row["vertex_counts_equal"]=all(len(v.vertices)==len(scene.geometry[k].vertices) for k,v in world.geometry.items())
        row["certified"]=False
        world.apply_scale(.001)
        world.metadata={"review_only":True,"vto_approved":False}
        path=Path("output/internal-review")/("gold_"+label+".glb")
        path.parent.mkdir(parents=True,exist_ok=True)
        world.export(path,include_normals=True)
        cases[label]=row
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ("geometry/template.glb","deformation/basis.npz")}
    (OUT/"gt001_repair_report.json").write_text(json.dumps(dict(original_hashes=hashes,cases=cases,
        disposition="Temple correction only; no passing lens release contract. Original basis unchanged."),indent=2))


if __name__=="__main__":
    main()
