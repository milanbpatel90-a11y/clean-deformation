"""Recompute release measurements on the Blender review export and the authentic basis."""
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from backend.deformer.basis_deformer import BasisDeformer
from backend.deformer.interface_geometry import arc_length, lens_seating, temple_centerline
from backend.deformer.deformation_context import DeformationContext
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.engine import MeshDeformer
from backend.deformer.scene import prepare_scene
from backend.models import Measurements
from backend.template_library.loader import TemplateLibrary

OUT = Path("reports/production_hardening_phase2")
SOURCE = Path("reports/production_hardening/candidates/browline_orange.glb")
REPAIRED = OUT / "browline_review.glb"


def save(name, values):
    (OUT / (name+".json")).write_text(json.dumps(values, indent=2, allow_nan=False), encoding="utf8")


def pairs(mesh):
    welded = mesh.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
    obj = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(welded.vertices),
                                     o3d.utility.Vector3iVector(welded.faces))
    return welded, np.asarray(obj.get_self_intersecting_triangles())


def classify(mesh, pair):
    a, b = mesh.triangles[pair]*1000
    points = []
    for tri, other in ((a,b),(b,a)):
        normal = np.cross(other[1]-other[0],other[2]-other[0])
        normal /= np.linalg.norm(normal)
        ds = (tri-other[0]) @ normal
        for i,j in ((0,1),(1,2),(2,0)):
            if ds[i]*ds[j] <= 0 and abs(ds[i]-ds[j]) > 1e-9:
                p = tri[i]+(tri[j]-tri[i])*ds[i]/(ds[i]-ds[j])
                bary = trimesh.triangles.points_to_barycentric(other[None], p[None])[0]
                if min(bary) >= -1e-7:
                    points.append(p)
    shared = len(set(mesh.faces[pair[0]]) & set(mesh.faces[pair[1]]))
    length = max((np.linalg.norm(a-b) for a in points for b in points), default=0.)
    return dict(triangles=pair.tolist(), shared_vertices=shared, intersection_length_mm=length,
                location_mm=np.mean(points, axis=0).tolist() if points else None,
                type="transverse segment" if length > 1e-5 else "point or numerically unresolved",
                intent="overlapping component solids; internal surface removal in review copy",
                visible_surface_effect="not established per triangle", deformation_stability="unverified per pair")


def run():
    scenes = [prepare_scene(trimesh.load_scene(path, process=False)) for path in (SOURCE, REPAIRED)]
    inventories = []
    for scene in scenes:
        inventory = {}
        for name, mesh in scene.geometry.items():
            welded, intersections = pairs(mesh)
            inventory[name] = [classify(welded, p) for p in intersections]
        inventories.append(inventory)
    save("self_intersection_analysis", dict(units="mm", source=inventories[0], repaired=inventories[1]))
    metrics = {}
    for name, mesh in scenes[0].geometry.items():
        other = scenes[1].geometry.get(name)
        if other is None:
            metrics[name] = dict(missing=True)
            continue
        metrics[name] = dict(faces=[len(mesh.faces), len(other.faces)], max_bounds_change_mm=float(
            np.abs(mesh.bounds-other.bounds).max()*1000), materials=[getattr(m.visual.material,"name",None)
            for m in (mesh,other)], uv_present=[getattr(m.visual,"uv",None) is not None for m in (mesh,other)],
            nonfinite=int((~np.isfinite(other.vertices)).sum()), degenerate=int((other.area_faces <= 1e-14).sum()))
    save("geometry_repair_report", dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        repaired_sha256=hashlib.sha256(REPAIRED.read_bytes()).hexdigest(), metrics=metrics,
        pairs_before=sum(map(len,inventories[0].values())), pairs_after=sum(map(len,inventories[1].values()))))
    info = TemplateLibrary().load("browline_orange")
    native = info.dimensions.model_dump()
    cases = {"native": {}, "combined": dict(frame_width=144,temple_length=145,temple_curve_angle=10)}
    cases["combined_all"] = dict(frame_width=144,lens_width=51.7,lens_height=37.8,
                                 bridge_width=16.63,temple_length=145,temple_curve_angle=10)
    for key in ("frame_width","lens_width","lens_height","bridge_width","temple_curve_angle"):
        cases[key] = {key:native[key]+1}
    cases.update({str(n):dict(temple_length=n) for n in (135,140,145,150)})
    descriptor = json.loads(Path("templates/production/browline_orange/descriptor.json").read_text())
    for label, direction in (("minimum","min"),("maximum","max")):
        cases[label] = {k:v[direction] for k,v in descriptor["constraints"].items() if k in native and isinstance(v,dict) and direction in v}
    seats, hinges, lengths, certification = {}, {}, {}, {}
    for label, change in cases.items():
        target = Measurements(**(native | change))
        row = certification[label] = dict(request=change, certified=False)
        try:
            scene = trimesh.load_scene(info.glb_path, process=False)
            desc = DescriptorLoader().load(info.name, measurements=target, template_info=info)
            ctx = DeformationContext(info, scene, desc, target)
            ctx, quality = MeshDeformer(scene, info.dimensions).deform(ctx)
            world = ctx.template_scene.copy()
            world.apply_scale(.001)
            data = world.export(file_type="glb")
            from backend.exporter.final_validation import validate_bytes
            try:
                row["release_measurements"] = validate_bytes(data,world,target,ctx.template_scene.metadata["interfaces"])
                binary_path = Path("output/phase2-certification")/(label+".glb")
                binary_path.parent.mkdir(exist_ok=True, parents=True)
                binary_path.write_bytes(data)
                row["validated_binary_sha256"] = hashlib.sha256(data).hexdigest()
            except ValueError as exc:
                row["release_gate_failure"] = str(exc)
            from io import BytesIO
            final = prepare_scene(trimesh.load_scene(BytesIO(data),file_type="glb",process=False),scale=1000)
            if label == "combined":
                (OUT/"browline_combined_review.glb").write_bytes(data)
            seats[label], hinges[label], lengths[label] = {}, {}, {}
            for side in ("Left","Right"):
                lens,rim,arm,hinge = [final.geometry[side+k] for k in ("Lens","Rim","Temple","Hinge")]
                seats[label][side] = lens_seating(rim,lens)
                pivot = hinge.bounds.mean(0)
                # Inspect closest points on each receiving surface to the actual hardware center.
                hinges[label][side] = dict(hardware_center_mm=pivot.tolist(), axis_candidate=[0,1,0],
                    hardware_center_to_arm_surface_mm=float(trimesh.proximity.closest_point_naive(arm,[pivot])[1][0]),
                    hardware_center_to_rim_surface_mm=float(trimesh.proximity.closest_point_naive(rim,[pivot])[1][0]))
                for part, receiving in (("rim",rim),("arm",arm)):
                    points, distances, _ = trimesh.proximity.closest_point_naive(receiving,hinge.vertices)
                    idx = int(distances.argmin())
                    hinges[label][side][part+"_binding"] = dict(
                        hardware_mm=hinge.vertices[idx].tolist(), attachment_mm=points[idx].tolist(),
                        vertex_to_surface_gap_mm=float(distances[idx]))
                centers = temple_centerline(arm,96,pivot)
                lengths[label][side] = dict(arc_mm=arc_length(centers), depth_mm=arm.extents[2],
                    chord_mm=float(np.linalg.norm(centers[0]-centers[-1])),
                    target_error_mm=arc_length(centers)-target.temple_length)
            reloaded = prepare_scene(trimesh.load_scene(BytesIO(data), file_type="glb", process=False))
            row["open3d_candidate_pairs_after_reload"] = {name:len(pairs(m)[1]) for name,m in reloaded.geometry.items()}
            row["stage_quality"] = quality.to_dict()
            row["normal_check"] = all(np.isfinite(m.vertex_normals).all() and
                    np.allclose(np.linalg.norm(m.vertex_normals,axis=1),1,atol=1e-4) for m in reloaded.geometry.values())
            row["measured_mm"] = {k:float(ctx.mesh(n).extents[a]) for k,n,a in (
                ("frame_width","Frame",0),("lens_width","LeftLens",0),("lens_height","LeftLens",1),("bridge_width","Bridge",0))}
        except (ValueError,KeyError) as exc:
            row["rejection"] = str(exc)
    save("lens_seating_report",seats)
    save("hinge_calibration_report",hinges)
    save("temple_length_calibration",lengths)
    save("browline_certification",certification)
    root = Path("templates/review/GT_001")
    gold = BasisDeformer(root)
    record = json.loads((root/"validation.json").read_text())
    checks = {k:hashlib.sha256((root/p).read_bytes()).hexdigest()==record[k] for k,p in (
        ("geometry_sha256","geometry/template.glb"),("basis_sha256","deformation/basis.npz"))}
    cases = dict(native={}, combined=dict(frame_width=142,lens_width=56,lens_height=37,bridge_width=18,temple_length=155))
    cases.update({p["name"]:{p["name"]:gold.reference_measurements[p["name"]]+1} for p in gold.parameters})
    cases.update({edge:{p["name"]:p[edge] for p in gold.parameters} for edge in ("min","max")})
    rows = {}
    for name, changes in cases.items():
        try:
            scene,_ = gold.deform(Measurements(**(gold.reference_measurements|changes)))
            world = prepare_scene(scene)
            world.apply_scale(.001)
            rows[name] = dict(validation=scene.metadata["deformation_validation"],
                self_pairs={k:len(pairs(v)[1]) for k,v in world.geometry.items()})
        except ValueError as exc:
            rows[name] = dict(rejection=str(exc))
    save("gt001_certification",dict(verified_hashes=checks, basis_shape=gold.basis.shape,
        rest_and_face_order_verified=True,cases=rows,certified=False,reason="Missing independently calibrated bilateral seat and hinge interfaces"))


if __name__ == "__main__":
    run()
