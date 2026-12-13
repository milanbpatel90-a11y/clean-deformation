"""Produce isolated, paired temple review assets. Never changes registry or production models."""
import json
from pathlib import Path
import struct

import numpy as np
import trimesh

from backend.deformer.basis_deformer import BasisDeformer
from backend.deformer.scene import prepare_scene
from backend.deformer.temple_repair import Arm, fit_arm, prepare_arm, separate_pair
from backend.exporter.final_validation import validate_intersections
from backend.models import Measurements
from backend.pipeline.review_generation import generate_review
from backend.template_library.loader import TemplateLibrary
from scripts.audit_templates import ROOT, T, digest, read, validate_format

OUT = ROOT / "output/internal-review/temples"
REPORT = ROOT / "reports/temple_review"
SIDES = ("Left", "Right")

# Rigid placement of reconstructed shafts only. Distances fitted on the recorded
# sources in mm; no individual vertices are pulled towards an assumed hinge.
# (inward translation, posterior translation)
PLACEMENT = {
    "cat_eye_gold": (0, 2.21),
    "geometric_metal": (0, 1.73),
    "oversized_clear": (.075, 0),
    "round_wire_metal": (.072, 0),
    "rectangle_metal": (0, 3),
    "slim_rectangle_steel": (0, 3),
}



def sources(name):
    library = TemplateLibrary(T)
    if name == "GT_001":
        root = T/"review"/name
        gold = BasisDeformer(root)
        request = Measurements(**gold.reference_measurements)
        scene, quality = gold.deform(request)
        if not quality.passed:
            raise ValueError("Gold basis failed")
        return root/"geometry/template.glb", prepare_scene(scene), request.temple_length, True
    info = library.load(name)
    path = Path(info.glb_path)
    if name == "browline_orange":
        request = Measurements(**info.dimensions.model_dump(), shape=info.shape, material=info.material)
        sample = OUT/"browline-full.glb"
        generate_review(request, sample)
        return path, prepare_scene(trimesh.load_scene(sample, process=False), scale=1000), request.temple_length, True
    scene = prepare_scene(trimesh.load_scene(path, process=False), scale=1000 if name=="rectangle_plastic" else 1)
    if name == "round_wire_metal":
        for mesh in scene.geometry.values():
            mesh.apply_scale([1, 1, -1])
    if name == "rectangle_plastic":
        arms = separate_pair(scene.geometry["Temple_Right_Mesh"])
        for side, mesh in zip(SIDES, arms):
            scene.add_geometry(mesh, geom_name=side+"Temple", node_name=side+"Temple")
    return path, scene, info.dimensions.temple_length, False


def validate_pair(path, target, pivots):
    fmt = validate_format(path)
    if fmt["errors"] or fmt["warnings"]:
        raise ValueError(str(fmt))
    scene = prepare_scene(trimesh.load_scene(path, process=False), scale=1000)
    if set(scene.geometry) != {"LeftTemple","RightTemple"}:
        raise ValueError("Incomplete pair")
    validate_intersections(scene)
    measured = {}
    dense = {}
    for side, sign in zip(SIDES, (-1,1)):
        mesh = scene.geometry[side+"Temple"]
        if not np.isfinite(mesh.vertices).all() or not np.all(mesh.vertices[:,0]*sign > 0):
            raise ValueError("Invalid side or vertex")
        if not mesh.is_volume or mesh.body_count != 1 or mesh.area_faces.min() <= 1e-9:
            raise ValueError(f"{side}: not a single closed solid")
        arm = Arm(mesh, "reloaded", pivots[side])
        length = arm.measure(128)
        if not np.isfinite(length) or abs(length-target) > 1:
            raise ValueError(f"{side}: {length} mm outside tolerance")
        dense[side] = arm.measure(256)
        if not np.isfinite(dense[side]) or abs(dense[side]-target) > 1:
            raise ValueError(f"{side}: dense arc recheck failed")
        measured[side] = length
    if abs(measured["Left"]-measured["Right"]) > .5:
        raise ValueError("Bilateral mismatch")
    return dict(format=fmt, measured_mm=measured, dense_256_mm=dense,
                max_error_mm=max(abs(v-target) for v in [*measured.values(), *dense.values()]))


def assembly_preview(name, scene, path, sides):
    """Place the inspected arms in context. This export has no production fit claim."""
    from scripts.audit_templates import triangle_keys
    output = trimesh.Scene()
    arms = prepare_scene(trimesh.load_scene(path, process=False), scale=1000)
    for key, mesh in scene.geometry.items():
        if key in ("LeftTemple","RightTemple"):
            continue
        if name == "rectangle_plastic":
            if key in ("Cube","Temple_Right_Mesh"):
                continue
            if key == "Temple_Left_Mesh":
                for side, lens in zip(SIDES, separate_pair(mesh)):
                    output.add_geometry(lens, geom_name=side+"Lens", node_name=side+"Lens")
                continue
            key = {"Temple_Left":"Frame", "Frame_Mesh":"Hardware",
                   "Lens_Left_Mesh":"Inserts", "Lens_Right_Mesh":"Fasteners"}[key]
        if name == "GT_001" and key.startswith(("Left","Right")):
            key = ("Left"+key[5:]) if key.startswith("Right") else ("Right"+key[4:])
        if name == "oversized_clear" and key.endswith("Hinge"):
            key = key.replace("Hinge","NasalHardware")
        if key == "Frame" and name in {"cat_eye_gold","oversized_clear","rectangle_metal",
                                      "round_wire_metal","slim_rectangle_steel"}:
            other = set().union(*(triangle_keys(scene.geometry[k]) for k in ("LeftRim","RightRim","Bridge")))
            keep = np.array([k not in other for k in triangle_keys(mesh)])
            if not keep.any():
                continue
            mesh = mesh.copy()
            mesh.update_faces(keep)
            mesh.remove_unreferenced_vertices()
        output.add_geometry(mesh.copy(), geom_name=key, node_name=key)
    for side in SIDES:
        key = side+"Temple"
        output.add_geometry(arms.geometry[key], geom_name=key, node_name=key)
    output.metadata.update(review_only=True, vto_approved=False, commercially_approved=False)
    output.apply_scale(.001)
    dest = OUT / (name+"-assembly.glb")
    output.export(dest, file_type="glb")
    fmt = validate_format(dest)
    if fmt["errors"]:
        raise ValueError(f"Preview serialization failed: {fmt}")
    # Recheck the entire exported shaft against every front triangle. A small
    # clearance is an assembly preview check only, never evidence of a joint.
    final = prepare_scene(trimesh.load_scene(dest, process=False), scale=1000)
    front = trimesh.collision.CollisionManager()
    for key, mesh in final.geometry.items():
        if key not in ("LeftTemple", "RightTemple"):
            front.add_object(key, mesh)
    for side in SIDES:
        arm = final.geometry[side+"Temple"]
        distance, part = front.min_distance_single(arm, return_name=True)
        collision, contacts = front.in_collision_single(arm, return_names=True)
        sides[side].update(nearest_part=part, min_distance_mm=float(distance),
                           intersecting_parts=sorted(contacts))
        hinge = final.geometry.get(side+"Hinge")
        sides[side]["named_hinge"] = None
        if hinge is not None:
            hardware = trimesh.collision.CollisionManager()
            hardware.add_object("hinge", hinge)
            sides[side]["named_hinge"] = dict(triangles=len(hinge.faces),
                gap_mm=float(hardware.min_distance_single(arm)),
                contact=bool(hardware.in_collision_single(arm)))
        if name in PLACEMENT and (collision or not .001 < distance <= .1):
            raise ValueError(f"{side} clearance check failed: {distance} mm against {part}")
    return dict(format=fmt, sha256=digest(dest), hinge_fit_approved=False)


def run_one(name):
    source, scene, target, has_pivot = sources(name)
    if name in PLACEMENT:
        inventory = read(ROOT/"reports/template_certification/inventory.json")
        expected = next(row["sha256"] for row in inventory if row["file"] == source.relative_to(ROOT).as_posix())
        if digest(source) != expected:
            raise ValueError("Recalibrate placement for the changed source")
    pair = trimesh.Scene()
    pivots, details = {}, {}
    for side in SIDES:
        # Gold uses opposite labels. Map both arms and pivots
        # to the repository's left = negative X convention without mirroring geometry.
        original = ({"Left":"Right", "Right":"Left"}[side] if name == "GT_001" else side)
        mesh = scene.geometry[original+"Temple"]
        if has_pivot:
            mesh = mesh.copy()
            mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=6)
            if mesh.volume < 0:
                mesh.invert()
            arm = Arm(mesh, "authored shaft", scene.geometry[original+"Hinge"].bounds.mean(0))
        else:
            arm = prepare_arm(mesh)
        pivots[side] = arm.pivot
        before = arm.measure()
        fixed = fit_arm(arm, target) if abs(before-target) > .05 else arm
        inward, posterior = PLACEMENT.get(name, (0,0))
        shift = [inward if side=="Left" else -inward, 0, -posterior]
        fixed.mesh.apply_translation(shift)
        details[side] = dict(source_side=original, method=arm.method, before_fit_mm=before,
                             placement_mm=shift,
                             pivot_mm=arm.pivot.tolist() if has_pivot else None)
        fixed.mesh.visual = trimesh.visual.ColorVisuals(mesh=fixed.mesh, face_colors=[70,80,92,255])
        pair.add_geometry(fixed.mesh, geom_name=side+"Temple", node_name=side+"Temple")
    pair.apply_scale(.001)
    pair.metadata.update(review_only=True, commercially_approved=False, vto_approved=False,
                         source_sha256=digest(source), coordinate_units="m", target_mm=target)
    path = OUT / (name+".glb")
    pair.export(path, file_type="glb", include_normals=True)
    result = dict(name=name, source=source.relative_to(ROOT).as_posix(), source_sha256=digest(source),
                  candidate_sha256=digest(path), target_mm=target, sides=details,
                  reference="hardware center" if has_pivot else "shaft end estimate",
                  production_approved=False)
    try:
        checks = validate_pair(path, target, pivots)
        result.update(checks, pair_verdict="PASS")
        result["preview"] = assembly_preview(name, scene, path, details)
    except Exception as exc:
        result.update(pair_verdict="HOLD", reason=str(exc))
    return result


def raw_screen():
    rows = []
    for path in sorted((T/"raw").glob("*.glb")):
        with path.open("rb") as f:
            header = f.read(20)
            doc = json.loads(f.read(struct.unpack_from("<I", header, 12)[0]))
        names = {n.get("name") for n in doc["nodes"] if "mesh" in n}
        rows.append(dict(file=path.name, sha256=digest(path),
                         named_pair={"LeftTemple","RightTemple"} <= names,
                         status="HOLD: unregistered source, no verified arm mapping and dimensions"))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    records = []
    for name in [r["name"] for r in read(T/"registry.json")] + ["GT_001"]:
        try:
            record = run_one(name)
        except Exception as exc:
            record = dict(name=name, pair_verdict="HOLD", production_approved=False, reason=str(exc))
        records.append(record)
        print(name, record["pair_verdict"], record.get("reason",record.get("measured_mm")), flush=True)
    report = dict(scope="Isolated paired arms only. No full-frame, hinge attachment, rights or live VTO approval.",
                  pairs=records, raw=raw_screen())
    (REPORT/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if any(r["pair_verdict"] != "PASS" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
