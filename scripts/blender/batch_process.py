"""Run with blender -b --factory-startup --python-exit-code 1 -P scripts/blender/batch_process.py.

Inspect source GLBs first. Export review copies only when Frame contains
triangles also rendered by a named component. Reimport each saved candidate.
"""
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "templates"
REPORT = ROOT / "reports/production_hardening"
REPORT.mkdir(parents=True, exist_ok=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (REPORT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def open_asset(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.scene["metres"] = path.parent.name == "candidates"
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def coordinates(obj):
    # Convert Blender world coordinates back to the glTF axes before reporting.
    points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    return points[:, [0, 2, 1]] * [1, 1, -1]


def faces(obj):
    vertices = coordinates(obj).round(8 if bpy.context.scene.get("metres") else 5).tolist()
    return [tuple(sorted(tuple(vertices[i]) for i in p.vertices)) for p in obj.data.polygons]


def overlaps(objects):
    regions = Counter(key for obj in objects if obj.name != "Frame" for key in faces(obj))
    frame = next((obj for obj in objects if obj.name == "Frame"), None)
    indices = [i for i, key in enumerate(faces(frame)) if key in regions] if frame else []
    return frame, indices


def inspect(path):
    objects = open_asset(path)
    info = {}
    for obj in objects:
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        world = coordinates(obj)
        info[obj.name] = dict(mesh=obj.data.name, parent=obj.parent.name if obj.parent else None,
            world_matrix_blender=[list(row) for row in obj.matrix_world],
            local_matrix_blender=[list(row) for row in obj.matrix_local],
            bounds_gltf=[world.min(0).tolist(), world.max(0).tolist()],
            vertices=len(mesh.verts), faces=len(mesh.faces),
            duplicate_faces=sum((Counter(faces(obj)) - Counter(set(faces(obj)))).values()),
            degenerate_faces=sum(f.calc_area() == 0 for f in mesh.faces),
            loose_vertices=sum(not v.link_faces for v in mesh.verts),
            nonmanifold_edges=sum(not e.is_manifold for e in mesh.edges),
            uv_layers=list(obj.data.uv_layers.keys()),
            materials=[m.name if m else None for m in obj.data.materials])
        mesh.free()
    return dict(sha256=digest(path), objects=info, anchors={o.name: list(o.location) for o in bpy.context.scene.objects if o.name.startswith("Anchor_")}, frame_overlapping_faces=len(overlaps(objects)[1]))


def raw_inventory():
    rows = []
    seen = {}
    for path in sorted((ASSETS / "raw").glob("*.glb")):
        checksum = digest(path)
        with path.open("rb") as stream:
            stream.seek(12)
            length, kind = struct.unpack("<II", stream.read(8))
            doc = json.loads(stream.read(length))
        rows.append(dict(file=path.name, sha256=checksum, duplicate_of=seen.get(checksum),
            meshes=[m.get("name") for m in doc.get("meshes", [])],
            materials=[m.get("name") for m in doc.get("materials", [])],
            embedded_provenance=doc.get("asset", {}), eligibility="unreviewed"))
        seen.setdefault(checksum, path.name)
    return rows


paths = sorted(ASSETS.glob("*.glb"))
before = {p.stem: inspect(p) for p in paths}
save("template_inspection_before.json", dict(prepared=before, raw=raw_inventory()))
after = {}
for path in paths:
    if before[path.stem]["frame_overlapping_faces"]:
        objects = open_asset(path)
        frame, indices = overlaps(objects)
        mesh = bmesh.new()
        mesh.from_mesh(frame.data)
        mesh.faces.ensure_lookup_table()
        bmesh.ops.delete(mesh, geom=[mesh.faces[i] for i in indices], context="FACES")
        if mesh.faces:
            mesh.to_mesh(frame.data)
        else:
            bpy.data.objects.remove(frame, do_unlink=True)
        mesh.free()
        # These legacy prepared assets encode millimetre-sized coordinates.
        # Require a plausible measured front width before converting a copy.
        parts = {obj.name: obj for obj in bpy.context.scene.objects if obj.type == "MESH"}
        rims = np.vstack([coordinates(parts[name]) for name in ("LeftRim", "RightRim")])
        if not 95 <= np.ptp(rims[:, 0]) <= 185:
            raise ValueError(f"Unrecognised legacy scale: {path}")
        bridge = parts["Bridge"]
        bridge_points = np.array([bridge.matrix_world @ vertex.co for vertex in bridge.data.vertices])
        origin = Vector((bridge_points.min(0) + bridge_points.max(0)) / 2)
        conversion = Matrix.Scale(0.001, 4) @ Matrix.Translation(-origin)
        for obj in parts.values():
            world = obj.matrix_world.copy()
            obj.parent = None
            obj.data = obj.data.copy()
            obj.data.transform(conversion @ world)
            obj.matrix_world = Matrix.Identity(4)
            clean = bmesh.new()
            clean.from_mesh(obj.data)
            bmesh.ops.delete(clean, geom=[face for face in clean.faces if face.calc_area() == 0], context="FACES")
            clean.to_mesh(obj.data)
            clean.free()
        for obj in list(bpy.context.scene.objects):
            if obj.type == "EMPTY":
                bpy.data.objects.remove(obj, do_unlink=True)
        # Review landmarks are derived from named geometry; they carry no approval.
        for name, obj in parts.items():
            if name not in {"LeftLens", "RightLens", "LeftHinge", "RightHinge", "Bridge",
                            "LeftNosePad", "RightNosePad", "LeftTemple", "RightTemple"}:
                continue
            points = np.array([v.co for v in obj.data.vertices])
            center = (points.min(0) + points.max(0)) / 2
            label = {"Bridge": "NoseBridge", "LeftLens": "LeftLensCenter",
                     "RightLens": "RightLensCenter"}.get(name, name)
            if name.endswith("Temple"):
                # Blender +Y maps to glTF -Z, toward the ears.
                center = points[points[:, 1] >= np.quantile(points[:, 1], .98)].mean(0)
                label += "Tip"
            empty = bpy.data.objects.new("Anchor_" + label, None)
            empty.location = center
            empty["status"] = "requires_anatomical_review"
            bpy.context.collection.objects.link(empty)
        path = REPORT / "candidates" / path.name
        path.parent.mkdir(exist_ok=True)
        bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_yup=True, export_extras=True)
        after[path.stem] = inspect(path)
        if after[path.stem]["frame_overlapping_faces"]:
            raise RuntimeError(f"Duplicate Frame surfaces survived export: {path}")
    else:
        after[path.stem] = before[path.stem]
save("template_inspection_after.json", after)
