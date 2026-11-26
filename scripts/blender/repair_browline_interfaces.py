"""Offline Blender 5.2 operation on the four intersecting Browline objects."""
import json
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = Path("reports/production_hardening_phase2").resolve()
SOURCE = Path("reports/production_hardening/candidates/browline_orange.glb").resolve()
PARTS = ("LeftRim", "RightRim", "LeftNosePad", "RightNosePad")


def overlaps(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-9)
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    pairs = [(i,j) for i,j in tree.overlap(tree) if i < j
             and not set(bm.faces[i].verts).intersection(bm.faces[j].verts)]
    bm.free()
    return pairs


def repair(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    # Work in millimetres for the local cap and exact-union operations.
    for v in obj.data.vertices:
        v.co *= 1000
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-6)
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    pieces = list(bpy.context.selected_objects)
    name = obj.name
    pieces.sort(key=lambda part: len(part.data.polygons), reverse=True)
    caps = []
    for part in pieces:
        bm = bmesh.new()
        bm.from_mesh(part.data)
        boundary = [e for e in bm.edges if e.is_boundary]
        faces = bmesh.ops.holes_fill(bm, edges=boundary, sides=0)["faces"] if boundary else []
        if any(not e.is_manifold for e in bm.edges):
            raise ValueError(f"{part.name}: could not isolate a closed shell")
        caps.append(len(faces))
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(part.data)
        bm.free()
    base = pieces[0]
    bpy.context.view_layer.objects.active = base
    steps = []
    for tool in pieces[1:]:
        mod = base.modifiers.new("Join overlapping local shells", "BOOLEAN")
        mod.operation = "UNION"
        mod.solver = "EXACT"
        mod.object = tool
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(tool, do_unlink=True)
        steps.append(len(overlaps(base)))
    base.name = name
    bm = bmesh.new()
    bm.from_mesh(base.data)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.to_mesh(base.data)
    bm.free()
    for v in base.data.vertices:
        v.co /= 1000
    base.data.update()
    return dict(component=name, shells=len(pieces), capped_loops=caps, bvh_after_each_union=steps,
                triangulated_bvh_pairs=len(overlaps(base)))


def render(label, highlighted, hinge=None):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.light = "STUDIO"
    scene.render.resolution_x, scene.render.resolution_y = 720, 420
    scene.render.resolution_percentage = 100
    camera = bpy.data.cameras.new("Review camera")
    obj = bpy.data.objects.new("Review camera", camera)
    scene.collection.objects.link(obj)
    center = Vector((0,0,0))
    if hinge is not None:
        hardware = bpy.data.objects[hinge]
        center = hardware.matrix_world @ (sum((Vector(v) for v in hardware.bound_box),Vector()) / 8)
    obj.location = center + Vector((.04,-.18,.04))
    obj.rotation_euler = (center - obj.location).to_track_quat('-Z','Y').to_euler()
    camera.type, camera.ortho_scale, camera.clip_start = "ORTHO", (.165 if hinge is None else .014), .0001
    scene.camera = obj
    material = bpy.data.materials.new("Highlighted crossing")
    material.diffuse_color = (1,.01,.01,1)
    saved = []
    for name, pairs in highlighted.items():
        mesh = bpy.data.objects[name].data
        mesh.materials.append(material)
        for idx in {i for pair in pairs for i in pair}:
            poly = mesh.polygons[idx]
            saved.append((poly,poly.material_index))
            poly.material_index = len(mesh.materials)-1
    scene.render.filepath = str(OUT/(label+".png"))
    bpy.ops.render.render(write_still=True)
    for poly, original in saved:
        poly.material_index = original
    for name in highlighted:
        bpy.data.objects[name].data.materials.pop(index=len(bpy.data.objects[name].data.materials)-1)
    bpy.data.objects.remove(obj, do_unlink=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
if "--combined-hinges" in sys.argv:
    bpy.ops.import_scene.gltf(filepath=str(OUT/"browline_combined_review.glb"))
    for side in ("Left","Right"):
        render("hinge_combined_"+side.lower(), {}, side+"Hinge")
    sys.exit(0)
bpy.ops.import_scene.gltf(filepath=str(SOURCE))
before = {n: overlaps(bpy.data.objects[n]) for n in PARTS}
render("intersections_before", before)
steps = [repair(bpy.data.objects[n]) for n in PARTS]
after = {n: overlaps(bpy.data.objects[n]) for n in PARTS}
bpy.ops.export_scene.gltf(filepath=str(OUT/"browline_review.glb"), export_format="GLB", export_extras=True)
render("intersections_after", after)
for side in ("Left","Right"):
    render("hinge_native_"+side.lower(), {}, side+"Hinge")
(OUT/"blender_operations.json").write_text(json.dumps(dict(before=before,after=after,operations=steps),indent=2))
