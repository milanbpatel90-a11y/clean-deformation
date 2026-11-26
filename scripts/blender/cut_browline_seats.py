"""Cut a bilateral lens groove trial in a separate copy of the repaired rims."""
import bpy
import bmesh
import sys
from pathlib import Path

root = Path("reports/production_hardening_phase2").resolve()
trial = next((arg.split("=",1)[1] for arg in sys.argv if arg.startswith("--clearance=")),None)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root/"browline_review.glb"))
for side in ("Left", "Right"):
    rim = bpy.data.objects[side+"Rim"]
    cutter = bpy.data.objects[side+"Lens"].copy()
    cutter.data = cutter.data.copy()
    bpy.context.collection.objects.link(cutter)
    # Equal local datum for both solids. Preserve the source lens and give its seat
    # a 0.025 mm normal allowance on the cutting surface.
    for obj in (rim,cutter):
        for vertex in obj.data.vertices:
            vertex.co *= 1000
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=1e-6)
        bm.normal_update()
        if obj == cutter:
            for vertex in bm.verts:
                clearance = float(trial) if side == "Right" and trial else .025
                vertex.co += clearance * vertex.normal
        bm.to_mesh(obj.data)
        bm.free()
    bpy.context.view_layer.objects.active = rim
    mod = rim.modifiers.new("Lens seat clearance", "BOOLEAN")
    mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", cutter
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter,do_unlink=True)
    if "--triangulated" in sys.argv:
        bm = bmesh.new()
        bm.from_mesh(rim.data)
        bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=.00015)
        bmesh.ops.triangulate(bm, faces=list(bm.faces), ngon_method="BEAUTY")
        bm.to_mesh(rim.data)
        bm.free()
    for vertex in rim.data.vertices:
        vertex.co /= 1000
    rim.data.update()
name = "browline_groove_triangulated.glb" if "--triangulated" in sys.argv else "browline_groove_trial.glb"
destination = Path("output")/f"groove_{trial}.glb" if trial else root/name
bpy.ops.export_scene.gltf(filepath=str(destination.resolve()),export_format="GLB",export_extras=True)
