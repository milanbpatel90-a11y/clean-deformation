"""Render internal review inputs and inspect a Gold groove cut without editing delivery assets."""
from pathlib import Path
import json
import bpy
from mathutils import Vector

root=Path("reports/production_hardening_phase3").resolve()


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))


def render(label):
    scene=bpy.context.scene
    scene.render.engine="BLENDER_WORKBENCH"
    scene.display.shading.color_type="MATERIAL"
    cam=bpy.data.cameras.new("Review camera")
    obj=bpy.data.objects.new("Review camera",cam)
    scene.collection.objects.link(obj)
    obj.location=(.075,-.30,.085)
    center=Vector((0,.02,0))
    obj.rotation_euler=(center-obj.location).to_track_quat('-Z','Y').to_euler()
    cam.type,cam.ortho_scale,cam.clip_start="ORTHO",.20,.0001
    scene.camera=obj
    scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage=800,470,100
    scene.render.filepath=str(root/(label+".png"))
    bpy.ops.render.render(write_still=True)


load(Path("templates/production/browline_orange/template.glb"))
render("browline_before")
load(root/"samples/asymmetric_0.02.glb")
render("browline_after")
load(Path("output/internal-review/gold_native.glb"))
render("gold_before_groove")
frame=bpy.data.objects["Frame"]
before=len(frame.data.vertices)
for side in ("Left","Right"):
    lens=bpy.data.objects[side+"Lens"]
    cutter=lens.copy()
    cutter.data=lens.data.copy()
    bpy.context.collection.objects.link(cutter)
    for vertex in cutter.data.vertices:
        vertex.co+=.00004*vertex.normal
    bpy.context.view_layer.objects.active=frame
    mod=frame.modifiers.new("Optical groove trial","BOOLEAN")
    mod.operation,mod.solver,mod.object="DIFFERENCE","EXACT",cutter
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter,do_unlink=True)
after=len(frame.data.vertices)
render("gold_after_groove")
bpy.ops.export_scene.gltf(filepath=str(Path("output/internal-review/gold_groove_trial.glb").resolve()),export_format="GLB",export_extras=True)
(root/"gold_blender_trial.json").write_text(json.dumps(dict(frame_vertices_before=before,frame_vertices_after=after,
    basis_order_preserved=False,approved=False,disposition="Diagnostic subtraction changes Frame topology; original basis bundle preserved."),indent=2))
