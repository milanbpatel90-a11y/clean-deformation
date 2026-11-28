"""Local internal-review entry point; uses the same serialized geometry gate as release."""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory

import trimesh

from backend.deformer.deformation_context import DeformationContext
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.engine import MeshDeformer
from backend.exporter.glb_exporter import GLBExporter
from backend.template_library.loader import TemplateLibrary


def generate_review(measurements, destination, contours=None):
    library=TemplateLibrary()
    info=library.load("browline_orange")
    if (measurements.shape!=info.shape or measurements.material!=info.material or not measurements.nose_pads):
        raise ValueError("Unsupported template for requested family, material or pad configuration")
    root=Path(__file__).resolve().parents[2]
    destination=Path(destination).resolve()
    allowed=[root/"output"/"internal-review",root/"reports"/"production_hardening_phase3"/"samples",root/"reports"/"production_hardening_phase4"/"samples"]
    if not any(p in destination.parents for p in allowed) or destination.suffix!=".glb":
        raise ValueError("Internal review output must use the dedicated review directory")
    desc=DescriptorLoader().load(info.name, measurements=measurements,template_info=info)
    scene=trimesh.load_scene(info.glb_path,process=False)
    ctx=DeformationContext(info,scene,desc,measurements)
    ctx,quality=MeshDeformer(scene,info.dimensions,continuous=True).deform(ctx,contours)
    if not quality.passed:
        raise ValueError("Review geometry failed stage quality validation")
    ctx.template_scene.metadata.update(review_only=True,vto_approved=False,commercially_approved=False)
    return export_review(ctx.template_scene,destination,measurements,info.name)


def export_review(scene,destination,measurements,name):
    root=Path(__file__).resolve().parents[2]
    destination=Path(destination).resolve()
    allowed=[root/"output"/"internal-review"]+[root/"reports"/f"production_hardening_phase{i}"/"samples" for i in (3,4)]
    if destination.suffix!=".glb" or not any(p in destination.parents for p in allowed):
        raise ValueError("Internal review output requires a dedicated review directory")
    scene.metadata.update(review_only=True,commercially_approved=False,vto_approved=False)
    destination.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        staged=Path(folder)/"candidate.glb"
        GLBExporter().export(scene,staged,measurements,name)
        validator=root/"output/gltf-validation/node_modules/gltf-validator"
        command="require(process.argv[1]).validateBytes(new Uint8Array(require('fs').readFileSync(process.argv[2]))).then(r=>console.log(r.issues.numErrors))"
        result=subprocess.run(["node","-e",command,str(validator),str(staged)],capture_output=True,text=True,timeout=60)
        if result.returncode or result.stdout.strip()!="0":
            raise ValueError("Internal review GLB failed or could not run Khronos format validation")
        os.replace(staged,destination)
    return scene.metadata["actual_final_measurements"]
