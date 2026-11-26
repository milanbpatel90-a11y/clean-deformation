"""Audit distinct raw source binaries without changing their geometry."""
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("reports/production_hardening")
inventory = json.loads((ROOT / "template_inspection_before.json").read_text())["raw"]
by_hash = {}
rows = []
for item in inventory:
    key = item["sha256"]
    if key not in by_hash:
        scene = trimesh.load_scene(Path("templates/raw") / item["file"], process=False)
        meshes = list(scene.geometry.values())
        names = list(scene.graph.nodes_geometry)
        family = next((family for hint, family in [("cat_eye", "cat eye"), ("round", "round")]
                       if hint in item["file"]), "unclassified")
        by_hash[key] = dict(mesh_instances=names, faces=sum(len(m.faces) for m in meshes),
            nonfinite_vertices=sum(int((~np.isfinite(m.vertices).all(axis=1)).sum()) for m in meshes),
            zero_area_faces=sum(int((m.area_faces == 0).sum()) for m in meshes),
            textured_meshes=sum(getattr(getattr(m.visual,"material",None),"baseColorTexture",None) is not None for m in meshes),
            watertight_meshes=sum(int(m.is_watertight) for m in meshes),
            family_hint_from_filename=family,
            named_anatomy=sorted(set(names) & {"Frame","LeftRim","RightRim","LeftTemple","RightTemple","Bridge","LeftLens","RightLens"}),
            material_count=len(item["materials"]), commercial_license="unverified",
            suitability="requires anatomical mapping, source license and calibration")
    rows.append(dict(file=item["file"], sha256=key, duplicate_of=item["duplicate_of"], **by_hash[key]))
(ROOT/"raw_template_audit.json").write_text(json.dumps(rows, indent=2))
