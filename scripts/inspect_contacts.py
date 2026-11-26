"""Classify geometric contact candidates for anatomical review, without modifying source files."""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from backend.deformer.scene import prepare_scene

root = Path("reports/production_hardening")
results = {}
for source in sorted(Path("templates").glob("*.glb")):
    candidate = root/"candidates"/source.name
    path = candidate if candidate.exists() else source
    scene = prepare_scene(trimesh.load_scene(path, process=False))
    surfaces = []
    parts = {}
    contacts = []
    for name, original in scene.geometry.items():
        mesh = original.copy()
        mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
        surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices),
                                            o3d.utility.Vector3iVector(mesh.faces))
        hits = np.asarray(surface.get_self_intersecting_triangles())
        components, _, _ = surface.cluster_connected_triangles()
        parts[name] = dict(self_intersecting_triangle_pairs=len(hits),
            connected_regions=int(np.max(components)) + 1 if len(components) else 0,
            winding_consistent=bool(mesh.is_winding_consistent), watertight=bool(mesh.is_watertight))
        for other_name, other in surfaces:
            if surface.is_intersecting(other):
                contacts.append([name, other_name])
        surfaces.append((name, surface))
    results[path.stem] = dict(asset=path.as_posix(), components=parts, intersecting_part_pairs=contacts,
                               contact_intent="requires anatomical review")
    (root/"contact_inspection.json").write_text(json.dumps(results, indent=2))
