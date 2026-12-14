"""Create independent world-space geometry for every rendered instance."""
from copy import deepcopy

import trimesh


def prepare_scene(source, aliases=None, *, scale=1.0):
    aliases = aliases or {}
    scene = trimesh.Scene(metadata=deepcopy(source.metadata))
    used = set()
    assigned = set()
    for node in source.graph.nodes_geometry:
        transform, geometry = source.graph[node]
        mesh = source.geometry[geometry].copy()
        mesh.apply_transform(transform)
        if scale != 1.0:
            mesh.apply_scale(scale)
        matches = [key for key, value in aliases.items() if value in (node, geometry)]
        if len(matches) > 1:
            raise ValueError(f"Overlapping component mappings on {node}: {matches}")
        name = matches[0] if matches else node
        if name in used:
            raise ValueError(f"Ambiguous component name {name}")
        used.add(name)
        assigned.update(matches)
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    if set(aliases) - assigned:
        raise ValueError(f"Missing component aliases: {sorted(set(aliases) - assigned)}")
    for node in set(source.graph.nodes) - set(source.graph.nodes_geometry) - {source.graph.base_frame}:
        matrix, _ = source.graph[node]
        matrix = matrix.copy()
        matrix[:3, 3] *= scale
        if node not in used:
            scene.graph.update(frame_to=node, matrix=matrix)
    return scene


def prepare_template(source, descriptor):
    units = descriptor.get("geometry_units", "mm")
    if units not in {"m", "mm"}:
        raise ValueError(f"Unknown source geometry units {units}")
    return prepare_scene(source, descriptor.get("mesh_aliases"), scale=1000.0 if units == "m" else 1.0)


def deformation_meshes(scene, descriptor):
    meshes = dict(scene.geometry)
    regions = descriptor.get("computational_frame")
    if regions:
        if "Frame" in meshes or not regions or len(regions) != len(set(regions)):
            raise ValueError("Ambiguous computational Frame")
        meshes["Frame"] = trimesh.util.concatenate([meshes[name] for name in regions])
    return meshes
