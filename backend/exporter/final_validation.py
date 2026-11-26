"""Independently measure the world-space geometry reloaded from serialized GLB."""
from io import BytesIO

import numpy as np
import trimesh
from shapely.geometry import MultiPoint, Polygon

from backend.deformer.scene import prepare_scene


def validate_bytes(data, expected, target, interfaces=None):
    scene = prepare_scene(trimesh.load(BytesIO(data), file_type="glb", force="scene", process=False))
    expected = prepare_scene(expected)
    if set(scene.geometry) != set(expected.geometry):
        raise ValueError("Reloaded GLB component names differ from the deformed scene")
    seen = set()
    for name, mesh in scene.geometry.items():
        source = expected.geometry[name]
        if (mesh.vertices.shape != source.vertices.shape or not np.array_equal(mesh.faces, source.faces)
                or not np.allclose(mesh.vertices, source.vertices, atol=1e-7, rtol=1e-6)):
            raise ValueError(f"{name}: geometry changed during GLB serialization")
        if not np.isfinite(mesh.vertices).all() or not len(mesh.faces):
            raise ValueError(f"{name}: empty or non-finite geometry")
        if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
            raise ValueError(f"{name}: triangle index out of range")
        if np.any(mesh.area_faces <= 1e-14):
            raise ValueError(f"{name}: degenerate triangles")
        for triangle in mesh.triangles.round(8):
            key = tuple(sorted(map(tuple, triangle)))
            if key in seen:
                raise ValueError(f"{name}: duplicate rendered triangle")
            seen.add(key)
    meshes = scene.geometry
    front = [meshes[name].bounds for name in ("Frame", "Bridge", "LeftRim", "RightRim") if name in meshes]
    if not front:
        raise ValueError("Missing front frame geometry")
    actual = {"frame_width": (max(b[1, 0] for b in front) - min(b[0, 0] for b in front)) * 1000}
    checks = [("frame_width", target.frame_width, 0.5)]
    for side in ("Left", "Right"):
        for part in ("Lens", "Temple"):
            if side + part not in meshes:
                raise ValueError(f"Missing {side}{part}")
        w, h = meshes[side + "Lens"].extents[:2] * 1000
        for label, value in (("lens_width", w), ("lens_height", h)):
            key = side.lower() + "_" + label
            actual[key] = value
            checks.append((key, getattr(target, label), 0.5))
    if "Bridge" in meshes:
        actual["bridge_width"] = meshes["Bridge"].extents[0] * 1000
        checks.append(("bridge_width", target.bridge_width, 0.5))
    for key, requested, tolerance in checks:
        if not np.isfinite(requested) or abs(actual[key] - requested) > tolerance:
            raise ValueError(f"{key}: measured {actual[key]:.3f} mm, target {requested:.3f} mm")
    if interfaces is not None:
        actual.update(validate_interfaces(scene, target, interfaces))
        for name, mesh in scene.geometry.items():
            if getattr(mesh.visual, "material", None) is None:
                raise ValueError(f"{name}: missing material")
        validate_intersections(scene)
    return actual


def validate_intersections(scene):
    """Reject intersecting triangles in each component and between components."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ValueError("Production collision validation requires Open3D") from exc
    parts = []
    for name, mesh in scene.geometry.items():
        welded = mesh.copy()
        welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
        surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(welded.vertices),
                                            o3d.utility.Vector3iVector(welded.faces))
        if surface.is_self_intersecting():
            raise ValueError(f"{name}: self-intersecting triangles")
        for other_name, other in parts:
            if surface.is_intersecting(other):
                raise ValueError(f"Uncertified contact between {other_name} and {name}")
        parts.append((name, surface))


def validate_interfaces(scene, target, contract):
    """Check authored vertex bindings on the final, metre-space export scene."""
    if not contract:
        raise ValueError("Missing calibrated lens seats, hinge bindings and temple centerlines")
    actual = {}
    for side in ("Left", "Right"):
        try:
            rules = contract[side]
            def points(binding):
                mesh = scene.geometry[binding["part"]]
                idx = np.asarray(binding["vertices"])
                if idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(mesh.vertices):
                    raise ValueError(f"{side}: invalid calibrated vertex binding")
                return mesh.vertices[idx] * 1000
            centers = np.array([points(group).mean(0) for group in rules["temple_sections"]])
            if len(centers) < 3:
                raise ValueError(f"{side}: temple centerline requires at least three cross sections")
            length = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
            drift = float(np.linalg.norm(points(rules["frame_hinge"]).mean(0) - points(rules["temple_root"]).mean(0)))
            seat = Polygon(points(rules["lens_seat"])[:, :2])
            lens = MultiPoint(scene.geometry[side + "Lens"].vertices[:, :2] * 1000)
            if not seat.is_valid or not seat.buffer(0.05).covers(lens):
                raise ValueError(f"{side}: lens protrudes outside its calibrated seating boundary")
            if abs(length - target.temple_length) > 1 or drift > 0.5:
                raise ValueError(f"{side}: temple length {length:.3f} mm, attachment drift {drift:.3f} mm")
            actual[side.lower() + "_temple_length"] = length
            actual[side.lower() + "_hinge_drift"] = drift
        except KeyError as exc:
            raise ValueError(f"{side}: incomplete calibrated interface {exc}") from exc
    return actual
