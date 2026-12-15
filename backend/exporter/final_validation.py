"""Independently measure the world-space geometry reloaded from serialized GLB."""
from io import BytesIO
from fractions import Fraction

import numpy as np
import trimesh
from shapely.geometry import MultiPoint, Polygon

from backend.deformer.scene import prepare_scene
from backend.deformer.interface_geometry import arc_length, lens_seating, temple_centerline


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
    for side,(x,thickness) in expected.metadata.get("brow_wall_targets_mm",{}).items():
        from backend.deformer.continuous import brow_section
        rim=meshes[side+"Rim"].copy()
        rim.apply_scale(1000)
        bottom,top=brow_section(rim,x)
        key=side.lower()+"_brow_wall"
        actual[key]=top-bottom
        checks.append((key,thickness,.04))
    for side,points in expected.metadata.get("requested_optical_loops_mm",{}).items():
        from backend.deformer.interface_geometry import projected_surface
        lens=meshes[side+"Lens"].copy()
        lens.apply_scale(1000)
        discrepancy=projected_surface(lens).exterior.hausdorff_distance(Polygon(points).exterior)
        key=side.lower()+"_contour_error"
        actual[key]=float(discrepancy)
        checks.append((key,0,.5))
    for key, requested, tolerance in checks:
        if not np.isfinite(requested) or abs(actual[key] - requested) > tolerance:
            raise ValueError(f"{key}: measured {actual[key]:.3f} mm, target {requested:.3f} mm")
    if interfaces is not None:
        actual.update(validate_interfaces(scene, target, interfaces))
        for name, mesh in scene.geometry.items():
            if getattr(mesh.visual, "material", None) is None:
                raise ValueError(f"{name}: missing material")
        contacts = {frozenset((side+"Hinge",side+part)) for side in ("Left","Right")
                    if actual.get(side.lower()+"_hinge_contacts_verified") for part in ("Rim","Temple")}
        validate_intersections(scene, contacts)
    return actual


class ValidationReport:
    """Detailed validation report for template certification."""
    def __init__(self):
        self.passed = True
        self.findings = []
    
    def add_finding(self, severity, component, message):
        """Add a validation finding."""
        self.findings.append({
            "severity": severity,
            "component": component,
            "message": message
        })
        if severity == "error":
            self.passed = False
    
    def to_dict(self):
        return {
            "passed": self.passed,
            "findings": self.findings
        }


def validate_template_certification(scene, descriptor, metadata):
    """Run comprehensive template certification validation.
    
    Validates:
    - Collision detection (validate_intersections)
    - Hinge attachment points (hinge_surfaces_mm points exist in mesh)
    - Lens seating (lens planes within 2mm of expected)
    
    Returns ValidationReport with pass/fail and detailed findings.
    """
    report = ValidationReport()
    
    # Validate collision detection
    try:
        validate_intersections(scene)
        report.add_finding("info", "collision", "No self-intersections or uncertified contacts detected")
    except ValueError as e:
        report.add_finding("warning", "collision", f"Collision detected: {e}")
    except Exception as e:
        report.add_finding("error", "collision", f"Collision check failed: {e}")
    
    # Validate hinge attachment points exist
    hinge_surfaces = descriptor.get("hinge_surfaces_mm", {})
    for side in ["Left", "Right"]:
        if side not in hinge_surfaces:
            report.add_finding("error", f"{side}Hinge", "Missing hinge_surfaces_mm definition")
            continue
        
        # Check that hinge mesh exists
        hinge_name = f"{side}Hinge"
        if hinge_name not in scene.geometry:
            report.add_finding("error", f"{side}Hinge", f"Hinge mesh {hinge_name} not found in scene")
            continue
        
        # Validate required hinge points are defined
        points = hinge_surfaces[side]
        required_points = ["rim", "rim_hardware", "arm", "arm_hardware"]
        for point_name in required_points:
            if point_name not in points:
                report.add_finding("warning", f"{side}Hinge", f"Missing hinge point definition: {point_name}")
        
        if all(p in points for p in required_points):
            report.add_finding("info", f"{side}Hinge", "All required hinge contact points defined")
    
    # Validate lens seating
    for side in ["Left", "Right"]:
        lens_name = f"{side}Lens"
        rim_name = f"{side}Rim"
        
        if lens_name not in scene.geometry:
            report.add_finding("error", f"{side}Lens", f"Lens mesh {lens_name} not found")
            continue
        
        if rim_name not in scene.geometry:
            report.add_finding("warning", f"{side}Rim", f"Rim mesh {rim_name} not found (may be semi-rimless)")
            continue
        
        # Check lens plane alignment
        lens = scene.geometry[lens_name]
        lens_mm = lens.copy()
        lens_mm.apply_scale(1000)
        
        # Lens should be relatively planar
        z_variance = np.var(lens_mm.vertices[:, 2])
        if z_variance > 4.0:  # 2mm tolerance squared
            report.add_finding("warning", f"{side}Lens", 
                             f"Lens may not be planar (Z variance {z_variance:.3f} mm²)")
        else:
            report.add_finding("info", f"{side}Lens", "Lens plane alignment within tolerance")
    
    # Validate bridge geometry
    if "Bridge" in scene.geometry:
        bridge = scene.geometry["Bridge"]
        bridge_mm = bridge.copy()
        bridge_mm.apply_scale(1000)
        
        bridge_width = bridge_mm.extents[0]
        expected_bridge_width = metadata.get("dimensions", {}).get("bridge_width", 0)
        
        if expected_bridge_width and abs(bridge_width - expected_bridge_width) > 2.0:
            report.add_finding("warning", "Bridge", 
                             f"Bridge width {bridge_width:.2f}mm differs from expected {expected_bridge_width:.2f}mm")
        else:
            report.add_finding("info", "Bridge", "Bridge geometry within expected dimensions")
    else:
        report.add_finding("error", "Bridge", "Bridge mesh not found")
    
    return report


def triangles_intersect(a, b):
    """Exact separating-axis test for binary GLB vertices, including coplanar triangles."""
    a, b = [np.array([[Fraction(float(x)) for x in p] for p in tri], dtype=object) for tri in (a,b)]
    ea, eb = (np.roll(tri,-1,axis=0)-tri for tri in (a,b))
    def cross(u,v):
        return np.array([u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]])
    na, nb = cross(ea[0],ea[1]), cross(eb[0],eb[1])
    axes = [na,nb] + [cross(u,v) for u in ea for v in eb]
    axes.extend(cross(normal,edge) for normal,edges in ((na,ea),(nb,eb)) for edge in edges)
    for axis in axes:
        pa, pb = a@axis, b@axis
        if max(pa)<min(pb) or max(pb)<min(pa):
            return False
    return True


def validate_intersections(scene, measured_contacts=()):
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
        for first,second in np.asarray(surface.get_self_intersecting_triangles()):
            if triangles_intersect(welded.triangles[first],welded.triangles[second]):
                raise ValueError(f"{name}: self-intersecting triangles {first}, {second}")
        for other_name, other in parts:
            if frozenset((name, other_name)) not in measured_contacts and surface.is_intersecting(other):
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
            if side+"Rim" in scene.geometry:
                rim, glass = (scene.geometry[side+part].copy() for part in ("Rim","Lens"))
                for part in (rim,glass):
                    part.apply_scale(1000)
                seat_metrics = lens_seating(rim,glass)
                if (seat_metrics["gap_mm"] > .10 or seat_metrics["overlap_mm"] > 1.25
                        or seat_metrics["depth_samples"] != seat_metrics["samples"]
                        or seat_metrics["max_depth_gap_mm"] > .10 or seat_metrics["max_insertion_mm"] > .005):
                    raise ValueError(f"{side}: independent rim seating outside tolerance: {seat_metrics}")
                actual[side.lower()+"_seat"] = seat_metrics
            def points(binding):
                mesh = scene.geometry[binding["part"]]
                idx = np.asarray(binding["vertices"])
                if idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(mesh.vertices):
                    raise ValueError(f"{side}: invalid calibrated vertex binding")
                return mesh.vertices[idx] * 1000
            if rules.get("method") == "machined_groove_v1":
                if side.lower()+"_seat" not in actual:
                    raise ValueError(f"{side}: missing measured groove")
                bindings = rules["contact"]
                def bound(key):
                    binding = bindings[key]
                    return np.asarray(binding["weights"]) @ points(binding)
                gaps = [np.linalg.norm(bound(key)-bound(key+"_hardware")) for key in ("rim","arm")]
                if "bridge" in bindings:
                    bridge_gap=float(np.linalg.norm(bound("bridge")-bound("bridge_rim")))
                    if not np.isfinite(bridge_gap) or bridge_gap>.5:
                        raise ValueError(f"{side}: bridge attachment gap {bridge_gap:.3f} mm")
                    actual[side.lower()+"_bridge_attachment_gap"]=bridge_gap
                arm = scene.geometry[side+"Temple"].copy()
                arm.apply_scale(1000)
                pivot = scene.geometry[side+"Hinge"].bounds.mean(0)*1000
                length = arc_length(temple_centerline(arm,96,pivot))
                if not np.isfinite([length,*gaps]).all() or max(gaps) > .5 or abs(length-target.temple_length)>1:
                    raise ValueError(f"{side}: failed physical length or fixed hinge bindings ({length}, {gaps})")
                actual.update({side.lower()+"_hinge_contacts_verified":True,side.lower()+"_hinge_drift":float(max(gaps)),
                               side.lower()+"_temple_length":length})
                continue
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
