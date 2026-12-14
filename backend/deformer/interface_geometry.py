"""Physical interface measurements in the aligned, millimetre-space eyewear frame."""
import numpy as np
import trimesh
from scipy.optimize import brentq
from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points, polygonize, unary_union


def projected_surface(mesh):
    triangles = (Polygon(t[:, :2]) for t in mesh.triangles)
    return unary_union([p for p in triangles if p.area > 1e-10])


def depth_intervals(triangles, point):
    """Intersect a Z-parallel line with triangles by XY barycentric coordinates."""
    a = triangles[:, 0]
    u, v = triangles[:, 1]-a, triangles[:, 2]-a
    d = point-a[:, :2]
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    valid = np.abs(det) > 1e-12
    divisor = np.where(valid, det, 1.)
    s = (d[:, 0]*v[:, 1]-d[:, 1]*v[:, 0])/divisor
    t = (u[:, 0]*d[:, 1]-u[:, 1]*d[:, 0])/divisor
    hit = valid & (s >= -1e-8) & (t >= -1e-8) & (s+t <= 1+1e-8)
    z = (a[:, 2]+s*u[:, 2]+t*v[:, 2])[hit]
    z = np.unique(z.round(7))
    if len(z) % 2:
        return []
    return list(zip(z[::2], z[1::2]))


def lens_seating(rim, lens, samples=256):
    """Positive distance means a lens-to-aperture gap. Negative means rim overlap."""
    front = projected_surface(rim)
    polygons = [front] if front.geom_type == "Polygon" else front.geoms
    holes = sorted((Polygon(h) for p in polygons for h in p.interiors),
                   key=lambda p: p.area, reverse=True)
    if not holes or (len(holes) > 1 and holes[1].area > holes[0].area * .05):
        raise ValueError("Cannot identify one independent rim aperture")
    glass = projected_surface(lens)
    if glass.geom_type != "Polygon":
        raise ValueError("Lens silhouette is disconnected")
    distances, separations, insertions = [], [], []
    for fraction in np.arange(samples) / samples:
        point = holes[0].exterior.interpolate(fraction, normalized=True)
        distances.append(point.distance(glass.exterior) * (-1 if glass.covers(point) else 1))
        edge = nearest_points(point, glass.exterior)[1]
        xy = (np.array(point.coords[0])+edge.coords[0])/2
        rim_spans = depth_intervals(rim.triangles, xy)
        lens_spans = depth_intervals(lens.triangles, xy)
        if rim_spans and lens_spans:
            overlap = max(min(r[1],l[1])-max(r[0],l[0]) for r in rim_spans for l in lens_spans)
            separations.append(max(0., -overlap))
            insertions.append(max(0., overlap))
    return dict(gap_mm=max(0., max(distances)), overlap_mm=max(0., -min(distances)),
                aperture_area_mm2=holes[0].area, samples=samples, depth_samples=len(insertions),
                max_depth_gap_mm=max(separations, default=None), max_insertion_mm=max(insertions,default=None))


def temple_centerline(mesh, stations=64, pivot=None):
    """Cut a single shaft along canonical depth and measure each closed section centroid."""
    low, high = mesh.bounds[:, 2]
    inset = min(.001, (high-low)*.0001)
    centers = []
    start = high-inset
    if pivot is not None:
        if not low < pivot[2] < high:
            raise ValueError("Hinge pivot lies outside the temple depth range")
        centers.append(np.asarray(pivot))
        start = pivot[2]-4.0
    for z in np.linspace(start, low+inset, stations):
        lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
        rings = list(polygonize([LineString(line[:, :2].round(7)) for line in lines
                                 if np.linalg.norm(line[0]-line[1]) > 1e-9]))
        if len(rings) != 1:
            raise ValueError("Temple does not have a unique closed cross section")
        centers.append([rings[0].centroid.x, rings[0].centroid.y, z])
    return np.array(centers)


def temple_centerline_from_hinge(mesh, hinge_position, requested_temple_length, stations=64):
    """
    Compute temple centerline starting from hinge position.
    Validates arc length matches requested_temple_length within 2mm.
    
    Args:
        mesh: Temple mesh
        hinge_position: 3D position of hinge (x, y, z) in mm
        requested_temple_length: Expected temple length in mm
        stations: Number of sampling stations along the temple
    
    Returns:
        np.ndarray: Array of centerline points
    
    Raises:
        ValueError: If arc length differs from requested by more than 2mm
    """
    centerline = temple_centerline(mesh, stations=stations, pivot=hinge_position)
    computed_length = arc_length(centerline)
    
    if abs(computed_length - requested_temple_length) > 2.0:
        raise ValueError(
            f"Temple arc length {computed_length:.1f}mm differs from requested "
            f"{requested_temple_length:.1f}mm by more than 2mm"
        )
    
    return centerline


def arc_length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def fit_temple_length(mesh, requested, pivot=None):
    """Extend the straight shaft, keeping the hinge zone and posterior bend rigid."""
    centers = temple_centerline(mesh,pivot=pivot)
    root = centers[0, 2]
    def weights(z):
        return np.clip((root-z-8)/65, 0, 1)
    def displaced(points, offset):
        result = points.copy()
        result[:, 2] -= offset * weights(points[:, 2])
        return result
    offset = brentq(lambda value: arc_length(displaced(centers, value))-requested, -35, 35)
    vertices = displaced(mesh.vertices, offset)
    trial = mesh.copy()
    trial.vertices = vertices
    if abs(arc_length(temple_centerline(trial, 96,pivot))-requested) > 1:
        raise ValueError("Re-sliced physical temple length outside 1 mm tolerance")
    mesh.vertices = vertices


def bind_interfaces(context, landmarks):
    """Resolve authored surface points against this importer's vertex ordering."""
    bindings = {}
    for side in ("Left", "Right"):
        contact = {}
        for key, spec in landmarks[side].items():
            name = "Bridge" if spec["part"]=="Bridge" else side+spec["part"]
            source = trimesh.Trimesh(context.original_vertices[name], context.mesh(name).faces, process=False)
            points, distance, faces = trimesh.proximity.closest_point_naive(source,[spec["point_mm"]])
            if distance[0] > .03:
                raise ValueError(f"{name}: stale hinge surface landmark")
            face = source.faces[faces[0]]
            weights = trimesh.triangles.points_to_barycentric(source.vertices[face][None],points)[0]
            contact[key] = dict(part=name,vertices=face.tolist(),weights=weights.tolist())
        bindings[side] = dict(method="machined_groove_v1",contact=contact)
    return bindings
