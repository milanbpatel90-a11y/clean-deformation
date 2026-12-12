"""Offline, millimetre-space temple repairs for internal inspection only."""
from dataclasses import dataclass
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

from backend.deformer.interface_geometry import arc_length, temple_centerline


@dataclass
class Arm:
    mesh: trimesh.Trimesh
    method: str
    pivot: np.ndarray | None = None

    def measure(self, stations=96):
        return arc_length(temple_centerline(self.mesh, stations, self.pivot))


def separate_pair(mesh):
    """Split a known combined L/R mesh, rejecting ambiguous or midline faces."""
    x = mesh.triangles[:, :, 0]
    masks = [x.max(axis=1) < 0, x.min(axis=1) > 0]
    if not all(m.any() for m in masks) or not (masks[0] | masks[1]).all():
        raise ValueError("Cannot identify two disjoint arms")
    return [mesh.submesh([np.flatnonzero(m)], append=True, repair=False) for m in masks]


def rebuild_sections(mesh, count=100, segments=24):
    """Fit a closed elliptical sweep to the measured section envelopes of a damaged shaft.

    This estimates the missing surface. Decorative details and exact hinge fittings
    cannot be recovered from a partial cross section.
    """
    low, high = mesh.bounds[:, 2]
    if not 90 <= high-low <= 190:
        raise ValueError("Unverified shaft scale or orientation")
    z = np.linspace(high-.05, low+.05, count)
    profiles = []
    for depth in z:
        lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, depth])
        xy = lines.reshape(-1, 3)[:, :2]
        if not len(xy):
            raise ValueError("Missing arm section")
        profiles.append([*xy.min(0), *xy.max(0)])
    box = np.array(profiles)
    if not np.isfinite(box).all() or (box[:, 2:]-box[:, :2]).max() > 18:
        raise ValueError("Unreliable cross section")
    smooth = gaussian_filter1d(box, 1.25, axis=0, mode="nearest")
    center = (smooth[:, :2]+smooth[:, 2:])*.5
    radii = np.maximum((smooth[:, 2:]-smooth[:, :2])*.5, .12)
    angle = np.arange(segments)*2*np.pi/segments
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    xy = center[:, None, :] + radii[:, None, :]*unit
    verts = np.column_stack([xy.reshape(-1, 2), np.repeat(z, segments)])
    faces = []
    for i in range(count-1):
        for j in range(segments):
            a = i*segments+j
            b = i*segments+(j+1)%segments
            faces.extend([[a, a+segments, b], [b, a+segments, b+segments]])
    last = (count-1)*segments
    for j in range(1, segments-1):
        faces.extend([[0, j, j+1], [last, last+j+1, last+j]])
    result = trimesh.Trimesh(verts, faces, process=False)
    if not result.is_volume:
        raise ValueError("Invalid reconstructed volume")
    return result


def prepare_arm(mesh):
    mesh = mesh.copy()
    mesh.merge_vertices(merge_norm=True, merge_tex=True, digits_vertex=5)
    if mesh.is_watertight and mesh.is_winding_consistent and mesh.volume < 0:
        mesh.invert()
    if mesh.is_volume and mesh.body_count == 1:
        try:
            temple_centerline(mesh, 96)
            return Arm(mesh, "authored shaft")
        except ValueError:
            pass
    return Arm(rebuild_sections(mesh), "reconstructed section envelope")


def fit_arm(arm, target):
    """Fit physical arc by translating the posterior region and stretching the middle."""
    if not np.isfinite(target) or not 100 <= target <= 190:
        raise ValueError("Unsupported arm length")
    original = arm.mesh.vertices.copy()
    root = arm.pivot[2] if arm.pivot is not None else original[:, 2].max()
    weight = np.clip((root-original[:, 2]-8)/65, 0, 1)
    if not (weight == 0).any() or not (weight == 1).any():
        raise ValueError("Insufficient rigid regions")
    candidate = Arm(arm.mesh.copy(), arm.method, arm.pivot)

    def residual(offset):
        vertices = original.copy()
        vertices[:, 2] -= offset * weight
        candidate.mesh.vertices = vertices
        return candidate.measure() - target

    offset = brentq(residual, -32, 32, xtol=.001)
    if abs(residual(offset)) > .1:
        raise ValueError("Shaft length could not be fitted")
    delta = candidate.mesh.vertices-original
    if np.abs(delta[weight == 0]).max() > 1e-7 or np.ptp(delta[weight == 1], axis=0).max() > 1e-7:
        raise ValueError("Root or tip deformation")
    return candidate
