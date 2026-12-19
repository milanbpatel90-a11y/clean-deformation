"""Hash-bound aperture import for isolated JIGU engineering trials."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from backend.geometry_fitting.wire_frame import _assemble, optical_loop
from backend.models import Measurements
from backend.geometry_fitting.profiles import loops, profile
from backend.pipeline.beta import SPEC, add_pads, check_target
from backend.pipeline.review_generation import export_review

SOURCES = json.loads(Path(__file__).with_name("import_sources.json").read_text())
ACTIVE = tuple(k for k, v in SOURCES.items() if v["status"] == "aperture_source")


def read_masks(name, path):
    if name not in ACTIVE:
        raise ValueError("Unbound reference model")
    spec = SOURCES[name]
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected GLB hash")
    scene = trimesh.load_scene(path, process=False, allow_remote=False)
    matches = [
        m
        for m in scene.dump()
        if m.metadata["node"] in (spec["lens_node"], spec["lens_node"] + "_1")
    ]
    if len(matches) != 1:
        raise ValueError("Ambiguous source lens node")
    mesh = matches[0]
    x = mesh.vertices[:, 0]
    center = (x.min() + x.max()) / 2
    masks = {}
    # Source and JIGU use the same X axis. Negative X is the Left mesh.
    for key, sign in (("left_lens", -1), ("right_lens", 1)):
        side = (x - center) * sign > 0
        if np.any(np.ptp(side[mesh.faces].astype(int), axis=1)):
            raise ValueError("Lens faces cross the bridge")
        xy = mesh.vertices[:, :2] * [1, -1]
        vertices = xy[side]
        xy = np.rint(
            (xy - vertices.min(0)) * 800 / np.ptp(vertices, axis=0).max() + 10
        ).astype(np.int32)
        mask = np.zeros((822, 822), np.uint8)
        for face in mesh.faces[side[mesh.faces[:, 0]]]:
            cv2.fillConvexPoly(mask, xy[face], 255)
        optical_loop(mask, 1.0)
        masks[key] = mask
    return masks


def add_top_bar(scene):
    # Place an independent upper bridge just anterior to both rim surfaces.
    ends = []
    for side, sign in (("Left", -1), ("Right", 1)):
        rim = scene.geometry[side + "Rim"]
        front = rim.vertices[np.isclose(rim.vertices[:, 2], 0.7)]
        high = front[front[:, 1] > front[:, 1].max() - 1.5]
        ends.append(high[np.argmin(sign * high[:, 0])])
    left, right = ends
    if abs(left[1] - right[1]) > 0.6:
        raise ValueError("Asymmetric upper mounts")
    bar = trimesh.creation.box([right[0] - left[0], 0.95, 0.64])
    bar.apply_translation([(left[0] + right[0]) / 2, (left[1] + right[1]) / 2, 1.05])
    bar.visual = scene.geometry["Bridge"].visual.copy()
    gaps = []
    for side, point in zip(("Left", "Right"), ends):
        gap = float(trimesh.proximity.closest_point_naive(bar, point[None])[1][0])
        if not np.isfinite(gap) or gap > 0.1:
            raise ValueError("Upper mount gap")
        scene.metadata["landmarks_mm"][side + "BarMount"] = point.tolist()
        gaps.append(gap)
    scene.add_geometry(bar, geom_name="UpperBridge", node_name="UpperBridge")
    return gaps


def reference(name, masks, delta=0):
    """Build a dimensioned review copy. The source supplies optical outlines only."""
    if name not in ACTIVE or delta not in (-1, 0, 1):
        raise ValueError("Unverified source or deformation")
    spec = SOURCES[name]
    padded = spec["family"] == "aviator"
    values = spec["reference_mm"].copy()
    values["lens_width"] += delta
    values["lens_height"] += delta * 0.5
    target = Measurements(
        **SPEC["assumed_mm"],
        **values,
        material="metal" if padded else "plastic",
        nose_pads=padded,
        nose_pad_distance=16 if padded else None,
        nose_pad_height=10 if padded else None,
        color="#B18D53" if padded else "#21222A",
        lens_color="#2C3941",
        lens_opacity=0.78,
    )
    check_target(target)
    scene = _assemble(
        target,
        masks,
        1.0,
        12.0,
        target.color,
        solid=not padded,
        hinge_fraction=spec["hinge_fraction"],
    )
    mapping = SPEC["components"].copy()
    gaps = []
    if padded:
        add_pads(scene, target, -3.0)
        mapping.update(SPEC["padded_profile"]["components"])
        gaps = add_top_bar(scene)
    expected = set(mapping.values()) - {None}
    if padded:
        expected.add("UpperBridge")
    if set(scene.geometry) != expected or not all(
        m.is_volume for m in scene.geometry.values()
    ):
        raise ValueError("Missing or open components")
    scene.metadata.update(
        aperture_source_sha256=spec["sha256"],
        assumed_dimensions=True,
        components=mapping,
    )
    return scene, target, gaps


def build(name, source, out, delta=0):
    masks = read_masks(name, source)
    scene, target, gaps = reference(name, masks, delta)
    actual = export_review(scene, out, target, "import_" + name)
    return {
        "source_sha256": SOURCES[name]["sha256"],
        "template": name,
        "delta_mm": delta,
        "coordinates": "X lateral, Y up, temples toward -Z",
        "glb_units": "m",
        "dimensions_assumed_mm": target.model_dump(),
        "landmarks_mm": scene.metadata["landmarks_mm"],
        "interfaces": scene.metadata["interfaces"],
        "components": scene.metadata["components"],
        "upper_mount_gaps_mm": gaps,
        "measured_mm": actual,
        "glb_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "review_only": True,
        "commercially_approved": False,
        "vto_approved": False,
    }


def match_product(scene, target, folder, *, optional=False):
    """Require a compatible profile and measured aperture agreement on both sides."""
    if target.nose_pads:
        # Existing beta fit rejects high bridges. It cannot prove two bridges.
        raise ValueError("No verified double-bridge observation")
    check_target(target)
    scores = []
    for name in ACTIVE:
        spec = SOURCES[name]
        if spec["family"] != "thick_full_rim":
            continue
        ref = spec["reference_mm"]
        if (
            abs(
                (target.lens_width / target.lens_height)
                / (ref["lens_width"] / ref["lens_height"])
                - 1
            )
            > 0.12
        ):
            continue
        reference_loops = (
            profile(name, spec["sha256"])
            if folder is None
            else loops(read_masks(name, Path(folder) / (name + ".glb")))
        )
        errors = []
        for side in ("Left", "Right"):
            measured = np.asarray(scene.metadata["requested_optical_loops_mm"][side])
            measured = (measured - (measured.min(0) + measured.max(0)) / 2) / np.ptp(
                measured, axis=0
            )
            expected = reference_loops[side.lower() + "_lens"]
            errors.append(
                float(np.sqrt(np.mean(np.sum((measured - expected) ** 2, axis=1))))
            )
        if max(errors) <= 0.04:
            scores.append((max(errors), name))
    if not scores:
        if optional:
            return None
        raise ValueError("No compatible imported aperture profile")
    return min(scores)


def export_product(views, folder, out):
    """Use imported contours for selection. Keep the actual product loops for export."""
    from backend.pipeline.beta import fit

    scene, target, evidence = fit(views)
    score, name = match_product(scene, target, folder)
    scene.metadata.update(
        aperture_source_sha256=SOURCES[name]["sha256"], normalized_rms=score
    )
    actual = export_review(scene, out, target, "import_" + name)
    return {
        "template": name,
        "normalized_rms": score,
        "front": evidence["front_index"],
        "frame_width_mm": actual["frame_width"],
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
