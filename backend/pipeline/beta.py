"""Opt-in local photo previews. No fallback or production registry writes."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh

from backend.geometry_fitting.observations import appearance
from backend.geometry_fitting.wire_frame import _assemble, surface
from backend.models import Measurements
from backend.pipeline.review_generation import export_review
from backend.segmentation.segmenter import JIGU_FILE, JIGU_SHA256, GlassesSegmenter

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "backend/geometry_fitting/beta_registry.json").read_text())
SIDES = ("right", "left")  # wearer right appears at image left


def confidence(view, key):
    return max(
        (d["confidence"] for d in view["detections"] if d["class_name"] == key),
        default=0.0,
    )


def check_target(m):
    profile = SPEC["padded_profile"] if m.nose_pads else SPEC
    if (
        SPEC.get("scope") != "internal_review"
        or SPEC.get("beta_approved") is not True
        or profile.get("beta_approved") is not True
        or SPEC.get("commercially_approved") is not False
        or SPEC.get("vto_approved") is not False
    ):
        raise ValueError("Beta registry is disabled or invalid")
    if m.material != profile["material_proxy"] or m.shape != "geometric":
        raise ValueError("Unsupported beta family or hardware")
    for key, value in SPEC["assumed_mm"].items():
        if getattr(m, key) != value:
            raise ValueError("Unsupported reference scale")
    for key, (lo, hi) in (SPEC["limits_mm"] | profile["limits_mm"]).items():
        if getattr(m, key) is None or not lo <= getattr(m, key) <= hi:
            raise ValueError(f"Outside beta range for {key}")
    if 2 * (m.lens_width + m.rim_thickness) + m.bridge_width >= m.frame_width:
        raise ValueError("Insufficient endpiece clearance")


def add_pads(scene, target, offset):
    """Loft each pad from the posterior rim wall. Units are millimetres."""
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for side, sign in (("Left", -1), ("Right", 1)):
        rim = scene.geometry[side + "Rim"]
        back = rim.vertices[np.isclose(rim.vertices[:, 2], -0.7)]
        root = back[np.argmin(sign * back[:, 0] + 0.08 * (back[:, 1] - offset) ** 2)]
        destination = np.array([sign * target.nose_pad_distance / 2, offset])
        rings = []
        for depth, t, width, height in (
            (0.73, 0, 0.3, 0.3),
            (2, 0.35, 0.4, 0.4),
            (4, 1, 1, 2),
            (5, 1, 2, target.nose_pad_height / 2),
            (6, 1, 1.8, target.nose_pad_height * 0.46),
            (6.8, 1, 1, 2),
        ):
            x, y = (1 - t) * root[:2] + t * destination
            rings.append(
                np.c_[
                    x + width * np.cos(theta),
                    y + height * np.sin(theta),
                    np.full(len(theta), -depth),
                ]
            )
        pad = surface(rings)
        gap = trimesh.proximity.closest_point_naive(rim, pad.vertices[:24])[1].min()
        if not np.isfinite(gap) or gap > 0.1:
            raise ValueError("Detached nose pad")
        name = side + "NosePad"
        pad.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name=name,
                baseColorFactor=[222, 222, 217, 155],
                alphaMode="BLEND",
                metallicFactor=0.0,
            )
        )
        scene.add_geometry(pad, geom_name=name, node_name=name)
        scene.metadata["landmarks_mm"][name] = [*destination, -5.0]


def front_pair(views):
    candidates = []
    for index, view in enumerate(views):
        masks = view["masks"]
        if any(confidence(view, s + "_lens") < 0.8 for s in SIDES):
            continue
        boxes = [cv2.boundingRect(masks[s + "_lens"]) for s in SIDES]
        (x, y, w, h), (a, b, u, v) = boxes
        error = max(
            abs(w - u) / max(w, u), abs(h - v) / max(h, v), abs(y - b) / max(h, v)
        )
        if a > x + w and error <= 0.08:
            folded = max(confidence(view, s + "_temple") for s in SIDES)
            candidates.append((error + folded, index, boxes))
    if not candidates:
        raise ValueError("No frontal bilateral aperture pair")
    _, index, boxes = min(candidates)
    return index, boxes


def fit(views, *, pair=None):
    index, boxes = pair or front_pair(views)
    view = views[index]
    masks = view["masks"]
    pads = [confidence(view, s + "_nose_pad") for s in SIDES]
    padded = max(pads) >= 0.5
    if padded and min(pads) < 0.6:
        raise ValueError("Uncertain bilateral pad evidence")
    profile = SPEC["padded_profile"] if padded else SPEC
    required = ["bridge"] + [s + "_" + k for s in SIDES for k in ("rim", "hinge")]
    if any(confidence(view, k) < 0.6 for k in required):
        raise ValueError("Insufficient rim, hinge or bridge evidence")
    if any(
        not any(
            confidence(other, s + "_temple") >= 0.6
            for other in views
            if other is not view
        )
        for s in SIDES
    ):
        raise ValueError("Missing multi-view temple evidence")
    (x, y, w, h), (a, b, u, v) = boxes
    bx, _, bw, _ = cv2.boundingRect(masks["bridge"])
    if not x + w <= bx + bw / 2 <= a:
        raise ValueError("Bridge evidence inconsistent with lens gap")
    hinges = [cv2.boundingRect(masks[s + "_hinge"]) for s in SIDES]
    (l, ly, lw, lh), (r, ry, rw, rh) = hinges
    if not l + lw / 2 < x < a + u < r + rw / 2:
        raise ValueError("Hinges do not flank the apertures")
    scale = SPEC["assumed_mm"]["frame_width"] / (r + rw - l)
    hinge = ((y + h / 2 - ly - lh / 2) / h + (b + v / 2 - ry - rh / 2) / v) / 2
    if not -0.1 <= hinge <= 0.5:
        raise ValueError("Unsupported hinge elevation")
    params = {}
    if padded:
        if cv2.boundingRect(masks["bridge"])[1] < y + 0.1 * h:
            raise ValueError("Unsupported high or double bridge")
        pad_boxes = [cv2.boundingRect(masks[s + "_nose_pad"]) for s in SIDES]
        (px, py, pw, ph), (qx, qy, qw, qh) = pad_boxes
        if abs(ph - qh) > 0.2 * max(ph, qh) or abs(py - qy) * scale > 2:
            raise ValueError("Asymmetric pad observations")
        params.update(
            nose_pad_height=(ph + qh) * scale / 2,
            nose_pad_distance=(qx + qw / 2 - px - pw / 2) * scale,
        )
        offset = ((y + b - py - qy) / 2 + (h + v - ph - qh) / 4) * scale
        if abs(offset) > 10:
            raise ValueError("Unsupported pad elevation")
    perimeter = 0.0
    for s in SIDES:
        lens = masks[s + "_lens"]
        contour = max(
            cv2.findContours(lens, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
            key=cv2.contourArea,
        )
        perimeter += cv2.arcLength(contour, True)
        dist = cv2.distanceTransform(np.uint8(masks[s + "_rim"] == 0), cv2.DIST_L2, 5)
        xx, yy = contour[:, 0].T
        if np.mean(dist[yy, xx] * scale < 1.5) < 0.7:
            raise ValueError("Incomplete rim coverage")
    thickness = (
        sum(cv2.countNonZero(masks[s + "_rim"]) for s in SIDES) * scale / perimeter
    )
    colors = appearance(view["image"], {k: masks[k] for k in ("left_rim", "left_lens")})
    tint = colors["left_lens"]
    target = Measurements(
        **SPEC["assumed_mm"],
        lens_width=(w + u) * scale / 2,
        lens_height=(h + v) * scale / 2,
        bridge_width=(a - x - w) * scale,
        rim_thickness=thickness,
        shape="geometric",
        material=profile["material_proxy"],
        nose_pads=padded,
        **params,
        color=colors["left_rim"],
        lens_color=tint,
        lens_opacity=0.8 if sum(bytes.fromhex(tint[1:])) < 420 else 0.18,
    )
    check_target(target)
    scene = _assemble(
        target, masks, 1.0, 12.0, target.color, solid=not padded, hinge_fraction=hinge
    )
    if padded:
        add_pads(scene, target, offset)
    expected = {v for v in (SPEC["components"] | profile["components"]).values() if v}
    if set(scene.geometry) != expected or not all(
        m.is_volume for m in scene.geometry.values()
    ):
        raise ValueError("Incomplete or non-solid beta assembly")
    evidence = {
        "template": profile["id"],
        "front_index": index,
        "lens_boxes_px": boxes,
        "mm_per_pixel_assumed": scale,
        "assumed_mm": SPEC["assumed_mm"],
        "material_is_proxy": True,
        "checkpoint": JIGU_SHA256,
    }
    scene.metadata.update(beta_evidence=evidence)
    return scene, target, evidence


def export(views, destination):
    scene, target, evidence = fit(views)
    actual = export_review(scene, destination, target, evidence["template"])
    return {
        "evidence": evidence,
        "target": target.model_dump(),
        "measured": actual,
        "sha256": hashlib.sha256(Path(destination).read_bytes()).hexdigest(),
    }


class BetaPipeline:
    def __init__(self):
        self.model = GlassesSegmenter(ROOT / "models" / JIGU_FILE)
        if self.model.model_type != "yolo:" + JIGU_FILE:
            raise RuntimeError("The trained JIGU checkpoint is required")

    def observe(self, paths):
        if len(paths) not in (4, 5) or len(
            {hashlib.sha256(Path(p).read_bytes()).digest() for p in paths}
        ) != len(paths):
            raise ValueError("Provide four or five distinct product photos")
        views = []
        for p in paths:
            image = cv2.imread(str(p))
            if image is None:
                raise ValueError("Unreadable photograph")
            views.append(dict(image=image, **self.model.segment_detailed(image)))
        return views

    def run(self, paths, destination):
        return export(BetaPipeline.observe(self, paths), destination)
