"""Review-only full-rim sunglass aperture profiles. All dimensions in mm."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import trimesh

from backend.geometry_fitting.wire_frame import _assemble, optical_loop
from backend.models import Measurements
from backend.pipeline.beta import ROOT, SPEC, check_target
from backend.pipeline.review_generation import export_review

BASE = "https://raw.githubusercontent.com/lonelycoder1011/Realtime-AR-for-Glasses/02f9053c58978786e66194eead615a47689a9c05/public/models/"
PROFILES = {
    "panto": (
        BASE + "1.glb",
        "dce52aca991f828a9f82de166f123d00f41f5eb81d039cefa9712df2ea2e1b3f",
        ["defaultMaterial_2"],
        (50, 42, 18, 3),
    ),
    "round": (
        BASE + "3.glb",
        "91844648f23b8d74aa1397bc33488490ab37a22f60402da170e170db1d893280",
        ["Object_4_Glass_0", "Object_5_Glass_0"],
        (49, 44, 20, 4),
    ),
    "rectangle": (
        "templates/raw/sun_glasses (1).glb",
        "2d1e821035aa6bb35866a694e4b5f197ae197da2f03d9fb152d095ad54578489",
        ["cerceve.001_Material.001_0"],
        (54, 33, 16, 3.5),
    ),
}


def load(name, folder):
    url, digest, nodes, _ = PROFILES[name]
    path = folder / (name + ".glb")
    if not path.exists():
        data = (
            urlopen(url, timeout=60).read(4000000)
            if url.startswith("https:")
            else (ROOT / url).read_bytes()
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Source changed")
        folder.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unrecognized template")
    scene = trimesh.load_scene(path, process=False, allow_remote=False)
    parts = [m for m in scene.dump() if m.metadata["node"] in nodes]
    if len(parts) != len(nodes):
        raise ValueError("Missing optical node")
    glass = trimesh.util.concatenate(parts)
    if glass.bounds.mean(0)[2] <= scene.bounds.mean(0)[2]:
        raise ValueError("Unexpected front axis")
    xy = glass.vertices[:, :2] * [1, -1]
    masks = {}
    for key, sign in (("left_lens", -1), ("right_lens", 1)):
        side = sign * (xy[:, 0] - glass.bounds.mean(0)[0]) > 0
        if np.any(side[glass.faces].any(1) != side[glass.faces].all(1)):
            raise ValueError("Crossing lens")
        points = np.rint(
            (xy - xy[side].min(0)) * 800 / np.ptp(xy[side], axis=0).max() + 10
        ).astype(np.int32)
        mask = np.zeros((822, 822), np.uint8)
        for face in glass.faces[side[glass.faces[:, 0]]]:
            cv2.fillConvexPoly(mask, points[face], 255)
        optical_loop(mask, 1)
        masks[key] = mask
    return masks


def target(values, color="#292529", tint="#384457"):
    w, h, g, t = values
    m = Measurements(
        **SPEC["assumed_mm"],
        lens_width=w,
        lens_height=h,
        bridge_width=g,
        rim_thickness=t,
        material="plastic",
        shape="geometric",
        nose_pads=False,
        color=color,
        lens_color=tint,
        lens_opacity=0.83,
    )
    check_target(m)
    return m


def generate(name, masks, m, hinge, out):
    check_target(m)
    if m.nose_pads or not 0 <= hinge <= 0.45:
        raise ValueError("Unsupported hardware")
    scene = _assemble(m, masks, 1.0, 12.0, m.color, solid=True, hinge_fraction=hinge)
    if set(scene.geometry) != (set(SPEC["components"].values()) - {None}) or not all(
        v.is_volume for v in scene.geometry.values()
    ):
        raise ValueError("Invalid assembly")
    scene.metadata.update(
        source_profile=name,
        assumed_mm=SPEC["assumed_mm"],
        source_sha256=PROFILES[name][1],
    )
    actual = export_review(scene, out, m, "sun_" + name)
    report = {
        "profile": name,
        "source": PROFILES[name][0],
        "source_sha256": PROFILES[name][1],
        "target_mm": m.model_dump(),
        "measured_mm": actual,
        "components": SPEC["components"],
        "landmarks_mm": scene.metadata["landmarks_mm"],
        "interfaces": scene.metadata["interfaces"],
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "review_only": True,
        "vto_approved": False,
        "commercially_approved": False,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def build(folder):
    for name, (_, _, _, (w, h, g, t)) in PROFILES.items():
        masks = load(name, folder)
        for d in (0, -1, 1):
            generate(
                name,
                masks,
                target((w + d, h + 0.5 * d, g, t)),
                0.23,
                ROOT / f"output/internal-review/sun/{name}_{d}.glb",
            )
            print(name, d, "PASS", flush=True)


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
