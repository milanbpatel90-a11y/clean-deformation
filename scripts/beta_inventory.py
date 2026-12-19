"""Extend the Khronos audit with reviewed labels and embedded attribution."""

import csv
import hashlib
import json
import struct

import trimesh

from scripts import audit_templates as audit

# Manual three-axis silhouette review. Keep bound to the original asset hashes.
FAMILIES = [
    "ar",
    "rectangle",
    "rectangle",
    "wayfarer",
    "cartoon",
    "cat_eye",
    "rectangle",
    "rectangle",
    "square",
    "round",
    "aviator",
    "slim_rectangle",
    "slim_rectangle",
    "square",
    "rectangle",
    "sporty",
    "rectangle",
    "rectangle",
    "rectangle",
    "round",
    "scene",
    "scene",
    "scene",
    "aviator",
    "round",
    "round",
    "rectangle",
    "wayfarer",
    "cat_eye",
    "round",
    "sporty",
    "aviator",
    "rectangle",
    "scene",
    "round",
    "cat_eye",
    "rectangle",
    "round",
    "round",
    "wrap",
    "round",
    "rectangle",
    "rectangle",
    "sporty",
    "round",
    "rectangle",
    "round",
    "square",
    "sporty",
    "aviator",
    "rectangle",
    "aviator",
    "square",
    "rectangle",
]
MATERIAL = {
    0: "mixed",
    4: "plastic",
    16: "mixed",
    18: "mixed",
    30: "mixed",
    32: "mixed",
    37: "mixed",
    38: "mixed",
    41: "mixed",
    46: "metal",
}
OUT = audit.ROOT / "reports/beta"


def run():
    OUT.mkdir(exist_ok=True)
    prior = audit.read(audit.OUT / "inventory.json")
    raw = sorted(
        row["file"] for row in prior if row["file"].startswith("templates/raw/")
    )
    baseline = {r["file"]: r["sha256"] for r in prior}
    raw_hash = hashlib.sha256(
        "".join(name + baseline[name] for name in raw).encode()
    ).hexdigest()
    if raw_hash != "b7db1cc9649035abd0b4ab0ff682e8edfbe332c25f17c929d002c04b1d4d1084":
        raise ValueError("Raw library changed. Review the silhouette labels first.")
    audit.OUT = OUT
    rows = audit.inventory()
    repairs = audit.repair_candidates()
    for row in rows:
        path = audit.ROOT / row["file"]
        if baseline.get(row["file"]) != row["sha256"] or "inspection_error" in row:
            raise ValueError(f"Needs new visual review: {path}")
        data = path.read_bytes()
        asset = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])[
            "asset"
        ]
        extra = asset.get("extras", {})
        row.update({k: extra.get(k, "") for k in ("author", "license", "source")})
        row.update(rights="hold", quality="unbound", rim="full_candidate")
        if row["file"] in raw:
            i = raw.index(row["file"])
            row.update(family=FAMILIES[i], material=MATERIAL.get(i, "unknown"))
            if i in (0, 9, 14, 20, 21, 22, 30, 33, 39, 47):
                row.update(rim="unresolved")
        elif "GT_001" in row["file"]:
            row.update(family="rectangle", material="unknown", quality="draft_basis")
        else:
            spec = audit.read(
                path.with_suffix(".json")
                if path.stem != "template"
                else path.with_name("metadata.json")
            )
            row.update(
                family="oversized" if path.stem == "oversized_clear" else spec["shape"],
                material=spec["material"],
            )
            if path.stem == "template":
                row.update(quality="discrete_review_only")
            elif path.stem == "rectangle_plastic":
                row.update(quality="missing_binding")
        if row["errors"] or row["zero_area"] or path.name in repairs:
            row.update(quality="repair_required")
        row["removed_duplicate_faces"] = repairs.get(path.name, {}).get(
            "duplicate_frame_faces_removed", ""
        )
    with (OUT / "catalog.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # A loose legacy variant has degenerate faces. Never replace the authored bundle.
    scene = trimesh.load_scene(audit.T / "browline_orange.glb", process=False)
    for part in scene.geometry.values():
        part.update_faces(part.nondegenerate_faces() & part.unique_faces())
        part.remove_unreferenced_vertices()
    scene.metadata.update(
        review_only=True, commercially_approved=False, vto_approved=False
    )
    scene.apply_scale(0.001)
    target = (
        audit.ROOT / "output/internal-review/geometry-candidates/browline_orange.glb"
    )
    scene.export(target)
    result = audit.inspect(target)
    if result["errors"] or result["zero_area"] or not result["finite"]:
        raise ValueError(result)
    audit.write("loose_repair.json", dict(result, sha256=audit.digest(target)))


if __name__ == "__main__":
    run()
