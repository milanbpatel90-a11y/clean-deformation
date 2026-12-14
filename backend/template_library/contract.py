"""Versioned review and production bundle validation."""
import hashlib
import json
from pathlib import Path

STATES = {"draft", "validated", "production", "disabled"}
FILES = ("template.glb", "metadata.json", "descriptor.json", "landmarks.json", "constraints.json", "preview.webp")


def read_bundle(root: Path):
    manifest = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or manifest.get("template_id") != root.name
            or manifest.get("state") not in STATES):
        raise ValueError(f"Invalid bundle header: {root.name}")
    for name in FILES:
        asset = root / name
        if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != manifest["sha256"].get(name):
            raise ValueError(f"{root.name}: missing or stale {name}")
    spec = json.loads((root / "descriptor.json").read_text(encoding="utf-8"))
    if spec.get("source_sha256") != manifest["sha256"]["template.glb"] or spec.get("template_name") != root.name:
        raise ValueError(f"{root.name}: descriptor and geometry identity differ")
    return manifest
