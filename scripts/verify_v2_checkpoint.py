"""Verify candidate segmentation checkpoints against the Jigu V2 11-component schema.

Scans the repository model paths plus well-known local export locations, computes
SHA-256, loads each checkpoint, and reports class names / task / output channels.
Exit code 0 when a checkpoint supporting all 11 annotation IDs is found, 2 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REQUIRED_CLASSES = {
    "left_lens", "right_lens",
    "left_rim", "right_rim",
    "bridge",
    "left_temple", "right_temple",
    "left_hinge", "right_hinge",
    "left_nose_pad", "right_nose_pad",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_PATHS = [
    PROJECT_ROOT / "models" / "jigu_anatomy_11_best.pt",
    PROJECT_ROOT / "models" / "best.pt",
    PROJECT_ROOT / "models" / "glasses_seg.pt",
    PROJECT_ROOT / "yolov8n-seg.pt",
    PROJECT_ROOT / "runs" / "segment" / "train" / "weights" / "best.pt",
    Path.home() / "Downloads" / "jigu.pt",
    Path.home() / "Downloads" / "jigu (1).pt",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path: Path) -> dict:
    entry = {"path": str(path), "exists": path.is_file()}
    if not entry["exists"]:
        return entry
    entry["size_bytes"] = path.stat().st_size
    entry["sha256"] = sha256(path)
    try:
        from ultralytics import YOLO

        model = YOLO(str(path), verbose=False)
        names = model.names
        labels = set(names.values()) if isinstance(names, dict) else set(names)
        entry.update(
            {
                "task": getattr(model, "task", None),
                "nc": len(labels),
                "class_names": sorted(labels),
                "supports_v2_11_component": model.task == "segment" and REQUIRED_CLASSES == labels,
            }
        )
    except Exception as exc:  # noqa: BLE001 - report any load failure verbatim
        entry["load_error"] = f"{type(exc).__name__}: {exc}"
    return entry


def main() -> int:
    results = [inspect(p) for p in CANDIDATE_PATHS]
    print(json.dumps(results, indent=2))
    return 0 if any(r.get("supports_v2_11_component") for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
