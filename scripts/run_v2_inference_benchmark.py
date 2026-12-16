"""Run canonical 11-component anatomy inference over test images.

Writes per-image segmentation overlays and a JSON benchmark report under
reports/v2_inference/. This executes the real checkpoint — no mocks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.segmentation.anatomy_schema import ANATOMY_IDS, COMPONENT_NAMES
from backend.segmentation.anatomy_segmenter import AnatomySegmenter

OUT_DIR = PROJECT_ROOT / "reports" / "v2_inference"

# Distinct overlay colors per annotation id (BGR).
_COLORS = {
    1: (255, 80, 80), 2: (80, 80, 255), 3: (0, 200, 200), 4: (200, 200, 0),
    5: (0, 255, 0), 6: (255, 0, 255), 7: (128, 0, 255), 8: (0, 165, 255),
    9: (255, 165, 0), 10: (203, 192, 255), 11: (255, 192, 203),
}


def overlay(image: np.ndarray, obs) -> np.ndarray:
    out = image.copy()
    for aid in ANATOMY_IDS:
        mask = obs.masks.get(aid)
        if mask is None or not mask.any():
            continue
        color = _COLORS.get(aid, (255, 255, 255))
        layer = np.zeros_like(out)
        layer[mask > 0] = color
        out = cv2.addWeighted(out, 0.55, layer, 0.45, 0)
    legend = []
    for aid in sorted(obs.masks):
        prov = "AI" if aid in obs.ai_detected else "geo"
        legend.append(f"{aid}:{COMPONENT_NAMES[aid]}({prov})")
    cv2.putText(out, " ".join(legend)[:110], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def main() -> int:
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
        images = sorted(src.glob("*.jpg")) + sorted(src.glob("*.png")) if src.is_dir() else [src]
        out_dir = OUT_DIR / src.name.replace(" ", "_")
    else:
        images = sorted((PROJECT_ROOT / "test_images").glob("test_*.jpg"))
        out_dir = OUT_DIR
    if not images:
        print("no test images found")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    segmenter = AnatomySegmenter()
    records = []
    for path in images:
        buf = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            continue
        t0 = time.perf_counter()
        obs = segmenter.segment_anatomy(image, view="front")
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        stem = path.stem
        overlay_path = out_dir / f"{stem}_anatomy.png"
        cv2.imwrite(str(overlay_path), overlay(image, obs))

        records.append({
            "image": str(path),
            "shape": list(image.shape[:2]),
            "inference_ms": elapsed_ms,
            "model_type": segmenter.model_type,
            "supports_full_v2": segmenter.supports_full_v2,
            "ai_detected": sorted(obs.ai_detected),
            "ai_detected_names": [COMPONENT_NAMES[i] for i in sorted(obs.ai_detected)],
            "geometry_proposed": sorted(obs.geometry_proposed),
            "geometry_proposed_names": [COMPONENT_NAMES[i] for i in sorted(obs.geometry_proposed)],
            "unavailable": sorted(obs.unavailable),
            "unavailable_names": [COMPONENT_NAMES[i] for i in sorted(obs.unavailable)],
            "detections": obs.detections,
            "requires_manual_review": obs.requires_manual_review,
            "overlay": str(overlay_path.relative_to(PROJECT_ROOT)),
        })
        print(f"{stem}: ai={records[-1]['ai_detected_names']} geo={records[-1]['geometry_proposed_names']} {elapsed_ms}ms")

    summary = {
        "checkpoint_model_type": segmenter.model_type,
        "supports_full_v2_11_component": segmenter.supports_full_v2,
        "images_processed": len(records),
        "records": records,
    }
    out_json = out_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
