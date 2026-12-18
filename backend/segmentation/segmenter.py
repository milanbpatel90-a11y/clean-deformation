"""Glasses segmentation using YOLOv8-Seg with OpenCV fallback."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from backend.segmentation.anatomy_schema import LEGACY_COMPONENT_NAMES
from backend.segmentation.apertures import propose_apertures

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[misc, assignment]

# Candidate model paths searched in order. Override with DEFIRM_YOLO_MODEL env var.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODEL_EXTENSIONS = {".pt", ".pth", ".onnx", ".engine", ".xml", ".mlpackage", ".tflite"}
JIGU_FILE = "jigu_anatomy_11_best.pt"
JIGU_SHA256 = "da1f959f40ef7e488c5f783379e36876184d497ad6c83daf6b8ad1b700495094"
JIGU_NAMES = {aid - 1: name for aid, name in LEGACY_COMPONENT_NAMES.items()}
_CANDIDATE_PATHS = [
    _PROJECT_ROOT / "models" / JIGU_FILE,
    _PROJECT_ROOT / "models" / "best.pt",
    _PROJECT_ROOT / "models" / "glasses_seg.pt",
    _PROJECT_ROOT / "runs" / "segment" / "train" / "weights" / "best.pt",
]


# Label sets this loader accepts. Includes the canonical Jigu V2 11-component
# wearer-resolved schema (see backend/segmentation/anatomy_schema.py).
_KNOWN_EYEWEAR_LABELS = {
    "eyewear",
    # legacy 6-class checkpoint (models/best.pt)
    "eyewear_rim", "rim", "temple", "eyewear_temple",
    "left_lens", "right_lens", "nose_pad", "bridge",
    # V2 11-component schema
    "left_lens", "right_lens", "left_rim", "right_rim", "bridge",
    "left_temple", "right_temple", "left_hinge", "right_hinge",
    "left_nose_pad", "right_nose_pad",
    # accepted aliases mapped by anatomy_schema._NAME_ALIASES
    "left_lens_area", "right_lens_area", "left_pad", "right_pad",
    "left_arm", "right_arm", "left_hinge_area", "right_hinge_area",
    "hinge_left", "hinge_right",
}


def _schema_supported(labels: set) -> bool:
    """Accept known eyewear schemas; reject anything unrecognized."""
    if not labels:
        return False
    if labels == {"eyewear"}:
        return True
    if not labels <= _KNOWN_EYEWEAR_LABELS:
        return False
    # Must carry both wearer-resolved lens classes to be an eyewear
    # segmenter (mirrors the previous {left_lens,right_lens,bridge} floor,
    # extended to also accept bridge-less V2 subsets).
    return {"left_lens", "right_lens"} <= labels or {
        "left_lens_area", "right_lens_area"} <= labels


def _find_model() -> Path | None:
    for candidate in (os.environ.get("DEFIRM_YOLO_MODEL"), *_CANDIDATE_PATHS):
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file() and path.suffix.lower() in _MODEL_EXTENSIONS:
            return path
    return None


class GlassesSegmenter:
    """
    Segment glasses regions from product images.

    Stage: YOLO
    - Loads YOLOv8-seg model from DEFIRM_YOLO_MODEL env var or standard paths.
    - Falls back to OpenCV threshold/contour when no model is found.
    """

    def __init__(self, model_path: str | Path | None = None):
        self._model = None
        self.model_type = "opencv_fallback"

        if YOLO is None:
            return  # ultralytics not installed

        resolved = Path(model_path).expanduser() if model_path else _find_model()
        if resolved and resolved.is_file():
            trained = resolved.name == JIGU_FILE
            if trained and hashlib.sha256(resolved.read_bytes()).hexdigest() != JIGU_SHA256:
                raise ValueError("JIGU checkpoint SHA-256 mismatch")
            model = YOLO(str(resolved))
            if trained and model.names != JIGU_NAMES:
                raise ValueError("JIGU checkpoint class mapping mismatch")
            labels = set(model.names.values())
            if model.task != "segment" or not _schema_supported(labels):
                raise ValueError(f"Unsupported eyewear segmentation schema in {resolved}")
            self._model = model
            self.model_type = f"yolo:{resolved.name}"

    def infer(self, image: np.ndarray):
        """Run the YOLO model once and return raw ultralytics results.

        Callers that need both legacy masks and anatomy observations should
        call this once and pass the result to segment()/segment_detailed()/
        AnatomySegmenter.segment_anatomy() to avoid duplicate inference.
        Returns None when no model is loaded.
        """
        if self._model is None:
            return None
        if self._model.names == JIGU_NAMES:
            return self._model(image, imgsz=1280, verbose=False, retina_masks=True)
        return self._model(image, verbose=False, retina_masks=True)

    def segment(self, image: np.ndarray, results=None) -> dict[str, np.ndarray]:
        """
        Return binary masks + metadata for frame regions.

        Keys: front, side, full, model_type
        """
        if self._model is not None:
            class_names = getattr(self._model, "names", {})
            labels = class_names.values() if isinstance(class_names, dict) else class_names
            if {"left_lens", "right_lens"} <= set(labels):
                result = self.segment_detailed(image, results=results)
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                for component in result["masks"].values():
                    mask = cv2.bitwise_or(mask, component)
                geometry_assisted = False
                if not {"left_lens","right_lens"} <= result["masks"].keys():
                    proposal = propose_apertures(image)
                    if proposal:
                        geometry_assisted = True
                        for name,region in proposal.items():
                            result["masks"].setdefault(name,region)
                            mask = cv2.bitwise_or(mask,region)
                return {"front": mask, "side": mask, "full": mask, "model_type": self.model_type,
                        "geometry_assisted": geometry_assisted, "requires_image_review": geometry_assisted,
                        "components": result["masks"], "component_detections": result["detections"],
                        "detections": len(result["detections"])}
            return self._segment_yolo(image, results=results)
        return self._segment_opencv(image)


    def segment_detailed(self, image: np.ndarray, results=None) -> dict:
        """Return per-class instance masks and confidences for video extraction.

        Class IDs follow the loaded checkpoint. Legacy IDs are:
        0 rim, 1 temple, 2 bridge, 3 left_lens, 4 right_lens, 5 nose_pad.
        The legacy segment() method remains unchanged for existing callers.
        """
        if image is None or image.size == 0 or image.ndim != 3:
            raise ValueError("segment_detailed expects a non-empty BGR image.")
        if self._model is None or set(self._model.names.values()) == {"eyewear"}:
            return {"model_type": self.model_type, "masks": {}, "detections": [], "semantic_model_available": False}
        names = {0: "rim", 1: "temple", 2: "bridge", 3: "left_lens", 4: "right_lens", 5: "nose_pad"}
        height, width = image.shape[:2]
        masks: dict[str, np.ndarray] = {}
        detections: list[dict] = []
        if results is None:
            results = self.infer(image)
        if results is None:
            return {"model_type": self.model_type, "masks": {}, "detections": [], "semantic_model_available": False}
        for result in results:
            if result.masks is None or result.boxes is None:
                continue
            for index, box in enumerate(result.boxes):
                class_id = int(box.cls[0].item())
                model_names = getattr(self._model, "names", names)
                class_name = model_names.get(class_id) if isinstance(model_names, dict) else model_names[class_id]
                class_name = {"eyewear_rim": "rim", "eyewear_temple": "temple"}.get(class_name, class_name)
                if class_name not in names.values() and class_name not in JIGU_NAMES.values():
                    continue
                if class_name is None or index >= len(result.masks.data):
                    continue
                confidence = float(box.conf[0].item())
                coords = box.xyxy[0].detach().cpu().numpy().tolist()
                x1, y1, x2, y2 = [int(round(v)) for v in coords]
                raw = result.masks.data[index].detach().cpu().numpy().astype(np.float32)
                if raw.shape != (height, width):
                    raise ValueError("Eyewear mask does not match the source image")
                binary = (raw > 0.5).astype(np.uint8) * 255
                if not binary.any():
                    continue
                masks[class_name] = cv2.bitwise_or(masks[class_name], binary) if class_name in masks else binary
                detections.append({
                    "class_id": class_id, "class_name": class_name, "confidence": confidence,
                    "bbox": [max(0, x1), max(0, y1), min(width, x2), min(height, y2)],
                })
        return {"model_type": self.model_type, "masks": masks, "detections": detections, "semantic_model_available": True}

    def _segment_yolo(self, image: np.ndarray, results=None) -> dict[str, np.ndarray]:
        if results is None:
            results = self.infer(image)
        if results is None:
            return {"front": np.zeros(image.shape[:2], np.uint8), "side": np.zeros(image.shape[:2], np.uint8),
                    "full": np.zeros(image.shape[:2], np.uint8), "model_type": self.model_type, "detections": 0}
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        detections = 0

        for result in results:
            if result.masks is None:
                continue
            for m in result.masks.data:
                resized = cv2.resize(
                    m.cpu().numpy().astype(np.float32),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
                mask = np.maximum(mask, (resized > 0.5).astype(np.uint8) * 255)
                detections += 1

        return {
            "front": mask,
            "side": mask,
            "full": mask,
            "model_type": self.model_type,
            "detections": detections,
        }

    def _segment_opencv(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Fallback: dark-frame threshold with center-biased contour selection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        dark = (gray < 55).astype(np.uint8) * 255
        contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            empty = np.zeros_like(gray)
            return {"front": empty, "side": empty, "full": empty,
                    "model_type": self.model_type, "detections": 0}

        image_center = (w / 2.0, h / 2.0)

        def score(contour: np.ndarray) -> tuple[float, float, int]:
            x, y, contour_w, contour_h = cv2.boundingRect(contour)
            area = float(cv2.contourArea(contour))
            center = (x + contour_w / 2.0, y + contour_h / 2.0)
            normalized_distance = ((center[0] - image_center[0]) / max(w, 1)) ** 2
            normalized_distance += ((center[1] - image_center[1]) / max(h, 1)) ** 2
            aspect = contour_w / max(contour_h, 1)
            aspect_penalty = abs(aspect - 3.0)
            return normalized_distance, aspect_penalty, -area

        selected = min(contours, key=score)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [selected], -1, 255, -1)

        return {
            "front": mask,
            "side": mask,
            "full": mask,
            "model_type": self.model_type,
            "detections": 1,
        }
