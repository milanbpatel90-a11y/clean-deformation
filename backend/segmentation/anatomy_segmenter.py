"""11-component anatomical segmentation interface (Jigu V2 schema).

Wraps the existing ``GlassesSegmenter`` YOLO backend and projects its output
onto the canonical 11-component annotation schema. Guarantees:

- Per-instance confidence filtering is applied BEFORE masks are combined.
- Masks are returned at the original image resolution and orientation.
- Only classes the checkpoint actually emits are reported as AI detections.
- Wearer left/right splitting of unpaired checkpoint classes is only applied
  to views where the documented unmirrored-front-photo assumption holds.
  Side, top, folded and perspective views keep unpaired evidence unresolved
  instead of guessing an orientation.
- Components with no supporting evidence are marked unavailable, not guessed.
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.segmentation.anatomy_schema import (
    ANATOMY_IDS,
    LEGACY_COMPONENT_NAMES,
    STATUS_AI_DETECTED,
    STATUS_GEOMETRY_PROPOSED,
    STATUS_SPLIT_FAILED,
    STATUS_UNAVAILABLE,
    STATUS_UNRESOLVED_ORIENTATION,
    AnatomyObservation,
    build_class_map,
)

# Paired annotation IDs produced by geometrically splitting an unpaired
# checkpoint class (e.g. eyewear_rim -> left_rim + right_rim).
_PAIRED_TARGETS = {
    "eyewear_rim": (3, 4),
    "rim": (3, 4),
    "eyewear_temple": (6, 7),
    "temple": (6, 7),
    "nose_pad": (10, 11),
}

# Views where the unmirrored front-photo wearer-side convention may be applied.
# Side, top, folded and perspective photographs do not satisfy it, so unpaired
# evidence from those views is kept unresolved rather than misassigned.
_SIDE_RESOLVABLE_VIEWS = {"front"}

# Documented wearer-side convention for unmirrored front catalog photos:
# the wearer's left side appears on the image right.
_WEARER_LEFT_IS_IMAGE_RIGHT = True
_ORIENTATION_ASSUMPTION = "unmirrored_front_photo"


def _split_unpaired(mask: np.ndarray, min_area_ratio: float = 0.15) -> dict[int, np.ndarray]:
    """Split an unpaired component mask into wearer left/right proposals.

    Uses connected components; each significant blob is assigned a wearer
    side by centroid x position relative to the image midline. Returns
    {3: wearer-left mask, 4: wearer-right mask} in generic side slots —
    callers remap the slots onto the correct annotation ID pair.
    """
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    if num <= 1:
        return {}
    total = int(stats[1:, cv2.CC_STAT_AREA].sum())
    if total == 0:
        return {}
    blobs = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= max(8, min_area_ratio * total):
            blobs.append((i, area, centroids[i][0]))
    if len(blobs) < 2:
        return {}
    blobs.sort(key=lambda b: b[2])  # image-left to image-right
    midpoint = mask.shape[1] / 2.0
    left_ids, right_ids = [], []
    for label_id, _area, cx in blobs:
        # Wearer-left is image-right for unmirrored front photos.
        (left_ids if (_WEARER_LEFT_IS_IMAGE_RIGHT == (cx > midpoint)) else right_ids).append(label_id)
    if not left_ids or not right_ids:
        return {}
    out: dict[int, np.ndarray] = {}
    for key, ids in ((3, left_ids), (4, right_ids)):
        side = np.zeros_like(mask)
        for label_id in ids:
            side = cv2.bitwise_or(side, np.where(labels == label_id, mask, 0).astype(np.uint8))
        out[key] = side
    return out


def _split_for_pair(mask: np.ndarray, pair: tuple[int, int]) -> dict[int, np.ndarray]:
    """Split an unpaired mask and assign blobs to the requested annotation IDs."""
    generic = _split_unpaired(mask)
    if len(generic) != 2:
        return {}
    ids = sorted(generic)
    return {pair[0]: generic[ids[0]], pair[1]: generic[ids[1]]}


class AnatomySegmenter:
    """Projects checkpoint detections onto the canonical 11-component schema."""

    def __init__(self, segmenter=None, confidence_threshold: float = 0.6):
        if segmenter is None:
            from backend.segmentation.segmenter import GlassesSegmenter

            segmenter = GlassesSegmenter()
        self._segmenter = segmenter
        self._model = getattr(segmenter, "_model", None)
        self.confidence_threshold = confidence_threshold
        self.model_type = getattr(segmenter, "model_type", "unavailable")
        labels = []
        if self._model is not None:
            names = getattr(self._model, "names", {})
            labels = list(names.values()) if isinstance(names, dict) else list(names)
        self.class_map = build_class_map(labels)
        self.checkpoint_classes = sorted(labels)

    @property
    def supports_full_v2(self) -> bool:
        """True only when the checkpoint emits every wearer-resolved V2 class."""
        ai_ids = {
            m.annotation_id for m in self.class_map.values() if m.provenance == "ai"
        }
        return set(ANATOMY_IDS) <= ai_ids

    def segment_anatomy(
        self,
        image: np.ndarray,
        view: str = "front",
        confidence_threshold: float | None = None,
        results=None,
    ) -> AnatomyObservation:
        """Segment one image into the canonical 11-component schema.

        Args:
            image: BGR image at its original resolution.
            view: view label ("front", "angled", "side", "top", "folded",
                "perspective", ...). Only "front" permits geometric wearer-side
                splitting of unpaired checkpoint classes.
            confidence_threshold: per-instance confidence gate applied before
                any mask combination. Defaults to the instance threshold.
            results: optional precomputed ultralytics results (from
                GlassesSegmenter.infer()) to avoid duplicate inference.
        """
        threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        view_key = (view or "unknown").lower().strip()
        obs = AnatomyObservation(view=view_key, confidence_threshold=threshold)
        if image is None or image.size == 0:
            obs.unavailable = set(ANATOMY_IDS)
            obs.component_status = {aid: STATUS_UNAVAILABLE for aid in ANATOMY_IDS}
            obs.requires_manual_review = True
            return obs
        height, width = image.shape[:2]

        if self._model is None:
            obs.unavailable = set(ANATOMY_IDS)
            obs.component_status = {aid: STATUS_UNAVAILABLE for aid in ANATOMY_IDS}
            return obs

        if results is None:
            infer = getattr(self._segmenter, "infer", None)
            results = infer(image) if infer is not None else self._model(image, verbose=False, retina_masks=True)

        # Accumulate per-class instance masks after per-instance filtering.
        class_instances: dict[str, list[tuple[np.ndarray, float, dict]]] = {}
        model_names = getattr(self._model, "names", {})
        name_of = (
            (lambda i: model_names.get(i, i))
            if isinstance(model_names, dict)
            else (lambda i: model_names[i])
        )

        for result in results or []:
            if result.masks is None or result.boxes is None:
                continue
            for index, box in enumerate(result.boxes):
                class_id = int(box.cls[0].item())
                label = str(name_of(class_id))
                confidence = float(box.conf[0].item())
                if confidence < threshold:
                    continue  # filter BEFORE combining instance masks
                if index >= len(result.masks.data):
                    continue
                raw = result.masks.data[index].detach().cpu().numpy().astype(np.float32)
                if raw.shape != (height, width):
                    raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
                binary = (raw > 0.5).astype(np.uint8) * 255
                if not binary.any():
                    continue
                coords = box.xyxy[0].detach().cpu().numpy().tolist()
                det = {
                    "class_label": label,
                    "confidence": confidence,
                    "bbox": [
                        max(0, int(round(coords[0]))),
                        max(0, int(round(coords[1]))),
                        min(width, int(round(coords[2]))),
                        min(height, int(round(coords[3]))),
                    ],
                    "view": view_key,
                }
                class_instances.setdefault(label, []).append((binary, confidence, det))

        # Map checkpoint classes onto annotation IDs.
        ai_union: dict[int, np.ndarray] = {}
        unpaired: dict[str, np.ndarray] = {}

        for label, instances in class_instances.items():
            mapping = self.class_map.get(label)
            if mapping is None:
                continue
            combined = np.zeros((height, width), dtype=np.uint8)
            for binary, _confidence, _det in instances:
                combined = cv2.bitwise_or(combined, binary)
            if mapping.provenance == "ai" and mapping.annotation_id is not None:
                aid = mapping.annotation_id
                ai_union[aid] = cv2.bitwise_or(ai_union.get(aid, np.zeros_like(combined)), combined)
                for _b, _c, det in instances:
                    obs.detections.append({**det, "annotation_id": aid, "provenance": "ai"})
            elif mapping.provenance == "ai_unpaired":
                unpaired[label] = cv2.bitwise_or(unpaired.get(label, np.zeros_like(combined)), combined)
                for _b, _c, det in instances:
                    obs.detections.append({**det, "annotation_id": None, "provenance": "ai_unpaired"})

        side_resolvable = view_key in _SIDE_RESOLVABLE_VIEWS
        for label, mask in unpaired.items():
            pair = _PAIRED_TARGETS.get(label)
            if pair is None:
                continue
            if not side_resolvable:
                # Keep the evidence but refuse to guess wearer sides on
                # non-front views.
                obs.unpaired_masks[label] = mask
                for aid in pair:
                    obs.component_status[aid] = STATUS_UNRESOLVED_ORIENTATION
                obs.detections.append(
                    {
                        "class_label": label,
                        "annotation_id": None,
                        "confidence": None,
                        "provenance": "ai_unpaired_unresolved",
                        "view": view_key,
                        "note": "wearer side not resolvable from this view",
                    }
                )
                continue
            split = _split_for_pair(mask, pair)
            if not split:
                for aid in pair:
                    obs.component_status[aid] = STATUS_SPLIT_FAILED
                continue
            for aid, side_mask in split.items():
                if not side_mask.any():
                    continue
                obs.masks[aid] = side_mask
                obs.geometry_proposed.add(aid)
                obs.detections.append(
                    {
                        "class_label": label,
                        "annotation_id": aid,
                        "confidence": None,
                        "provenance": "geometry_proposed",
                        "view": view_key,
                        "orientation_assumption": _ORIENTATION_ASSUMPTION,
                        "note": "wearer side resolved geometrically; not an AI detection",
                    }
                )
            obs.orientation_assumption = _ORIENTATION_ASSUMPTION

        for aid, mask in ai_union.items():
            if mask.any():
                obs.masks[aid] = mask
                obs.ai_detected.add(aid)

        # Per-component resolution status for diagnostics.
        for aid in ANATOMY_IDS:
            if aid in obs.component_status:
                continue
            if aid in obs.ai_detected:
                obs.component_status[aid] = STATUS_AI_DETECTED
            elif aid in obs.geometry_proposed:
                obs.component_status[aid] = STATUS_GEOMETRY_PROPOSED
            else:
                obs.component_status[aid] = STATUS_UNAVAILABLE
        obs.unavailable = {
            aid for aid in ANATOMY_IDS
            if aid not in obs.masks
            and obs.component_status.get(aid) == STATUS_UNAVAILABLE
        }
        obs.requires_manual_review = bool(obs.unavailable) or not obs.ai_detected
        return obs

    def to_legacy_components(self, obs: AnatomyObservation) -> dict[str, np.ndarray]:
        """Map anatomy masks onto the component names the pipeline consumes."""
        return {
            LEGACY_COMPONENT_NAMES[aid]: m
            for aid, m in obs.masks.items()
            if aid in LEGACY_COMPONENT_NAMES
        }
