"""Multi-view fusion for canonical 11-component anatomy observations.

Combines per-view ``AnatomyObservation`` results into a single fused component
set. Rules:

- Anatomical left/right identity is carried by the annotation ID and is never
  re-derived from image position during fusion.
- Pixel masks from different camera views are NEVER merged into one image
  coordinate system — fusion selects the single most reliable observation per
  component.
- View relevance is respected: front views are authoritative for lens/rim/
  bridge/nose-pad evidence, side views for temple/hinge evidence, top views
  for rim/temple opening evidence. Irrelevant views are down-weighted, not
  excluded — a component visible only in an unusual view is still used.
- Components not confidently observed in any view remain unavailable or
  unresolved — never fabricated.
- Provenance, confidence and source view are preserved per component.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.segmentation.anatomy_schema import (
    ANATOMY_IDS,
    STATUS_AI_DETECTED,
    STATUS_GEOMETRY_PROPOSED,
    STATUS_UNAVAILABLE,
    AnatomyObservation,
)

# Component groups and the views that can physically see them.
_FRONT_COMPONENTS = {1, 2, 3, 4, 5, 10, 11}          # lenses, rims, bridge, pads
_SIDE_COMPONENTS = {6, 7, 8, 9}                       # temples, hinges
_TOP_COMPONENTS = {3, 4, 6, 7}                        # rim opening, temples

_VIEW_ALIASES = {
    "front": "front", "frontal": "front",
    "side": "side", "left_side": "side", "right_side": "side",
    "top": "top", "overhead": "top",
    "folded": "folded", "alternate": "alternate",
    "perspective": "perspective", "angled": "perspective",
    "three_quarter": "perspective", "oblique": "perspective",
}


def normalize_view(view: str | None) -> str:
    return _VIEW_ALIASES.get((view or "unknown").lower().strip(), "unknown")


def _view_weight(view: str, aid: int) -> float:
    """Relevance multiplier for a component observed in a given view."""
    v = normalize_view(view)
    if aid in _SIDE_COMPONENTS:
        table = {"side": 1.0, "top": 0.8, "front": 0.5, "perspective": 0.6,
                 "folded": 0.4, "alternate": 0.4, "unknown": 0.4}
    elif aid in _TOP_COMPONENTS and aid not in _FRONT_COMPONENTS:
        table = {"top": 1.0, "side": 0.7, "front": 0.6, "perspective": 0.6,
                 "folded": 0.4, "alternate": 0.4, "unknown": 0.4}
    else:
        # Front-visible components (lenses, rims, bridge, pads).
        table = {"front": 1.0, "perspective": 0.6, "top": 0.4, "side": 0.15,
                 "folded": 0.3, "alternate": 0.3, "unknown": 0.4}
    return table.get(v, 0.3)


@dataclass
class FusedAnatomy:
    masks: dict[int, np.ndarray] = field(default_factory=dict)
    ai_detected: set[int] = field(default_factory=set)
    geometry_proposed: set[int] = field(default_factory=set)
    unavailable: set[int] = field(default_factory=set)
    component_sources: dict[int, dict] = field(default_factory=dict)
    component_status: dict[int, str] = field(default_factory=dict)
    unresolved: set[int] = field(default_factory=set)
    unpaired_evidence: dict[str, int] = field(default_factory=dict)
    views_used: list[str] = field(default_factory=list)
    rejected_views: list[dict] = field(default_factory=list)
    requires_manual_review: bool = True


def _score_observation(obs: AnatomyObservation, aid: int) -> float:
    """Reliability score for one component in one view (before view weight)."""
    mask = obs.masks.get(aid)
    if mask is None or not mask.any():
        return -1.0
    area = float(cv2.countNonZero(mask))
    conf = 0.0
    for det in obs.detections:
        if det.get("annotation_id") == aid and det.get("provenance") == "ai":
            conf = max(conf, float(det.get("confidence") or 0.0))
    if aid in obs.ai_detected:
        # AI confidence dominates; area breaks ties between detections.
        return conf * 1000.0 + min(area, 1e6) / 1e6
    # Geometry proposals rank below any confident AI detection.
    return area / 1e6


def fuse_views(
    observations: list[AnatomyObservation],
    rejected_views: list[dict] | None = None,
) -> FusedAnatomy:
    """Fuse per-view anatomy observations into one component set."""
    fused = FusedAnatomy()
    fused.rejected_views = list(rejected_views or [])
    if not observations:
        fused.unavailable = set(ANATOMY_IDS)
        fused.component_status = {aid: STATUS_UNAVAILABLE for aid in ANATOMY_IDS}
        return fused

    fused.views_used = [o.view for o in observations]
    height, width = None, None
    for obs in observations:
        for mask in obs.masks.values():
            height, width = mask.shape[:2]
            break
        if height is not None:
            break

    for aid in ANATOMY_IDS:
        best_obs, best_score, best_weight = None, -1.0, 0.0
        for obs in observations:
            base = _score_observation(obs, aid)
            if base < 0:
                continue
            weight = _view_weight(obs.view, aid)
            score = base * weight
            if score > best_score:
                best_obs, best_score, best_weight = obs, score, weight
        if best_obs is None:
            fused.unavailable.add(aid)
            fused.component_status[aid] = STATUS_UNAVAILABLE
            continue
        mask = best_obs.masks[aid]
        if height is not None and mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        fused.masks[aid] = mask
        provenance = STATUS_AI_DETECTED if aid in best_obs.ai_detected else STATUS_GEOMETRY_PROPOSED
        if provenance == STATUS_AI_DETECTED:
            fused.ai_detected.add(aid)
        else:
            fused.geometry_proposed.add(aid)
        fused.component_status[aid] = provenance
        conf = max(
            (float(d.get("confidence") or 0.0) for d in best_obs.detections
             if d.get("annotation_id") == aid and d.get("provenance") == "ai"),
            default=None,
        )
        fused.component_sources[aid] = {
            "view": best_obs.view,
            "view_weight": best_weight,
            "provenance": provenance,
            "confidence": conf,
            "score": best_score,
        }

    # Carry unresolved-orientation evidence counts for diagnostics.
    for obs in observations:
        for label in obs.unpaired_masks:
            fused.unpaired_evidence[label] = fused.unpaired_evidence.get(label, 0) + 1
        for aid, status in obs.component_status.items():
            if aid in fused.component_status and fused.component_status[aid] == STATUS_UNAVAILABLE:
                if status != STATUS_UNAVAILABLE:
                    fused.component_status[aid] = status

    fused.unavailable = {
        aid for aid in ANATOMY_IDS
        if fused.component_status.get(aid) == STATUS_UNAVAILABLE
    }
    fused.unresolved = {
        aid for aid in ANATOMY_IDS
        if fused.component_status.get(aid) not in (STATUS_AI_DETECTED, STATUS_GEOMETRY_PROPOSED, STATUS_UNAVAILABLE)
        and aid not in fused.masks
    }
    fused.requires_manual_review = bool(fused.unavailable or fused.unresolved) or not fused.ai_detected
    return fused
