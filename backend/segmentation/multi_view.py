"""Multi-view fusion for canonical 11-component anatomy observations.

Combines per-view ``AnatomyObservation`` results into a single fused component
set. Rules:

- Anatomical left/right identity is carried by the annotation ID and is never
  re-derived from image position during fusion.
- For each component, the observation with the highest detection confidence
  (AI) or largest reliable mask area (geometry proposals) wins.
- Components not visible in any view remain unavailable — never fabricated.
- Provenance is preserved per component: ai_detected vs geometry_proposed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.segmentation.anatomy_schema import ANATOMY_IDS, AnatomyObservation


@dataclass
class FusedAnatomy:
    masks: dict[int, np.ndarray] = field(default_factory=dict)
    ai_detected: set[int] = field(default_factory=set)
    geometry_proposed: set[int] = field(default_factory=set)
    unavailable: set[int] = field(default_factory=set)
    component_sources: dict[int, dict] = field(default_factory=dict)
    views_used: list[str] = field(default_factory=list)
    requires_manual_review: bool = True


def _score_observation(obs: AnatomyObservation, aid: int) -> float:
    """Reliability score for one component in one view."""
    mask = obs.masks.get(aid)
    if mask is None or not mask.any():
        return -1.0
    area = float(cv2.countNonZero(mask))
    conf = 0.0
    for det in obs.detections:
        if det.get("annotation_id") == aid and det.get("provenance") == "ai":
            conf = max(conf, float(det.get("confidence") or 0.0))
    if aid in obs.ai_detected:
        return conf * 1000.0 + min(area, 1e6) / 1e6
    # Geometry proposals rank below any confident AI detection.
    return area / 1e6


def fuse_views(observations: list[AnatomyObservation]) -> FusedAnatomy:
    """Fuse per-view anatomy observations into one component set."""
    fused = FusedAnatomy()
    if not observations:
        fused.unavailable = set(ANATOMY_IDS)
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
        best_obs, best_score = None, -1.0
        for obs in observations:
            score = _score_observation(obs, aid)
            if score > best_score:
                best_obs, best_score = obs, score
        if best_obs is None or best_score < 0:
            fused.unavailable.add(aid)
            continue
        mask = best_obs.masks[aid]
        if height is not None and mask.shape[:2] != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        fused.masks[aid] = mask
        provenance = "ai" if aid in best_obs.ai_detected else "geometry_proposed"
        if provenance == "ai":
            fused.ai_detected.add(aid)
        else:
            fused.geometry_proposed.add(aid)
        fused.component_sources[aid] = {
            "view": best_obs.view,
            "provenance": provenance,
            "score": best_score,
        }

    fused.unavailable = set(ANATOMY_IDS) - set(fused.masks)
    fused.requires_manual_review = bool(fused.unavailable) or not fused.ai_detected
    return fused
