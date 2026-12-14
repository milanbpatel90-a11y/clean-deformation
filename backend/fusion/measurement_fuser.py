"""Measurement fuser — combine multi-view measurements into one consistent set."""

from __future__ import annotations

import numpy as np

from backend.models import Measurements


class MeasurementFuser:
    """Fuses measurements from front, side, top, and perspective views."""

    VIEW_WEIGHTS = {
        "front": 1.0,
        "side": 0.85,
        "top": 0.7,
        "three_quarter": 0.6,
        "perspective": 0.5,
        "unknown": 0.4,
    }

    def fuse(self, views: list[tuple[str, Measurements]]) -> Measurements:
        if not views:
            raise ValueError("Cannot fuse empty list of measurements")

        by_view: dict[str, list[Measurements]] = {}
        for view_type, m in views:
            key = (view_type or "unknown").lower().strip()
            if key in ("left_side", "right_side"):
                key = "side"
            by_view.setdefault(key, []).append(m)

        any_ms = [m for ms_list in by_view.values() for m in ms_list]
        front_ms = by_view.get("front", [])
        base_ms = front_ms[0] if front_ms else any_ms[0]
        
        # Track fusion quality metrics
        fusion_quality = {
            "data_sources_count": len(views),
            "ai_detection_coverage": 0,
            "confidence_range": [1.0, 0.0],
            "outliers_rejected": 0
        }

        def weighted_avg(attr: str, preferred: list[str] | None = None) -> float | None:
            def collect(only: list[str] | None) -> list[tuple[float, float]]:
                pairs: list[tuple[float, float]] = []
                for vtype, ms_list in by_view.items():
                    if only is not None and vtype not in only:
                        continue
                    w = self.VIEW_WEIGHTS.get(vtype, 0.4)
                    for m in ms_list:
                        val = getattr(m, attr, None)
                        if val is None:
                            continue
                        try:
                            evidence_dict = m.measurement_evidence.get(attr, {})
                            score = evidence_dict.get("confidence")
                            detection_method = evidence_dict.get("detection_method")
                            
                            # Prioritize AI segmentation (weight 1.0) over geometry proposals (weight 0.7)
                            method_weight = 1.0
                            if detection_method == "geometry_proposal":
                                method_weight = 0.7
                            elif detection_method == "heuristic":
                                method_weight = 0.5
                            elif detection_method == "ai_segmentation":
                                method_weight = 1.0
                                fusion_quality["ai_detection_coverage"] += 1
                            
                            confidence_weight = max(.01, float(score)) if score is not None else 1.0
                            total_weight = w * method_weight * confidence_weight
                            pairs.append((float(val), total_weight))
                            
                            # Track confidence range
                            if score is not None:
                                fusion_quality["confidence_range"][0] = min(fusion_quality["confidence_range"][0], score)
                                fusion_quality["confidence_range"][1] = max(fusion_quality["confidence_range"][1], score)
                        except (TypeError, ValueError):
                            continue
                return pairs

            # Views that can actually see the quantity are authoritative: pool them first and
            # only fall back to every view when none of them reported it.
            pairs = collect(preferred) if preferred else []
            if not preferred:
                pairs = collect(None)
            if not pairs:
                return None
            values = np.array([p[0] for p in pairs], dtype=float)
            weights = np.array([p[1] for p in pairs], dtype=float)
            original_count = len(values)
            if len(values) >= 3:
                median = float(np.median(values))
                mad = float(np.median(np.abs(values - median)))
                mad = max(mad, 0.02 * abs(median), 1e-6)
                keep = np.abs(values - median) <= 3.0 * mad
                values, weights = values[keep], weights[keep]
                fusion_quality["outliers_rejected"] += (original_count - len(values))
            if len(values) == 0:
                return None
            return float(np.average(values, weights=weights))

        frame_width = weighted_avg("frame_width", ["front"]) or base_ms.frame_width
        lens_width = weighted_avg("lens_width", ["front"]) or base_ms.lens_width
        lens_height = weighted_avg("lens_height", ["front"]) or base_ms.lens_height
        bridge_width = weighted_avg("bridge_width", ["front"]) or base_ms.bridge_width

        temple_length = weighted_avg("temple_length", ["side"])
        temple_curve_angle = weighted_avg("temple_curve_angle", ["side"])
        if temple_length is None:
            temple_length = frame_width * 0.97
        if temple_curve_angle is None:
            temple_curve_angle = 28.0

        rim_thickness = weighted_avg("rim_thickness", ["top"])
        if rim_thickness is None:
            rim_thickness = max(0.8, frame_width * 0.008)

        nose_pads = base_ms.nose_pads
        material = base_ms.material
        shape = base_ms.shape
        color = base_ms.color
        lens_color = next((m.lens_color for m in any_ms if m.lens_color is not None), None)
        lens_opacity = next((m.lens_opacity for m in any_ms if m.lens_opacity is not None), None)

        frame_width = float(np.clip(frame_width, 100.0, 180.0))
        lens_width = float(np.clip(lens_width, 28.0, 70.0))
        lens_height = float(np.clip(lens_height, 18.0, 58.0))
        bridge_width = float(np.clip(bridge_width, 8.0, 30.0))
        temple_length = float(np.clip(temple_length, 115.0, 160.0))
        rim_thickness = float(np.clip(rim_thickness, 0.5, 4.0))

        evidence = base_ms.measurement_evidence.copy()
        for key in ("temple_length", "temple_curve_angle"):
            side_sources = ["estimated_from_side", "ai_estimated", "geometry_assisted"]
            if any(m.measurement_evidence.get(key, {}).get("source") in side_sources
                   for m in by_view.get("side", [])):
                existing = evidence.get(key, {})
                if isinstance(existing, dict):
                    existing["source"] = "ai_estimated"
                else:
                    evidence[key] = {"source": "ai_estimated", "confidence": 0.65}
        
        # Normalize confidence range for output
        if fusion_quality["confidence_range"][0] > fusion_quality["confidence_range"][1]:
            fusion_quality["confidence_range"] = [0.0, 1.0]
        
        return Measurements(
            measurement_evidence=evidence,
            fusion_quality=fusion_quality,
            frame_width=round(frame_width, 1),
            lens_width=round(lens_width, 1),
            lens_height=round(lens_height, 1),
            bridge_width=round(bridge_width, 1),
            temple_length=round(temple_length, 1),
            rim_thickness=round(rim_thickness, 2),
            material=material,
            shape=shape,
            nose_pads=nose_pads,
            temple_curve_angle=round(float(temple_curve_angle), 1),
            nose_pad_distance=round(bridge_width * 0.6, 1) if nose_pads else None,
            nose_pad_angle=15.0 if nose_pads else None,
            nose_pad_height=3.0 if nose_pads else None,
            color=color,
            lens_color=lens_color,
            lens_opacity=lens_opacity,
        )
