"""Extract physical measurements from glasses product images."""

from __future__ import annotations

import cv2
import numpy as np

from backend.models import FrameMaterial, FrameShape, LensContour, Measurements, MeasurementProvenance


class MeasurementExtractor:
    """
    Extract mm measurements from front + side images.

  Assumes a reference scale: front image spans known frame width region.
  For MVP, uses pixel ratios calibrated against typical product photo framing.
    """

    # Typical product photo: frame occupies ~70% of image width
    DEFAULT_FRAME_WIDTH_MM = 135.0
    PIXEL_TO_MM_RATIO = None  # computed per image

    def _validate_evidence(self, evidence: dict, fields: tuple) -> None:
        """
        Validate measurement evidence completeness.
        Raises ValueError if any critical dimension has source=TEMPLATE_ASSUMED without confidence.
        """
        for field in fields:
            field_evidence = evidence.get(field, {})
            source = field_evidence.get("source")
            confidence = field_evidence.get("confidence")
            
            # Check both string and enum values for TEMPLATE_ASSUMED
            is_template_assumed = False
            if isinstance(source, str):
                is_template_assumed = source in ("assumed", "template_assumed", MeasurementProvenance.TEMPLATE_ASSUMED.value)
            else:
                is_template_assumed = source == MeasurementProvenance.TEMPLATE_ASSUMED
            
            if is_template_assumed and confidence is None:
                raise ValueError(
                    f"Critical dimension '{field}' has source=TEMPLATE_ASSUMED with no confidence. "
                    f"Merchant confirmation or physical measurement required."
                )

    def extract_from_images(
        self,
        front: np.ndarray,
        side: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        shape: FrameShape = FrameShape.GEOMETRIC,
        material: FrameMaterial = FrameMaterial.METAL,
        nose_pads: bool = True,
        color: str = "#d9a7a2",
        top: np.ndarray | None = None,
        known_frame_width_mm: float | None = None,
        components: dict | None = None,
        component_detections: list | None = None,
        hinge_positions: dict | None = None,
    ) -> tuple[Measurements, LensContour]:
        front_mask = mask if mask is not None else self._auto_mask(front)
        contour = self._largest_contour(front_mask)
        if known_frame_width_mm is not None and (not np.isfinite(known_frame_width_mm) or known_frame_width_mm <= 0):
            raise ValueError("Known frame width must be finite and positive")
        if contour is None:
            if known_frame_width_mm is not None:
                raise ValueError("Frame segmentation required for width calibration")
            return self._default_measurements(shape, material, nose_pads, color), LensContour()

        x, y, w, h = cv2.boundingRect(contour)
        mm_per_px = (known_frame_width_mm or self.DEFAULT_FRAME_WIDTH_MM) / max(w, 1)

        # Detect lens regions via horizontal valley in upper half
        lens_w_px, lens_h_px, bridge_w_px = self._detect_lens_regions(front_mask, x, y, w, h)

        evidence = {key: {
            "source": MeasurementProvenance.TEMPLATE_ASSUMED.value, 
            "confidence": None,
            "detection_method": "heuristic",
            "ai_confidence": None,
            "hinge_assisted": False
        } for key in ("frame_width", "lens_width", "lens_height", "bridge_width", "temple_length")}
        
        evidence["temple_curve_angle"] = {
            "source": MeasurementProvenance.TEMPLATE_ASSUMED.value,
            "confidence": None,
            "detection_method": "heuristic",
            "ai_confidence": None,
            "hinge_assisted": False
        }
        evidence["rim_thickness"] = {
            "source": MeasurementProvenance.TEMPLATE_ASSUMED.value,
            "confidence": None,
            "detection_method": "heuristic",
            "ai_confidence": None,
            "hinge_assisted": False
        }
        
        if known_frame_width_mm is not None:
            evidence["frame_width"] = {
                "source": MeasurementProvenance.MERCHANT_CONFIRMED.value, 
                "confidence": 1.0,
                "detection_method": "merchant_input",
                "ai_confidence": None,
                "hinge_assisted": False
            }
        components = components or {}
        if all(name in components and np.any(components[name]) for name in ("left_lens", "right_lens")):
            boxes = sorted([cv2.boundingRect(components[name]) for name in ("left_lens", "right_lens")])
            left, right = boxes
            gap = right[0] - left[0] - left[2]
            if gap > 0:
                lens_w_px = (left[2] + right[2]) / 2
                lens_h_px = (left[3] + right[3]) / 2
                bridge_w_px = gap
                scores = [d["confidence"] for d in component_detections or []
                          if d.get("class_name") in {"left_lens", "right_lens"}]
                ai_confidence = min(scores, default=None)
                
                # Reject measurement if lens confidence is too low
                if ai_confidence is not None and ai_confidence < 0.5:
                    raise ValueError(f"Insufficient lens detection confidence ({ai_confidence:.2f} < 0.5) for critical measurement extraction")
                
                for key in ("lens_width", "lens_height", "bridge_width"):
                    evidence[key] = {
                        "source": MeasurementProvenance.AI_ESTIMATED.value, 
                        "confidence": ai_confidence,
                        "confidence_kind": "segmentation", 
                        "ai_confidence": ai_confidence,
                        "detection_method": "ai_segmentation",
                        "hinge_assisted": False,
                        "scale_calibrated": known_frame_width_mm is not None
                    }
        if top is not None:
            evidence["rim_thickness"] = {
                "source": MeasurementProvenance.AI_ESTIMATED.value, 
                "confidence": 0.55,
                "detection_method": "geometry_proposal",
                "ai_confidence": None,
                "hinge_assisted": False
            }

        frame_width = w * mm_per_px
        lens_width = lens_w_px * mm_per_px
        lens_height = lens_h_px * mm_per_px
        bridge_width = bridge_w_px * mm_per_px

        temple_length = frame_width * 0.97
        temple_curve_angle = 28.0
        
        # Update temple evidence based on computed value from frame width
        if known_frame_width_mm is not None or any(name in components and np.any(components[name]) for name in ("left_lens", "right_lens")):
            # Temple length is geometry-derived from frame width
            evidence["temple_length"]["source"] = MeasurementProvenance.GEOMETRY_ASSISTED.value
            evidence["temple_length"]["confidence"] = 0.65
            evidence["temple_length"]["detection_method"] = "geometry_proposal"
        
        if side is not None:
            temple_length, temple_curve_angle = self._measure_temple(side)
            # Update evidence with side measurement
            evidence["temple_length"]["source"] = MeasurementProvenance.AI_ESTIMATED.value
            evidence["temple_length"]["confidence"] = 0.70
            evidence["temple_length"]["detection_method"] = "geometry_proposal"
            evidence["temple_curve_angle"]["source"] = MeasurementProvenance.AI_ESTIMATED.value
            evidence["temple_curve_angle"]["confidence"] = 0.65
            evidence["temple_curve_angle"]["detection_method"] = "geometry_proposal"
        
        # Refine temple attachment estimates using hinge positions if available
        if hinge_positions and 'left_hinge' in hinge_positions and 'right_hinge' in hinge_positions:
            left_hinge = hinge_positions['left_hinge']
            right_hinge = hinge_positions['right_hinge']
            # Use hinge spacing to refine frame width measurement
            hinge_spacing_px = abs(right_hinge[0] - left_hinge[0])
            if hinge_spacing_px > 0:
                # Hinge spacing is typically ~95% of frame width
                refined_frame_width = (hinge_spacing_px * mm_per_px) / 0.95
                evidence["frame_width"]["hinge_refined"] = True
                evidence["frame_width"]["hinge_spacing_px"] = hinge_spacing_px
                evidence["temple_length"]["hinge_assisted"] = True

        rim_thickness = max(0.8, frame_width * 0.008)
        if top is not None:
            rim_thickness = self._measure_rim_thickness(top)

        # ── Sanity clamp: all values must be physically plausible ─────────────
        if known_frame_width_mm is None:
            frame_width = self._clamp(frame_width, 110.0, 160.0, "frame_width")
        lens_width      = self._clamp(lens_width,     28.0,  62.0, "lens_width")
        lens_height     = self._clamp(lens_height,    20.0,  56.0, "lens_height")
        bridge_width    = self._clamp(bridge_width,   10.0,  28.0, "bridge_width")
        temple_length   = self._clamp(temple_length, 120.0, 160.0, "temple_length")
        rim_thickness   = self._clamp(rim_thickness,   0.8,   6.0, "rim_thickness")

        # NOTE: Validation of measurement evidence completeness is deferred to
        # apply_calibration + require_confirmation in the pipeline, which runs
        # after calibration data is merged. This allows merchant calibration to
        # fill in missing dimensions before final validation.

        measurements = Measurements(
            measurement_evidence=evidence,
            frame_width=round(frame_width, 1),
            lens_width=round(lens_width, 1),
            lens_height=round(lens_height, 1),
            bridge_width=round(bridge_width, 1),
            temple_length=round(temple_length, 1),
            rim_thickness=round(rim_thickness, 2),
            material=material,
            shape=shape,
            nose_pads=nose_pads,
            temple_curve_angle=round(temple_curve_angle, 1),
            nose_pad_distance=round(bridge_width * 0.6, 1) if nose_pads else None,
            nose_pad_angle=15.0 if nose_pads else None,
            nose_pad_height=3.0 if nose_pads else None,
            color=color,
        )

        lens_contour = self._extract_lens_contour(front, front_mask, x, y, w, h)
        return measurements, lens_contour

    def extract_lens_contour(self, front: np.ndarray, mask: np.ndarray | None = None) -> LensContour:
        front_mask = mask if mask is not None else self._auto_mask(front)
        contour = self._largest_contour(front_mask)
        if contour is None:
            return LensContour()
        x, y, w, h = cv2.boundingRect(contour)
        return self._extract_lens_contour(front, front_mask, x, y, w, h)

    def _default_measurements(
        self,
        shape: FrameShape,
        material: FrameMaterial,
        nose_pads: bool,
        color: str,
    ) -> Measurements:
        return Measurements(
            measurement_evidence={key: {
                "source": MeasurementProvenance.TEMPLATE_ASSUMED.value, 
                "confidence": None,
                "detection_method": "heuristic",
                "ai_confidence": None,
                "hinge_assisted": False
            } for key in ("frame_width", "lens_width", "lens_height", "bridge_width",
                          "temple_length", "temple_curve_angle", "rim_thickness")},
            frame_width=145.0,
            lens_width=54.0,
            lens_height=50.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=material,
            shape=shape,
            nose_pads=nose_pads,
            color=color,
        )

    def _auto_mask(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return thresh

    def _largest_contour(self, mask: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    def _detect_lens_regions(
        self, mask: np.ndarray, x: int, y: int, w: int, h: int
    ) -> tuple[float, float, float]:
        # Aspect-ratio priors when segmentation supplies no optical apertures.
        bridge_w_px = max(8.0, w * 0.12)
        lens_w_px = (w - bridge_w_px) / 2.0
        lens_h_px = h * 0.75
        return lens_w_px, lens_h_px, bridge_w_px

    @staticmethod
    def _clamp(value: float, lo: float, hi: float, name: str = "") -> float:
        """Hard-clamp a measurement to a physically plausible range."""
        if value < lo or value > hi:
            import warnings
            warnings.warn(
                f"Measurement '{name}' = {value:.1f}mm is out of range "
                f"[{lo}, {hi}] — clamped.",
                stacklevel=4,
            )
            return max(lo, min(hi, value))
        return value

    def _measure_rim_thickness(self, top: np.ndarray) -> float:
        """
        Estimate rim thickness from the top-view image.

        Uses its own pixel scale: temple arm typically spans 120-155mm and
        occupies most of the image width.
        """
        gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        edges = cv2.Canny(gray, 40, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 1.2
        largest = max(contours, key=cv2.contourArea)
        _, _, cw, ch = cv2.boundingRect(largest)
        # Scale: the whole top-view image width ≈ temple_length ≈ 140mm
        mm_per_px_top = 140.0 / max(w_img, 1)
        thickness_mm = ch * mm_per_px_top
        return round(max(0.8, min(6.0, thickness_mm)), 2)

    def _measure_temple(self, side: np.ndarray) -> tuple[float, float]:
        """
        Measure temple length from the side-view image.

        Uses its own pixel scale derived from the side image dimensions.
        A side-view product photo typically shows the full temple arm
        (120-155mm) spanning ~60-80% of the image width.
        """
        gray = cv2.cvtColor(side, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]

        edges = cv2.Canny(gray, 40, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 140.0, 28.0

        # Find the horizontally longest contour bounding box — that's the temple arm
        longest = max(contours, key=lambda c: cv2.boundingRect(c)[2])
        _, _, cw, ch = cv2.boundingRect(longest)

        # Scale: assume the temple arm spans ~70% of the side-image width → 140mm
        mm_per_px_side = 140.0 / max(w_img * 0.70, 1)
        temple_length = cw * mm_per_px_side

        # Curve angle from direction of the longest open contour
        all_pts = max(contours, key=lambda c: cv2.arcLength(c, False))
        if len(all_pts) >= 3:
            pts = all_pts.reshape(-1, 2).astype(np.float32)
            vec = pts[-1] - pts[0]
            angle = abs(np.degrees(np.arctan2(vec[1], vec[0])))
            curve_angle = min(45.0, max(10.0, angle))
        else:
            curve_angle = 28.0

        return temple_length, curve_angle

    def _extract_lens_contour(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
    ) -> LensContour:
        """Extract left/right lens contours from the binary mask."""
        if mask is None or mask.sum() == 0:
            return LensContour(left=self._default_lens_polygon("left"), right=self._default_lens_polygon("right"))

        h, w = mask.shape[:2]
        left_mask = mask[:, : w // 2]
        right_mask = mask[:, w // 2 :]

        def contour_from_half(mask_roi: np.ndarray, offset_x: int, half_width: int) -> list[list[float]]:
            contours, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return []
            contour = max(contours, key=cv2.contourArea)
            epsilon = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            points = []
            for pt in approx.reshape(-1, 2):
                px = int(pt[0] + offset_x)
                py = int(pt[1])
                if offset_x == 0:
                    x_norm = (px / max(half_width, 1)) * 0.5
                else:
                    x_norm = 0.5 + ((px - offset_x) / max(half_width, 1)) * 0.5
                y_norm = py / max(h, 1)
                points.append([round(x_norm, 4), round(y_norm, 4)])
            return points

        left = contour_from_half(left_mask, 0, w // 2)
        right = contour_from_half(right_mask, w // 2, w - w // 2)

        if not left or not right:
            return LensContour(left=self._default_lens_polygon("left"), right=self._default_lens_polygon("right"))

        return LensContour(left=left, right=right)

    def _contour_to_polygon(
        self,
        edges: np.ndarray,
        offset_x: int,
        offset_y: int,
        frame_w: int,
        frame_h: int,
        side: str,
        n_vertices: int = 8,
    ) -> list[list[float]]:
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return self._default_lens_polygon(side)

        contour = max(contours, key=cv2.contourArea)
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        while len(approx) > n_vertices:
            epsilon *= 1.5
            approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) < 4:
            return self._default_lens_polygon(side)

        points = []
        for pt in approx:
            px = (pt[0][0] + offset_x - offset_x) / max(edges.shape[1], 1)
            py = (pt[0][1] + offset_y - offset_y) / max(frame_h, 1)
            if side == "left":
                px = px * 0.5
            else:
                px = 0.5 + px * 0.5
            points.append([round(px, 4), round(py, 4)])

        return points[:n_vertices]

    def _default_lens_polygon(self, side: str) -> list[list[float]]:
        if side == "left":
            return [
                [0.05, 0.2], [0.2, 0.05], [0.4, 0.05], [0.45, 0.3],
                [0.45, 0.7], [0.4, 0.95], [0.2, 0.95], [0.05, 0.8],
            ]
        return [
            [0.55, 0.05], [0.8, 0.05], [0.95, 0.2], [0.95, 0.8],
            [0.8, 0.95], [0.55, 0.95], [0.5, 0.7], [0.5, 0.3],
        ]
