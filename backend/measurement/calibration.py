"""Physical anchors and per-dimension evidence for a single product."""
import re
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.models import Measurements

FIELDS = ("frame_width", "lens_width", "lens_height", "bridge_width", "temple_length")


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    frame_width: float | None = Field(None, gt=0)
    lens_width: float | None = Field(None, gt=0)
    lens_height: float | None = Field(None, gt=0)
    bridge_width: float | None = Field(None, gt=0)
    temple_length: float | None = Field(None, gt=0)
    source: Literal["merchant_provided","physically_measured"] = "merchant_provided"
    rim_thickness: float | None = Field(None, gt=0, le=12)
    material: Literal["metal","acetate","plastic","titanium","mixed"] | None = None
    size_marking: str | None = None
    marker_mm: float | None = Field(None,gt=0)
    marker_pixels: float | None = Field(None,gt=0)
    marker_coplanar: bool = False
    hinge_left_mm: tuple[float, float, float] | None = Field(None, description="Left hinge position in mm (x, y, z)")
    hinge_right_mm: tuple[float, float, float] | None = Field(None, description="Right hinge position in mm (x, y, z)")

    @field_validator("hinge_left_mm")
    @classmethod
    def validate_hinge_left(cls, v):
        if v is not None and v[0] >= 0:
            raise ValueError("Left hinge x coordinate must be negative")
        return v

    @field_validator("hinge_right_mm")
    @classmethod
    def validate_hinge_right(cls, v):
        if v is not None and v[0] <= 0:
            raise ValueError("Right hinge x coordinate must be positive")
        return v

    def calibration_completeness_score(self) -> float:
        """Return 0.0-1.0 based on how many required dimensions have merchant/physical source."""
        merchant_sources = {"merchant_provided", "physically_measured"}
        count = 0
        for field in FIELDS:
            val = getattr(self, field)
            if val is not None and self.source in merchant_sources:
                count += 1
        return count / len(FIELDS)

    @classmethod
    def with_frame_reference(cls,calibration,known_width):
        calibration=calibration or cls()
        if known_width is None:
            return calibration
        if calibration.frame_width is not None and abs(calibration.frame_width-known_width)>.5:
            raise ValueError("Conflicting merchant frame widths")
        return cls(**(calibration.model_dump()|{"frame_width":known_width}))

    def anchors(self):
        values = {}
        if self.size_marking:
            match = re.fullmatch(r"\s*(\d{2})\s*[-□–]\s*(\d{2})\s*[-–]\s*(\d{3})\s*", self.size_marking)
            if not match:
                raise ValueError("Expected eyewear size marking such as 50-18-145")
            values.update(zip(("lens_width","bridge_width","temple_length"),map(float,match.groups())))
        for key in FIELDS:
            val = getattr(self,key)
            if val is not None:
                if key in values and abs(val-values[key]) > .5:
                    raise ValueError(f"Conflicting size marking and supplied {key}")
                values[key]=val
        return values


def apply_calibration(base, calibration, pixels=None):
    calibration = calibration or Calibration()
    anchors = calibration.anchors()
    pixels = pixels or {}
    if all(key in anchors for key in FIELDS):
        pixels = {}
    
    # Validate hinge positions against frame geometry
    if calibration.hinge_left_mm and calibration.hinge_right_mm and "frame_width" in anchors:
        hinge_spacing = abs(calibration.hinge_right_mm[0] - calibration.hinge_left_mm[0])
        frame_width = anchors["frame_width"]
        # Hinges should be near ±frame_width/2 (typically 95% of frame width)
        # Allow 5% tolerance to accommodate temple attachment geometry variations
        expected_hinge_spacing = frame_width * 0.95
        if abs(hinge_spacing - expected_hinge_spacing) > frame_width * 0.05:
            raise ValueError(f"Hinge spacing {hinge_spacing:.1f}mm inconsistent with frame width {frame_width:.1f}mm (expected ~{expected_hinge_spacing:.1f}mm ± {frame_width * 0.05:.1f}mm)")
    
    scales = []
    if calibration.marker_mm is not None or calibration.marker_pixels is not None:
        if not (calibration.marker_mm and calibration.marker_pixels and calibration.marker_coplanar):
            raise ValueError("Marker requires coplanar length and pixel span in the front reference")
        scales.append(calibration.marker_mm/calibration.marker_pixels)
    for key in ("lens_width","frame_width"):
        if key in pixels and key in anchors:
            scales.append(anchors[key]/pixels[key])
    if scales and max(scales)/min(scales) > 1.06:
        raise ValueError("Physical anchors disagree with front-image scale")
    evidence = {k:dict(v) for k,v in base.measurement_evidence.items()}
    values=base.model_dump()
    for key in FIELDS:
        if key in anchors:
            values[key]=anchors[key]
            evidence[key]=dict(source=calibration.source,confidence=1.0,confidence_kind="direct input",
                               anchor="size_marking" if getattr(calibration,key) is None else "entered_mm")
        elif scales and key in pixels:
            values[key]=round(float(np.median(scales)*pixels[key]),2)
            evidence[key]=dict(source="image_estimated",confidence=.65,confidence_kind="heuristic",
                               mm_per_pixel=float(np.median(scales)))
        else:
            previous=evidence.get(key,{})
            observed=previous.get("source") in ("projected_lens_masks","estimated_from_side")
            evidence[key]=dict(source="image_estimated" if observed else "template_assumed",
                               confidence=.25 if observed else 0.,confidence_kind="heuristic",
                               absolute_scale_verified=False)
    for key in ("rim_thickness","temple_curve_angle","ear_bend_delta","nose_pad_height","nose_pad_angle","nose_pad_distance"):
        if values.get(key) is not None:
            evidence[key]=dict(source="template_assumed",confidence=0.,confidence_kind="heuristic")
    for key in ("material","rim_thickness"):
        if getattr(calibration,key) is not None:
            values[key]=getattr(calibration,key)
            evidence[key]=dict(source=calibration.source,confidence=1.0,confidence_kind="direct input")
    return Measurements(**(values|{"measurement_evidence":evidence}))


def front_pixel_spans(mask,components,image=None):
    """Use bilateral apertures only when their projected size and alignment agree."""
    if mask is None or not np.any(mask):
        return {}
    boxes=[]
    for key in ("left_lens","right_lens"):
        component=(components or {}).get(key)
        if component is None or not np.any(component):
            return {}
        boxes.append(cv2.boundingRect(component))
    (x,y,w,h),(xx,yy,ww,hh)=sorted(boxes)
    if (min(w,ww)/max(w,ww)<.92 or min(h,hh)/max(h,hh)<.92
            or abs(y+h/2-yy-hh/2)>max(h,hh)*.10 or xx<=x+w):
        return {}
    spans=dict(lens_width=(w+ww)/2,lens_height=(h+hh)/2,bridge_width=xx-x-w)
    fx,_,fw,_=cv2.boundingRect(mask)
    if fx < x-.01*w and fx+fw > xx+ww+.01*w:
        spans["frame_width"]=fw
        if image is not None:
            from backend.geometry_fitting.observations import studio_foreground
            foreground=studio_foreground(image)
            if foreground is not None:
                bx,_,bw,_=cv2.boundingRect(foreground)
                if fx-.05*fw<=bx<=fx and fx+fw<=bx+bw<=fx+1.05*fw:
                    spans["frame_width"]=bw
    return spans


def require_confirmation(measurements):
    missing=[k for k in FIELDS if measurements.measurement_evidence.get(k,{}).get("source")
             not in ("physically_measured","merchant_provided")]
    if missing:
        raise ValueError("Merchant measurement confirmation required for "+", ".join(missing))


def fuse_front_spans(observations,calibration):
    """Express all eligible frontal measurements in the first anchor's pixel units."""
    if not observations:
        return {}
    if calibration.marker_mm or calibration.marker_pixels:
        # Pixel markers are local to their photographed plane and camera distance.
        return observations[0]
    calibrated=calibration.anchors()
    anchor=next((k for k in ("frame_width","lens_width") if k in calibrated),None)
    if anchor is None:
        return {}
    usable=[obs for obs in observations if obs.get(anchor,0)>0]
    if not usable:
        return {}
    reference=usable[0][anchor]
    result={anchor:reference}
    for key in ("frame_width","lens_width","lens_height","bridge_width"):
        ratios=np.array([obs[key]/obs[anchor] for obs in usable if key in obs])
        if not len(ratios):
            continue
        median=np.median(ratios)
        good=ratios[abs(ratios-median)<=.06*median]
        if len(good)*2<=len(ratios):
            continue
        result[key]=float(reference*np.mean(good))
    return result
