"""Data models for the video-to-reference extraction feature."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ViewLabel(str, Enum):
    """Viewing angle buckets. See the "View classification" section of the
    package README: this is a heuristic classifier layered on segmentation
    geometry, not a calibrated pose estimator."""

    FRONT = "front"
    FRONT_LEFT_45 = "front_left_45"
    FRONT_RIGHT_45 = "front_right_45"
    SIDE_LEFT = "side_left"
    SIDE_RIGHT = "side_right"
    TOP = "top"
    UNKNOWN = "unknown"


class CalibrationStatus(str, Enum):
    """How trustworthy a measurement's millimetre value is.

    - calibrated: derived using a merchant-supplied known physical dimension
      (or, in the future, a detected reference marker).
    - estimated: derived from the existing single/multi-image measurement
      heuristics, which assume a typical product-photo framing. Treat as
      approximate, not metrology-grade.
    - pixel: no mm scale could be established at all; the value is in pixels
      and MUST NOT be interpreted as millimetres by any downstream consumer.
    """

    CALIBRATED = "calibrated"
    ESTIMATED = "estimated"
    PIXEL = "pixel"


class JobStatus(str, Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    GENERATING = "generating"
    COMPLETE = "complete"
    FAILED = "failed"


class VideoMetadata(BaseModel):
    """Probed properties of an uploaded video."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec_fourcc: str | None = None


class QualityMetrics(BaseModel):
    """Per-frame quality signals, all resolution-normalized."""

    sharpness_score: float
    is_blurry: bool
    dark_fraction: float
    bright_fraction: float
    exposure_ok: bool
    glare_fraction: float
    glare_ok: bool
    overall_quality: float = Field(description="0-100 composite quality score")
    reasons: list[str] = Field(default_factory=list)


class DetectionResult(BaseModel):
    """Glasses detection/segmentation summary for one frame."""

    detected: bool
    confidence: float = 0.0
    bbox: tuple[int, int, int, int] | None = None  # x, y, w, h in pixels
    area_fraction: float = 0.0
    class_confidences: dict[str, float] = Field(default_factory=dict)
    missing_components: list[str] = Field(default_factory=list)
    model_type: str = "unknown"


class FrameCandidate(BaseModel):
    """A sampled video frame considered for selection."""

    frame_index: int
    timestamp_sec: float
    view: ViewLabel = ViewLabel.UNKNOWN
    view_confidence: float = 0.0
    quality: QualityMetrics
    detection: DetectionResult
    phash: str | None = None
    composite_score: float = 0.0
    rejected: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)


class SelectedFrame(BaseModel):
    """A frame chosen as a reference image, with its saved asset paths."""

    frame_index: int
    timestamp_sec: float
    view: ViewLabel
    view_confidence: float
    composite_score: float
    image_path: str
    overlay_path: str | None = None
    cutout_path: str | None = None
    mask_paths: dict[str, str] = Field(default_factory=dict)
    detection: DetectionResult
    manually_replaced: bool = False
    approved: bool = False


class MeasurementValue(BaseModel):
    """One measured quantity with full provenance."""

    name: str
    value: float
    unit: str
    confidence: float
    source_view: str
    calibration_status: CalibrationStatus


class MeasurementsBundle(BaseModel):
    """Fused measurements ready (or not) for the deformation pipeline."""

    fused: dict[str, Any] | None = None
    per_measurement: list[MeasurementValue] = Field(default_factory=list)
    calibration_status: CalibrationStatus
    calibration_reference_mm: float | None = None
    warnings: list[str] = Field(default_factory=list)
    sufficient_for_deformation: bool = False


class ExtractionReport(BaseModel):
    review_images: list[str] = Field(default_factory=list)
    rejection_counts: dict[str, int] = Field(default_factory=dict)
    """Top-level report.json written for one job."""

    job_id: str
    video_metadata: VideoMetadata
    candidates_sampled: int
    candidates_rejected: int
    selected_views: list[str]
    missing_views: list[str]
    warnings: list[str] = Field(default_factory=list)
    measurement_warnings: list[str] = Field(default_factory=list)
    calibration_status: CalibrationStatus


class CalibrationInput(BaseModel):
    """Optional merchant-supplied calibration for absolute measurements."""

    known_frame_width_mm: float | None = Field(
        default=None, ge=100.0, le=180.0,
        description="Merchant-supplied true total frame width in millimetres.",
    )
    lens_width: float | None = Field(default=None, gt=0, description="Lens width in mm")
    lens_height: float | None = Field(default=None, gt=0, description="Lens height in mm")
    bridge_width: float | None = Field(default=None, gt=0, description="Bridge width in mm")
    temple_length: float | None = Field(default=None, gt=0, description="Temple length in mm")
    rim_thickness: float | None = Field(default=None, gt=0, le=12, description="Rim thickness in mm")
    material: str | None = Field(default=None, description="Frame material: metal, acetate, plastic, titanium, mixed")
    size_marking: str | None = Field(default=None, description="Size marking like 50-18-145")
    marker_mm: float | None = Field(default=None, gt=0, description="Reference marker size in mm")
    marker_pixels: float | None = Field(default=None, gt=0, description="Reference marker size in pixels")
    marker_coplanar: bool = Field(default=False, description="Whether marker is coplanar with frame")
    
    def to_calibration(self):
        """Convert CalibrationInput to backend.measurement.calibration.Calibration."""
        from backend.measurement.calibration import Calibration
        
        cal_dict = {
            "frame_width": self.known_frame_width_mm,
            "lens_width": self.lens_width,
            "lens_height": self.lens_height,
            "bridge_width": self.bridge_width,
            "temple_length": self.temple_length,
            "rim_thickness": self.rim_thickness,
            "material": self.material,
            "size_marking": self.size_marking,
            "marker_mm": self.marker_mm,
            "marker_pixels": self.marker_pixels,
            "source": "merchant_provided",
        }
        # Remove None values
        cal_dict = {k: v for k, v in cal_dict.items() if v is not None}
        
        # Only include marker_coplanar if marker data is present
        if self.marker_mm is not None or self.marker_pixels is not None:
            cal_dict["marker_coplanar"] = self.marker_coplanar
        
        # Return None if no actual calibration data was provided
        if len(cal_dict) == 1 and "source" in cal_dict:
            return None
            
        return Calibration(**cal_dict) if cal_dict else None
