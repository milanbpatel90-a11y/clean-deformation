"""FastAPI routes for virtual try-on (VTO) endpoints."""

from typing import Optional
import base64
import io
import numpy as np
from PIL import Image
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field

from backend.vto import FaceDetector, FrameScaler, TemporalSmoother


router = APIRouter(prefix="/api/vto", tags=["vto"])

# Global instances (consider using dependency injection for production)
face_detector = FaceDetector(
    max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
)


class FaceDetectionResponse(BaseModel):
    """Response from face detection endpoint."""

    face_detected: bool
    ipd_pixels: Optional[float] = None
    face_width_pixels: Optional[float] = None
    mm_per_pixel: Optional[float] = None
    landmarks_count: Optional[int] = None
    image_width: int
    image_height: int


class CalibrationRequest(BaseModel):
    """Request for VTO calibration."""

    ipd_pixels: float = Field(gt=0, description="Interpupillary distance in pixels")
    image_width: int = Field(gt=0, description="Image width in pixels")
    image_height: int = Field(gt=0, description="Image height in pixels")
    frame_width_mm: float = Field(gt=0, description="Physical frame width in millimeters")
    face_landmarks: Optional[list[tuple[float, float, float]]] = Field(
        None, description="Face mesh landmarks (optional, for positioning)"
    )


class CalibrationResponse(BaseModel):
    """Response from calibration endpoint."""

    scale_factor: float
    mm_per_pixel: float
    frame_width_pixels: float
    transform_matrix: Optional[list[list[float]]] = None
    calibration_method: str


async def _read_image_from_upload(upload: UploadFile) -> np.ndarray:
    """Read and decode image from file upload."""
    contents = await upload.read()
    image = Image.open(io.BytesIO(contents))

    # Convert to RGB if necessary
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Convert to numpy array
    return np.array(image)


@router.post("/detect-face", response_model=FaceDetectionResponse)
async def detect_face(image: UploadFile = File(..., description="Image for face detection")):
    """
    Detect face in image and measure interpupillary distance.

    Returns face mesh landmarks and IPD for scale calibration.
    """
    try:
        # Read and decode image
        image_array = await _read_image_from_upload(image)
        height, width = image_array.shape[:2]

        # Detect face
        face_mesh = face_detector.detect_face(image_array)

        if face_mesh is None:
            return FaceDetectionResponse(
                face_detected=False, image_width=width, image_height=height
            )

        # Measure IPD and face width
        ipd_pixels = face_detector.measure_interpupillary_distance(face_mesh, width)
        face_width_pixels = face_detector.measure_face_width(face_mesh, width)
        mm_per_pixel = face_detector.compute_mm_per_pixel(ipd_pixels)

        return FaceDetectionResponse(
            face_detected=True,
            ipd_pixels=ipd_pixels,
            face_width_pixels=face_width_pixels,
            mm_per_pixel=mm_per_pixel,
            landmarks_count=len(face_mesh.landmark),
            image_width=width,
            image_height=height,
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face detection failed: {str(e)}")


@router.post("/calibrate", response_model=CalibrationResponse)
async def calibrate_frame(request: CalibrationRequest):
    """
    Compute scale factor and transform matrix for VTO rendering.

    Uses interpupillary distance to calibrate physical scale.
    """
    try:
        # Compute mm per pixel from IPD
        mm_per_pixel = face_detector.AVERAGE_IPD_MM / request.ipd_pixels

        # Compute desired frame width in pixels
        frame_width_pixels = request.frame_width_mm / mm_per_pixel

        # Compute scale factor
        # For now, use a simple scale based on face width
        # A more sophisticated implementation would use actual face mesh
        scaler = FrameScaler()

        # If landmarks provided, compute actual scale
        if request.face_landmarks and len(request.face_landmarks) > 0:
            # This would require reconstructing face mesh from landmarks
            # For now, use simplified scaling
            scale_factor = frame_width_pixels / (request.image_width * 0.6)
        else:
            # Fallback: estimate scale from IPD
            scale_factor = frame_width_pixels / (request.ipd_pixels * 2.5)

        return CalibrationResponse(
            scale_factor=scale_factor,
            mm_per_pixel=mm_per_pixel,
            frame_width_pixels=frame_width_pixels,
            transform_matrix=None,  # Computed on client side for now
            calibration_method="ipd_calibrated",
        )

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Calibration failed: {str(e)}"
        )


@router.get("/health")
def vto_health():
    """Check VTO service health."""
    return {
        "status": "ok",
        "face_detector": "mediapipe_face_mesh",
        "min_detection_confidence": 0.5,
        "average_ipd_mm": face_detector.AVERAGE_IPD_MM,
    }
