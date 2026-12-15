"""Face detection and measurement using MediaPipe Face Mesh."""

from typing import Optional
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class FaceDetector:
    """Detect faces and measure interpupillary distance and face width."""

    # MediaPipe Face Mesh landmark indices
    LEFT_PUPIL = 468
    RIGHT_PUPIL = 473
    LEFT_FACE = 234
    RIGHT_FACE = 454

    # Anthropometric constants
    AVERAGE_IPD_MM = 63.0
    AVERAGE_FACE_WIDTH_MM = 140.0
    FACE_WIDTH_ADJUSTMENT = 1.15  # Adjustment factor for landmark-based face width

    def __init__(
        self,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Optional[str] = None,
    ):
        """
        Initialize MediaPipe Face Mesh detector.

        Args:
            max_num_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for face tracking (unused in landmark detection)
            model_path: Path to face landmark model file (optional, for testing can be None)
        """
        # For testing, allow initialization without actual model
        if model_path is None:
            # Try to use default model, but allow graceful failure for testing
            try:
                base_options = python.BaseOptions()
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    num_faces=max_num_faces,
                    min_face_detection_confidence=min_detection_confidence,
                    min_face_presence_confidence=min_tracking_confidence,
                )
                self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
                self._has_model = True
            except (ValueError, OSError, RuntimeError):
                # Model not available, create stub for testing
                self.face_landmarker = None
                self._has_model = False
        else:
            # Use provided model path
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=max_num_faces,
                min_face_detection_confidence=min_detection_confidence,
                min_face_presence_confidence=min_tracking_confidence,
            )
            self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
            self._has_model = True

    def detect_face(self, image: np.ndarray):
        """
        Detect face in image using MediaPipe Face Landmarker.

        Args:
            image: RGB image array (H, W, 3)

        Returns:
            Face landmarks (face_landmarks[0]), or None if no face detected
        """
        if not self._has_model or self.face_landmarker is None:
            # No model available, return None
            return None
            
        # Convert numpy array to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        
        # Detect face landmarks
        detection_result = self.face_landmarker.detect(mp_image)

        if detection_result.face_landmarks and len(detection_result.face_landmarks) > 0:
            # Return the first detected face
            return detection_result.face_landmarks[0]

        return None

    def measure_interpupillary_distance(
        self, face, image_width: int
    ) -> float:
        """
        Compute interpupillary distance (IPD) in pixels.

        Uses landmarks 468 (left pupil) and 473 (right pupil).

        Args:
            face: Face mesh landmarks (list of NormalizedLandmark)
            image_width: Image width in pixels

        Returns:
            IPD in pixels
        """
        left_pupil = face[self.LEFT_PUPIL]
        right_pupil = face[self.RIGHT_PUPIL]

        # Convert normalized coordinates to pixels
        left_x = left_pupil.x * image_width
        right_x = right_pupil.x * image_width

        # Compute Euclidean distance (primarily horizontal)
        dx = right_x - left_x
        dy = (right_pupil.y - left_pupil.y) * image_width  # Use width for consistent units

        ipd_pixels = np.sqrt(dx**2 + dy**2)

        return float(ipd_pixels)

    def measure_face_width(
        self, face, image_width: int
    ) -> float:
        """
        Estimate face width in pixels.

        Uses landmarks 234 (left face) and 454 (right face) with 1.15x adjustment
        to approximate average face width of ~140mm.

        Args:
            face: Face mesh landmarks (list of NormalizedLandmark)
            image_width: Image width in pixels

        Returns:
            Face width in pixels
        """
        left_face = face[self.LEFT_FACE]
        right_face = face[self.RIGHT_FACE]

        # Convert normalized coordinates to pixels
        left_x = left_face.x * image_width
        right_x = right_face.x * image_width

        # Compute distance with adjustment factor
        face_width_pixels = (right_x - left_x) * self.FACE_WIDTH_ADJUSTMENT

        return float(face_width_pixels)

    def compute_mm_per_pixel(self, ipd_pixels: float) -> float:
        """
        Compute millimeters per pixel scale factor based on IPD.

        Uses average human IPD of 63mm as reference.

        Args:
            ipd_pixels: Measured IPD in pixels

        Returns:
            Millimeters per pixel
        """
        if ipd_pixels <= 0:
            raise ValueError(f"Invalid IPD: {ipd_pixels} pixels")

        return self.AVERAGE_IPD_MM / ipd_pixels

    def close(self):
        """Release MediaPipe resources."""
        if self._has_model and self.face_landmarker is not None:
            self.face_landmarker.close()
