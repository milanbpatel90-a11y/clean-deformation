"""Tests for VTO face detection and measurement."""

import numpy as np
import pytest
from PIL import Image
from unittest.mock import Mock, MagicMock

from backend.vto.face_detector import FaceDetector


@pytest.fixture
def face_detector():
    """Create a face detector instance."""
    return FaceDetector(max_num_faces=1, min_detection_confidence=0.5)


@pytest.fixture
def mock_face_mesh():
    """Create a mock face mesh with realistic landmarks."""
    # Create list of mock landmarks (MediaPipe Face Landmarker returns a list)
    landmarks = []
    for i in range(478):  # MediaPipe Face Mesh has 478 landmarks
        landmark = Mock()
        # Position landmarks in normalized space [0, 1]
        if i == FaceDetector.LEFT_PUPIL:  # Left pupil
            landmark.x = 0.35
            landmark.y = 0.45
            landmark.z = 0.0
        elif i == FaceDetector.RIGHT_PUPIL:  # Right pupil
            landmark.x = 0.65
            landmark.y = 0.45
            landmark.z = 0.0
        elif i == FaceDetector.LEFT_FACE:  # Left face
            landmark.x = 0.15
            landmark.y = 0.5
            landmark.z = 0.0
        elif i == FaceDetector.RIGHT_FACE:  # Right face
            landmark.x = 0.85
            landmark.y = 0.5
            landmark.z = 0.0
        else:
            landmark.x = 0.5
            landmark.y = 0.5
            landmark.z = 0.0
        landmarks.append(landmark)

    return landmarks


@pytest.fixture
def test_image():
    """Create a test image with face-like dimensions."""
    # Create a simple RGB image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    return image


def test_face_detector_initialization(face_detector):
    """Test that face detector initializes correctly."""
    assert face_detector is not None
    # face_landmarker may be None if model not available (OK for unit tests)
    assert face_detector.AVERAGE_IPD_MM == 63.0
    assert face_detector.AVERAGE_FACE_WIDTH_MM == 140.0


def test_ipd_measurement(face_detector, mock_face_mesh):
    """Test interpupillary distance measurement accuracy."""
    image_width = 640

    # With mock landmarks: left pupil at 0.35, right pupil at 0.65
    # Expected IPD = 0.3 * 640 = 192 pixels
    ipd = face_detector.measure_interpupillary_distance(mock_face_mesh, image_width)

    # IPD should be approximately 192 pixels
    assert 190 <= ipd <= 194, f"Expected IPD ~192 pixels, got {ipd}"

    # Verify mm per pixel conversion
    mm_per_pixel = face_detector.compute_mm_per_pixel(ipd)
    assert 0.3 <= mm_per_pixel <= 0.35, f"Expected ~0.328 mm/pixel, got {mm_per_pixel}"


def test_face_width_measurement(face_detector, mock_face_mesh):
    """Test face width estimation accuracy."""
    image_width = 640

    # With mock landmarks: left face at 0.15, right face at 0.85
    # Base distance = 0.7 * 640 = 448 pixels
    # With 1.15x adjustment = 515.2 pixels
    face_width = face_detector.measure_face_width(mock_face_mesh, image_width)

    # Face width should be approximately 515 pixels
    assert 510 <= face_width <= 520, f"Expected face width ~515 pixels, got {face_width}"


def test_no_face_detection(face_detector, test_image):
    """Test handling of images with no faces."""
    # Create a plain image with no face features
    plain_image = np.ones((480, 640, 3), dtype=np.uint8) * 128

    # Detect face (should return None for plain image)
    # Note: MediaPipe might still detect false positives, so we just ensure it doesn't crash
    result = face_detector.detect_face(plain_image)

    # Should either return None or a valid face mesh
    assert result is None or isinstance(result, list)


def test_mm_per_pixel_calculation(face_detector):
    """Test scale calibration accuracy."""
    # Realistic IPD measurements
    ipd_values = [100, 150, 200, 250]  # pixels
    expected_mm_per_pixel = [0.63, 0.42, 0.315, 0.252]  # 63mm / ipd_pixels

    for ipd, expected in zip(ipd_values, expected_mm_per_pixel):
        mm_per_pixel = face_detector.compute_mm_per_pixel(ipd)
        assert abs(mm_per_pixel - expected) < 0.01, (
            f"IPD {ipd}px: expected {expected} mm/pixel, got {mm_per_pixel}"
        )


def test_invalid_ipd_error(face_detector):
    """Test that invalid IPD raises error."""
    with pytest.raises(ValueError, match="Invalid IPD"):
        face_detector.compute_mm_per_pixel(0)

    with pytest.raises(ValueError, match="Invalid IPD"):
        face_detector.compute_mm_per_pixel(-10)


def test_face_detector_cleanup(face_detector):
    """Test that face detector resources are released."""
    face_detector.close()
    # After closing, the face_mesh should be closed
    # We just ensure the close method doesn't crash
    assert True


def test_realistic_ipd_range(face_detector, mock_face_mesh):
    """Test that measured IPD falls within realistic human range."""
    image_width = 640
    ipd = face_detector.measure_interpupillary_distance(mock_face_mesh, image_width)

    # Convert to millimeters
    mm_per_pixel = face_detector.compute_mm_per_pixel(ipd)
    ipd_mm = ipd * mm_per_pixel

    # Human IPD typically ranges from 50-75mm
    # Our calculation should yield close to 63mm (average)
    assert 50 <= ipd_mm <= 75, f"IPD {ipd_mm}mm outside realistic range [50, 75]mm"
