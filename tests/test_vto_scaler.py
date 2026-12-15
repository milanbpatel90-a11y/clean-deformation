"""Tests for VTO frame scaling and positioning."""

import numpy as np
import pytest
from unittest.mock import Mock, MagicMock

from backend.vto.frame_scaler import FrameScaler


@pytest.fixture
def frame_scaler():
    """Create a frame scaler instance."""
    return FrameScaler()


@pytest.fixture
def mock_face_mesh():
    """Create a mock face mesh with realistic landmarks."""
    landmarks = []
    for i in range(478):
        landmark = Mock()
        # Set up key landmarks
        if i == FrameScaler.NOSE_BRIDGE:  # Nose bridge
            landmark.x = 0.5
            landmark.y = 0.4
            landmark.z = 0.0
        elif i == FrameScaler.NOSE_TIP:  # Nose tip
            landmark.x = 0.5
            landmark.y = 0.55
            landmark.z = -0.05  # Forward from face
        elif i == FrameScaler.LEFT_TEMPLE_START:  # Left temple
            landmark.x = 0.25
            landmark.y = 0.45
            landmark.z = 0.0
        elif i == FrameScaler.RIGHT_TEMPLE_START:  # Right temple
            landmark.x = 0.75
            landmark.y = 0.45
            landmark.z = 0.0
        else:
            landmark.x = 0.5
            landmark.y = 0.5
            landmark.z = 0.0
        landmarks.append(landmark)

    return landmarks


def test_frame_scaler_initialization(frame_scaler):
    """Test that frame scaler initializes correctly."""
    assert frame_scaler is not None


def test_scale_preserves_frame_width(frame_scaler, mock_face_mesh):
    """Test that scaling preserves physical frame width."""
    # Test parameters
    frame_width_mm = 140.0
    ipd_pixels = 200.0
    image_width_pixels = 640
    average_ipd_mm = 63.0

    # Compute scale factor
    scale = frame_scaler.scale_frame_to_face(
        mock_face_mesh, frame_width_mm, ipd_pixels, image_width_pixels, average_ipd_mm
    )

    # Scale should be positive and reasonable (0.1 to 2.0)
    assert 0.1 <= scale <= 2.0, f"Scale {scale} outside reasonable range"

    # Verify that the scale correctly maps frame width
    mm_per_pixel = average_ipd_mm / ipd_pixels  # 0.315 mm/pixel
    frame_width_pixels = frame_width_mm / mm_per_pixel  # 444.4 pixels

    # Face width from landmarks: (0.75 - 0.25) * 640 = 320 pixels
    face_width_pixels = 0.5 * image_width_pixels

    expected_scale = frame_width_pixels / face_width_pixels
    assert abs(scale - expected_scale) < 0.01, (
        f"Expected scale {expected_scale}, got {scale}"
    )


def test_multiple_frame_widths_different_scales(frame_scaler, mock_face_mesh):
    """Test that different frame widths produce different scales on same face."""
    ipd_pixels = 200.0
    image_width_pixels = 640
    average_ipd_mm = 63.0

    # Test multiple frame widths
    frame_widths = [130.0, 140.0, 150.0, 160.0]  # mm
    scales = []

    for frame_width in frame_widths:
        scale = frame_scaler.scale_frame_to_face(
            mock_face_mesh, frame_width, ipd_pixels, image_width_pixels, average_ipd_mm
        )
        scales.append(scale)

    # Scales should be strictly increasing
    for i in range(len(scales) - 1):
        assert scales[i] < scales[i + 1], (
            f"Frame width {frame_widths[i]}mm should have smaller scale than "
            f"{frame_widths[i + 1]}mm, but got {scales[i]} >= {scales[i + 1]}"
        )

    # Verify proportional scaling
    # 150mm frame should be ~1.15x scale of 130mm frame
    ratio = scales[2] / scales[0]  # 150mm / 130mm = 1.154
    expected_ratio = frame_widths[2] / frame_widths[0]
    assert abs(ratio - expected_ratio) < 0.01, (
        f"Scale ratio {ratio} doesn't match frame width ratio {expected_ratio}"
    )


def test_transform_matrix_dimensions(frame_scaler, mock_face_mesh):
    """Test that transform matrix has correct dimensions and properties."""
    scale = 1.0
    image_width = 640
    image_height = 480

    transform = frame_scaler.compute_transform_matrix(
        mock_face_mesh, scale, image_width, image_height
    )

    # Should be 4x4 matrix
    assert transform.shape == (4, 4), f"Expected 4x4 matrix, got {transform.shape}"

    # Last row should be [0, 0, 0, 1] for homogeneous coordinates
    expected_last_row = np.array([0, 0, 0, 1])
    assert np.allclose(transform[3, :], expected_last_row), (
        f"Last row should be [0,0,0,1], got {transform[3, :]}"
    )

    # Transformation should be valid (non-zero determinant)
    det = np.linalg.det(transform)
    assert abs(det) > 0.01, f"Transform has near-zero determinant {det}"


def test_transform_positions_at_nose_bridge(frame_scaler, mock_face_mesh):
    """Test that transform positions frame at nose bridge."""
    scale = 1.0
    image_width = 640
    image_height = 480

    transform = frame_scaler.compute_transform_matrix(
        mock_face_mesh, scale, image_width, image_height
    )

    # Extract translation component
    translation = transform[:3, 3]

    # Nose bridge is at (0.5, 0.4) in normalized coordinates
    expected_x = 0.5 * image_width  # 320
    expected_y = 0.4 * image_height  # 192

    assert abs(translation[0] - expected_x) < 1.0, (
        f"X translation {translation[0]} doesn't match nose bridge {expected_x}"
    )
    assert abs(translation[1] - expected_y) < 1.0, (
        f"Y translation {translation[1]} doesn't match nose bridge {expected_y}"
    )


def test_transform_incorporates_scale(frame_scaler, mock_face_mesh):
    """Test that transform matrix incorporates scale factor."""
    image_width = 640
    image_height = 480

    # Test with different scales
    scales = [0.5, 1.0, 1.5, 2.0]
    for scale in scales:
        transform = frame_scaler.compute_transform_matrix(
            mock_face_mesh, scale, image_width, image_height
        )

        # Extract scale from transformation matrix
        # Scale is embedded in the rotation-scale portion
        scale_x = np.linalg.norm(transform[:3, 0])
        scale_y = np.linalg.norm(transform[:3, 1])
        scale_z = np.linalg.norm(transform[:3, 2])

        # All scales should be approximately equal to the input scale
        assert abs(scale_x - scale) < 0.1, f"X scale {scale_x} != {scale}"
        assert abs(scale_y - scale) < 0.1, f"Y scale {scale_y} != {scale}"
        assert abs(scale_z - scale) < 0.1, f"Z scale {scale_z} != {scale}"


def test_anchor_positions_extraction(frame_scaler, mock_face_mesh):
    """Test extraction of VTO anchor positions."""
    image_width = 640
    image_height = 480

    anchors = frame_scaler.compute_anchor_positions(
        mock_face_mesh, image_width, image_height
    )

    # Should have key anchor points
    required_anchors = ["nose_bridge", "left_temple", "right_temple", "nose_tip"]
    for anchor_name in required_anchors:
        assert anchor_name in anchors, f"Missing anchor: {anchor_name}"

        # Each anchor should be (x, y, z) tuple
        anchor = anchors[anchor_name]
        assert len(anchor) == 3, f"Anchor {anchor_name} should have 3 coordinates"

        # Verify anchor positions are within image bounds
        x, y, z = anchor
        assert 0 <= x <= image_width, f"Anchor {anchor_name} x={x} outside image"
        assert 0 <= y <= image_height, f"Anchor {anchor_name} y={y} outside image"


def test_scale_factor_validation(frame_scaler, mock_face_mesh):
    """Test that scale factors are validated and reasonable."""
    image_width_pixels = 640

    # Test with realistic IPD range
    ipd_values = [150, 200, 250]  # pixels
    frame_widths = [130, 140, 150]  # mm

    for ipd in ipd_values:
        for frame_width in frame_widths:
            scale = frame_scaler.scale_frame_to_face(
                mock_face_mesh, frame_width, ipd, image_width_pixels
            )

            # Scale should be positive and within reasonable bounds
            assert scale > 0, f"Scale must be positive, got {scale}"
            assert 0.1 <= scale <= 3.0, (
                f"Scale {scale} outside reasonable range for "
                f"IPD={ipd}px, frame_width={frame_width}mm"
            )


def test_zero_face_width_handling(frame_scaler):
    """Test graceful handling of zero face width."""
    # Create face mesh with zero width (degenerate case)
    landmarks = []
    for i in range(478):
        landmark = Mock()
        # Both temples at same position
        landmark.x = 0.5
        landmark.y = 0.5
        landmark.z = 0.0
        landmarks.append(landmark)

    scale = frame_scaler.scale_frame_to_face(
        landmarks, 140.0, 200.0, 640, 63.0
    )

    # Should return 1.0 as fallback
    assert scale == 1.0, f"Expected fallback scale 1.0, got {scale}"
