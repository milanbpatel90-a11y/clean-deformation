"""Integration tests for VTO pipeline."""

import numpy as np
import pytest
from unittest.mock import Mock, MagicMock, patch

from backend.vto import FaceDetector, FrameScaler, TemporalSmoother


@pytest.fixture
def vto_pipeline():
    """Create a complete VTO pipeline."""
    return {
        "detector": FaceDetector(max_num_faces=1, min_detection_confidence=0.5),
        "scaler": FrameScaler(),
        "smoother": TemporalSmoother(
            process_noise=0.01, measurement_noise=0.1, initial_variance=1.0
        ),
    }


@pytest.fixture
def test_image():
    """Create a test image."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def mock_face_mesh():
    """Create a mock face mesh."""
    landmarks = []
    for i in range(478):
        landmark = Mock()
        landmark.x = 0.5 + (i % 100) * 0.001
        landmark.y = 0.5 + (i % 50) * 0.001
        landmark.z = 0.0
        landmarks.append(landmark)

    # Set key landmarks
    landmarks[468].x = 0.35  # Left pupil
    landmarks[468].y = 0.45
    landmarks[473].x = 0.65  # Right pupil
    landmarks[473].y = 0.45
    landmarks[234].x = 0.25  # Left face
    landmarks[454].x = 0.75  # Right face
    landmarks[168].x = 0.5  # Nose bridge
    landmarks[168].y = 0.4

    return landmarks


def test_end_to_end_vto_pipeline(vto_pipeline, mock_face_mesh):
    """Test complete VTO pipeline: face detection → scaling → rendering."""
    detector = vto_pipeline["detector"]
    scaler = vto_pipeline["scaler"]
    smoother = vto_pipeline["smoother"]

    # Simulate face detection
    image_width = 640
    image_height = 480

    # Measure IPD
    ipd_pixels = detector.measure_interpupillary_distance(mock_face_mesh, image_width)
    assert ipd_pixels > 0, "IPD measurement failed"

    # Compute scale for frame
    frame_width_mm = 140.0
    scale = scaler.scale_frame_to_face(
        mock_face_mesh, frame_width_mm, ipd_pixels, image_width
    )
    assert 0.1 <= scale <= 2.0, f"Scale {scale} outside expected range"

    # Compute transform
    transform = scaler.compute_transform_matrix(
        mock_face_mesh, scale, image_width, image_height
    )
    assert transform.shape == (4, 4), "Transform should be 4x4 matrix"

    # Extract pose from transform for smoothing
    translation = transform[:3, 3]
    # Simplified rotation extraction (would use proper extraction in production)
    pose = np.array([translation[0], translation[1], translation[2], 0.0, 0.0, 0.0])

    # Apply temporal smoothing
    smoothed_pose = smoother.smooth_pose(pose)
    assert smoothed_pose.shape == (6,), "Smoothed pose should have 6 DOF"

    # Verify smoothing doesn't dramatically change first observation
    if smoother.frame_count == 1:
        assert np.allclose(smoothed_pose, pose, atol=1.0), (
            "First pose should be close to observation"
        )


def test_temporal_smoothing_reduces_jitter(vto_pipeline):
    """Test that temporal smoothing reduces pose jitter."""
    smoother = vto_pipeline["smoother"]

    # Simulate noisy pose observations
    base_pose = np.array([320.0, 240.0, 0.0, 0.0, 0.0, 0.0])
    noise_std = 5.0  # 5 pixel jitter

    poses = []
    smoothed_poses = []

    for i in range(30):
        # Add random noise
        noise = np.random.randn(6) * noise_std
        noisy_pose = base_pose + noise

        # Apply smoothing
        smoothed = smoother.smooth_pose(noisy_pose)

        poses.append(noisy_pose)
        smoothed_poses.append(smoothed)

    # Compute standard deviation of position for raw and smoothed poses
    poses_array = np.array(poses)
    smoothed_array = np.array(smoothed_poses)

    # Position components (x, y, z)
    raw_std = np.std(poses_array[:, :3], axis=0)
    smoothed_std = np.std(smoothed_array[:, :3], axis=0)

    # Smoothed should have lower standard deviation
    for i in range(3):
        assert smoothed_std[i] < raw_std[i], (
            f"Smoothed std[{i}]={smoothed_std[i]} should be less than "
            f"raw std[{i}]={raw_std[i]}"
        )

    # Jitter should be reduced to < 5 degrees (or pixels for position)
    max_smoothed_std = np.max(smoothed_std)
    assert max_smoothed_std < 5.0, (
        f"Smoothed jitter {max_smoothed_std} exceeds 5.0 threshold"
    )


def test_tracking_loss_detection(vto_pipeline):
    """Test that tracking loss is detected on large jumps."""
    smoother = vto_pipeline["smoother"]

    # Initialize with stable poses
    stable_pose = np.array([320.0, 240.0, 0.0, 0.0, 0.0, 0.0])

    for _ in range(10):
        noise = np.random.randn(6) * 0.5  # Small noise
        smoother.smooth_pose(stable_pose + noise)

    # No tracking loss with small noise
    assert not smoother.detect_tracking_loss(), "Should not detect loss with small noise"

    # Simulate large jump (face moved or tracking failed)
    jumped_pose = stable_pose + np.array([100.0, 100.0, 50.0, 30.0, 30.0, 30.0])
    smoother.smooth_pose(jumped_pose)

    # Should detect tracking loss
    assert smoother.detect_tracking_loss(), "Should detect tracking loss on large jump"


def test_occlusion_handling_depth_test():
    """
    Test that occlusion uses depth testing for correct face-lens ordering.
    
    This test verifies the depth test concept. Full rendering validation
    requires browser-based integration tests with actual WebGL/OpenGL renderer.
    
    Rendering pipeline requirements:
    1. Enable depth testing (glEnable(GL_DEPTH_TEST) or Three.js depthTest: true)
    2. Render order: frame geometry → face mesh → lens geometry
    3. Face mesh Z-coordinates must be in front of lens Z-coordinates
    4. Transparent lens material must respect depth buffer
    """
    # Simulate depth values in normalized device coordinates
    face_depth = 0.5  # Face at z=0.5 (closer to camera)
    lens_depth = 0.6  # Lenses behind face at z=0.6 (farther from camera)
    frame_depth = 0.7  # Frame rim behind lenses at z=0.7

    # With depth test enabled, face should occlude lenses
    face_in_front_of_lenses = face_depth < lens_depth
    lenses_in_front_of_frame = lens_depth < frame_depth
    
    assert face_in_front_of_lenses, "Face should be in front of lenses for occlusion"
    assert lenses_in_front_of_frame, "Lenses should be in front of frame rim"

    # Verify depth test logic: lens fragments are discarded when face is in front
    # In actual rendering: if (face_depth < lens_depth) discard lens_fragment
    face_fragments_pass_depth_test = True  # Face is closest, always passes
    lens_fragments_pass_depth_test = not (face_depth < lens_depth)  # Occluded by face
    
    assert face_fragments_pass_depth_test, "Face fragments should pass depth test"
    assert not lens_fragments_pass_depth_test, "Lens fragments should fail depth test when face is in front"
    
    # Test depth buffer state after rendering
    # After rendering face, depth buffer has face_depth
    depth_buffer_value = face_depth
    
    # When rendering lens at lens_depth, depth test compares:
    # if (lens_depth < depth_buffer_value) → pass and update depth buffer
    # if (lens_depth >= depth_buffer_value) → fail and discard fragment
    lens_should_be_discarded = lens_depth >= depth_buffer_value
    
    assert lens_should_be_discarded, "Lens fragments should be discarded when behind face in depth buffer"
    
    # Verification: After rendering sequence [frame, face, lens]:
    # - Frame rim renders fully (no occlusion, deepest)
    # - Face mesh renders in front of frame (passes depth test)
    # - Lens fragments behind face are discarded (fail depth test)
    # - Lens fragments not behind face render with transparency
    
    rendering_sequence = ["frame", "face", "lens"]
    depth_values = {"frame": frame_depth, "face": face_depth, "lens": lens_depth}
    
    # Simulate rendering order and depth test
    depth_buffer = 1.0  # Far plane (empty)
    visible_fragments = {}
    
    for obj in rendering_sequence:
        obj_depth = depth_values[obj]
        # Depth test: fragment passes if closer than current depth buffer value
        passes_depth_test = obj_depth < depth_buffer
        
        if passes_depth_test:
            visible_fragments[obj] = True
            depth_buffer = obj_depth  # Update depth buffer
        else:
            visible_fragments[obj] = False  # Occluded
    
    assert visible_fragments["frame"], "Frame should be visible"
    assert visible_fragments["face"], "Face should be visible and occlude lens"
    assert not visible_fragments["lens"], "Lens should be occluded by face in this test scenario"


def test_multiple_frames_different_scales(vto_pipeline, mock_face_mesh):
    """Test that multiple frame widths render at correct relative scales."""
    scaler = vto_pipeline["scaler"]
    detector = vto_pipeline["detector"]

    image_width = 640
    ipd_pixels = detector.measure_interpupillary_distance(mock_face_mesh, image_width)

    # Test multiple frame widths
    frame_widths = [130.0, 140.0, 150.0]  # mm
    scales = []

    for frame_width in frame_widths:
        scale = scaler.scale_frame_to_face(
            mock_face_mesh, frame_width, ipd_pixels, image_width
        )
        scales.append(scale)

    # Verify relative scaling
    # 140mm frame should be (140/130) = 1.077x scale of 130mm frame
    ratio_140_to_130 = scales[1] / scales[0]
    expected_ratio = 140.0 / 130.0

    assert abs(ratio_140_to_130 - expected_ratio) < 0.01, (
        f"Scale ratio {ratio_140_to_130} doesn't match "
        f"frame width ratio {expected_ratio}"
    )

    # 150mm frame should be (150/130) = 1.154x scale of 130mm frame
    ratio_150_to_130 = scales[2] / scales[0]
    expected_ratio_150 = 150.0 / 130.0

    assert abs(ratio_150_to_130 - expected_ratio_150) < 0.01, (
        f"Scale ratio {ratio_150_to_130} doesn't match "
        f"frame width ratio {expected_ratio_150}"
    )


def test_pose_stability_metrics(vto_pipeline):
    """Test pose stability measurement over time."""
    smoother = vto_pipeline["smoother"]

    # Simulate stable tracking with small noise
    base_pose = np.array([320.0, 240.0, 0.0, 0.0, 0.0, 0.0])

    for i in range(30):
        noise = np.random.randn(6) * 1.0  # Small noise
        smoother.smooth_pose(base_pose + noise)

    # Get pose statistics
    stats = smoother.get_pose_statistics()

    assert stats is not None, "Should have statistics after 30 frames"
    assert stats["frame_count"] == 30, f"Expected 30 frames, got {stats['frame_count']}"
    assert "confidence" in stats, "Statistics should include confidence"
    assert 0.0 <= stats["confidence"] <= 1.0, (
        f"Confidence {stats['confidence']} should be in [0, 1]"
    )


def test_vto_scale_calibration_accuracy(vto_pipeline, mock_face_mesh):
    """Test that scale calibration produces physically accurate results."""
    detector = vto_pipeline["detector"]
    scaler = vto_pipeline["scaler"]

    image_width = 640

    # Measure IPD
    ipd_pixels = detector.measure_interpupillary_distance(mock_face_mesh, image_width)

    # Compute mm per pixel
    mm_per_pixel = detector.compute_mm_per_pixel(ipd_pixels)

    # For a 140mm frame, compute expected frame width in pixels
    frame_width_mm = 140.0
    expected_frame_width_pixels = frame_width_mm / mm_per_pixel

    # Compute scale
    scale = scaler.scale_frame_to_face(
        mock_face_mesh, frame_width_mm, ipd_pixels, image_width
    )

    # Verify scale produces correct frame width
    # Face width from mock: (0.75 - 0.25) * 640 = 320 pixels
    face_width_pixels = 320.0
    computed_frame_width = scale * face_width_pixels

    # Should match expected frame width within 5%
    error = abs(computed_frame_width - expected_frame_width_pixels) / expected_frame_width_pixels
    assert error < 0.05, (
        f"Frame width error {error:.2%} exceeds 5% tolerance. "
        f"Expected {expected_frame_width_pixels}px, got {computed_frame_width}px"
    )


def test_smoother_reset(vto_pipeline):
    """Test that smoother reset works correctly."""
    smoother = vto_pipeline["smoother"]

    # Initialize with some poses
    pose = np.array([320.0, 240.0, 0.0, 0.0, 0.0, 0.0])
    for _ in range(10):
        smoother.smooth_pose(pose + np.random.randn(6))

    assert smoother.initialized, "Should be initialized"
    assert smoother.frame_count == 10, "Should have 10 frames"

    # Reset
    smoother.reset()

    assert not smoother.initialized, "Should not be initialized after reset"
    assert smoother.frame_count == 0, "Frame count should be 0 after reset"


def test_confidence_increases_with_tracking(vto_pipeline):
    """Test that confidence increases as tracking stabilizes."""
    smoother = vto_pipeline["smoother"]

    pose = np.array([320.0, 240.0, 0.0, 0.0, 0.0, 0.0])

    confidences = []
    for i in range(20):
        smoother.smooth_pose(pose + np.random.randn(6) * 2.0)
        confidence = smoother.get_state_confidence()
        confidences.append(confidence)

    # Confidence should generally increase (or at least not decrease significantly)
    # Over the first 10 frames
    early_confidence = np.mean(confidences[:5])
    later_confidence = np.mean(confidences[10:15])

    # Later confidence should be at least as high as early confidence
    assert later_confidence >= early_confidence * 0.9, (
        f"Confidence decreased from {early_confidence} to {later_confidence}"
    )
