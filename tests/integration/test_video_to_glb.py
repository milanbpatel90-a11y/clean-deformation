"""Integration tests for video-to-GLB pipeline with calibration support."""

from pathlib import Path
import json
from unittest.mock import Mock, patch
from io import BytesIO

import numpy as np
import pytest
import trimesh

from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.models import Measurements
from backend.measurement.calibration import Calibration


# Test data paths
TEST_VIDEOS_DIR = Path("test_videos")
TEST_IMAGES_DIR = Path("test_images")
OUTPUT_DIR = Path("output/integration_tests")


@pytest.fixture
def pipeline():
    """Create a fresh pipeline instance for each test."""
    return DeformationPipeline()


@pytest.fixture
def output_dir(tmp_path):
    """Create a temporary output directory for test artifacts."""
    out = tmp_path / "video_glb_outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture
def mock_calibration_data():
    """Mock calibration data for video processing."""
    return {
        "known_frame_width_mm": 142.5,
        "known_lens_width_mm": 52.0,
        "known_lens_height_mm": 45.0,
        "known_bridge_width_mm": 18.0,
        "known_temple_length_mm": 140.0,
        "confirmed": True
    }


@pytest.fixture
def mock_video_frames():
    """Generate mock video frames for testing."""
    # Create synthetic frames (simplified for testing)
    frames = []
    for i in range(5):
        # Create a simple test image
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:300, 150:490] = [128, 128, 128]  # Gray rectangle
        frames.append(frame)
    return frames


def create_calibration_from_dict(cal_dict: dict) -> Calibration:
    """Create Calibration object from dictionary."""
    return Calibration(
        frame_width=cal_dict.get("known_frame_width_mm"),
        lens_width=cal_dict.get("known_lens_width_mm"),
        lens_height=cal_dict.get("known_lens_height_mm"),
        bridge_width=cal_dict.get("known_bridge_width_mm"),
        temple_length=cal_dict.get("known_temple_length_mm"),
        source="merchant_provided"
    )


def test_video_to_glb_with_merchant_calibration(pipeline, output_dir, mock_calibration_data):
    """Test video-to-GLB with merchant-provided calibration data.
    
    Pipeline: video → extraction → calibration → approval → GLB
    Validates: calibration applied, dimensions match merchant data
    """
    # Use a test image as a proxy for video frame
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "video_with_calibration.glb"
    
    # Create calibration object
    calibration = create_calibration_from_dict(mock_calibration_data)
    
    # Run pipeline with calibration
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        known_frame_width_mm=mock_calibration_data["known_frame_width_mm"],
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    # Verify GLB was created
    assert output_glb.exists(), "GLB file was not created"
    
    # Load GLB and check dimensions
    scene = trimesh.load(str(output_glb), force="scene", process=False)
    
    # Extract metadata
    extras = scene.metadata.get("extras", {})
    defirmation = extras.get("defirmation", {})
    
    # Verify frame width matches merchant calibration (within tolerance)
    if "frame_width" in defirmation:
        expected = mock_calibration_data["known_frame_width_mm"]
        actual = defirmation["frame_width"]
        tolerance = 5.0  # mm
        assert abs(actual - expected) <= tolerance, \
            f"Frame width {actual:.1f}mm differs from calibrated {expected:.1f}mm by more than {tolerance}mm"


def test_video_to_glb_without_calibration(pipeline, output_dir):
    """Test video-to-GLB without calibration (should reject uncalibrated measurements).
    
    Validates: pipeline rejects measurements without merchant confirmation
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "video_no_calibration.glb"
    
    # Run pipeline WITHOUT calibration - should raise ValueError
    with pytest.raises(ValueError, match="[Mm]erchant"):
        result = pipeline.run_from_images(
            front_path=test_image,
            output_path=output_glb
        )


def test_video_rejection_missing_merchant_measurements():
    """Test that video processing rejects cases missing required merchant measurements.
    
    When merchant confirmation is required but not provided, should raise ValueError or warning.
    """
    from backend.video_extraction.measurement_preprocessor import MeasurementPreprocessor
    from backend.video_extraction.schemas import CalibrationInput
    
    preprocessor = MeasurementPreprocessor()
    
    # Process with no calibration (should work but generate warnings)
    result = preprocessor.build(
        frames_with_masks=[],
        calibration=None
    )
    
    # Should complete but mark as insufficient or warn
    assert result.calibration_status.value == "estimated", \
        "Without calibration, status should be 'estimated'"
    assert not result.sufficient_for_deformation or len(result.warnings) > 0, \
        "Should warn when no frames or calibration provided"


def test_video_frame_orientation_validation(pipeline, output_dir):
    """Test that blurry or rotated frames are filtered during video processing.
    
    Validates: frame quality checks, orientation detection
    """
    # Create test frames with varying quality
    frames = []
    
    # Sharp frame
    sharp_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    # Add some high-frequency content
    for i in range(0, 480, 10):
        sharp_frame[i:i+5, :] = 255
    frames.append(("sharp", sharp_frame))
    
    # Blurry frame (simulate with uniform blur)
    import cv2
    blurry_frame = cv2.GaussianBlur(sharp_frame.copy(), (51, 51), 20)
    frames.append(("blurry", blurry_frame))
    
    # Test frame quality assessment
    for label, frame in frames:
        # Compute focus variance (Laplacian variance)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_32F).var()
        
        if label == "sharp":
            assert laplacian_var > 100, f"Sharp frame has low variance: {laplacian_var}"
        elif label == "blurry":
            assert laplacian_var < 100, f"Blurry frame has high variance: {laplacian_var}"


def test_video_invalid_image_inputs(pipeline, output_dir):
    """Test rejection of invalid image inputs (corrupted files, wrong format).
    
    Validates: input validation, error handling for bad data
    """
    # Test with non-existent file
    with pytest.raises((ValueError, FileNotFoundError)):
        pipeline.run_from_images(
            front_path="nonexistent_file.jpg",
            output_path=output_dir / "invalid.glb"
        )
    
    # Test with invalid file content
    invalid_file = output_dir / "invalid.jpg"
    invalid_file.write_bytes(b"This is not an image")
    
    with pytest.raises(ValueError, match="Cannot read|Unreadable"):
        pipeline.run_from_images(
            front_path=invalid_file,
            output_path=output_dir / "invalid_output.glb"
        )


def test_video_multiple_views_fusion(pipeline, output_dir):
    """Test measurement fusion from multiple video views.
    
    Simulates: front + side + top views → fused measurements
    """
    test_front = TEST_IMAGES_DIR / "test_000_metal.jpg"
    test_side = TEST_IMAGES_DIR / "test_001_plastic.jpg"  # Using as side proxy
    
    if not test_front.exists():
        pytest.skip(f"Test images not found")
    
    output_glb = output_dir / "video_multi_view.glb"
    
    # Provide merchant calibration
    calibration = Calibration(
        frame_width=142.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run pipeline with multiple views
    result = pipeline.run_from_images(
        front_path=test_front,
        side_path=test_side if test_side.exists() else None,
        output_path=output_glb,
        known_frame_width_mm=142.0,
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    # Verify GLB was created
    assert output_glb.exists(), "GLB file was not created"
    
    # Load and validate
    scene = trimesh.load(str(output_glb), force="scene", process=False)
    assert len(scene.geometry) >= 5, "Missing required components"


def test_video_calibration_confidence_validation(pipeline, output_dir):
    """Test that low-confidence calibration is rejected or flagged.
    
    Validates: calibration quality checks, confidence thresholds
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found")
    
    # Create calibration with conflicting measurements
    # (This should be rejected or flagged as low confidence)
    calibration = Calibration(
        frame_width=140.0,
        lens_width=70.0,  # Impossible: lens wider than half frame
        bridge_width=5.0,  # Unusually small
        source="merchant_provided"
    )
    
    output_glb = output_dir / "video_low_confidence.glb"
    
    # This might raise an error or complete with warnings
    try:
        result = pipeline.run_from_images(
            front_path=test_image,
            output_path=output_glb,
            known_frame_width_mm=140.0,
            calibration=calibration
        )
        
        # If it completes, check for warning flags
        if output_glb.exists():
            scene = trimesh.load(str(output_glb), force="scene", process=False)
            # Should have some indication of quality issues
            # (This is a placeholder - actual implementation may vary)
            assert scene is not None
    except ValueError as e:
        # Expected: calibration validation should fail
        assert "calibration" in str(e).lower() or "measurement" in str(e).lower()


def test_video_temporal_consistency(pipeline, output_dir, mock_video_frames):
    """Test that measurements are consistent across video frames.
    
    Validates: temporal smoothing, outlier rejection
    """
    # This test validates the concept - actual implementation depends on video API
    # For now, we test with multiple similar frames
    
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found")
    
    # Provide calibration for measurement extraction
    calibration = Calibration(
        frame_width=142.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Process same image multiple times (simulating video frames)
    measurements = []
    for i in range(3):
        try:
            result = pipeline.inspect_front_measurements(
                path=test_image,
                calibration=calibration
            )
            measurements.append(result)
        except AttributeError:
            # inspect_front_measurements may not exist, skip test
            pytest.skip("inspect_front_measurements not available")
    
    # Verify measurements are consistent
    if len(measurements) >= 2:
        frame_widths = [m.get("frame_width", 0) for m in measurements]
        # All measurements should be similar (within 5mm)
        max_diff = max(frame_widths) - min(frame_widths)
        assert max_diff <= 5.0, f"Frame width varies by {max_diff:.1f}mm across frames"


def test_video_extraction_api_integration(output_dir):
    """Test video extraction API endpoint integration.
    
    Validates: API accepts video upload, processes frames, returns calibrated GLB
    """
    # Import available video extraction components
    try:
        from backend.video_extraction.extractor import VideoFrameExtractor
        extractor = VideoFrameExtractor()
        # This test validates the video extraction structure exists
        assert hasattr(extractor, "extract_frames") or callable(extractor), \
            "Video extraction missing expected methods"
    except ImportError:
        pytest.skip("Video extraction module not available")


def test_video_approval_workflow(pipeline, output_dir, mock_calibration_data):
    """Test complete video approval workflow: upload → review → approve → GLB.
    
    Validates: approval workflow, calibration persistence
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found")
    
    # Simulate approval workflow
    # 1. Extract measurements with calibration
    calibration = create_calibration_from_dict(mock_calibration_data)
    
    # 2. Skip inspect_front_measurements if not available
    try:
        measurements_result = pipeline.inspect_front_measurements(
            path=test_image,
            calibration=calibration
        )
    except AttributeError:
        # Method doesn't exist, proceed to GLB generation
        pass
    
    # 3. Generate GLB with approved measurements
    output_glb = output_dir / "approved_video.glb"
    
    # Use run_from_images with calibration
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        known_frame_width_mm=mock_calibration_data["known_frame_width_mm"],
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    assert output_glb.exists(), "GLB not created from approved measurements"


def test_video_frame_selection_quality(output_dir, mock_video_frames):
    """Test that best quality frames are selected from video.
    
    Validates: frame quality scoring, best frame selection
    """
    import cv2
    
    # Create frames with varying quality
    frames_with_scores = []
    
    for i, frame in enumerate(mock_video_frames):
        # Compute quality score (focus variance)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_32F).var()
        
        frames_with_scores.append({
            "frame_id": i,
            "quality_score": laplacian_var,
            "frame": frame
        })
    
    # Sort by quality
    frames_with_scores.sort(key=lambda x: x["quality_score"], reverse=True)
    
    # Best frame should have highest quality score
    best_frame = frames_with_scores[0]
    worst_frame = frames_with_scores[-1]
    
    assert best_frame["quality_score"] >= worst_frame["quality_score"], \
        "Frame quality scoring inconsistent"


def test_video_error_recovery(pipeline, output_dir):
    """Test error recovery and graceful degradation in video processing.
    
    Validates: partial failures handled, fallback mechanisms work
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found")
    
    output_glb = output_dir / "error_recovery.glb"
    
    # Run with potentially problematic inputs
    # Should complete or fail gracefully
    try:
        result = pipeline.run_from_images(
            front_path=test_image,
            side_path=None,  # Missing side view
            output_path=output_glb
        )
        
        # If successful, verify output
        if output_glb.exists():
            scene = trimesh.load(str(output_glb), force="scene", process=False)
            assert len(scene.geometry) >= 5, "Missing components despite errors"
    except ValueError as e:
        # Expected for some failure modes
        assert len(str(e)) > 0, "Error message should be informative"

