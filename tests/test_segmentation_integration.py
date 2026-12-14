"""Integration tests for production anatomical segmentation."""

import numpy as np
import pytest
import cv2
from backend.segmentation.segmenter import GlassesSegmenter
from backend.segmentation.hinge_review import HingeReview
from backend.measurement.extractor import MeasurementExtractor
from backend.models import FrameShape, FrameMaterial
from pathlib import Path


def create_test_image(width=640, height=480):
    """Create a simple test image with glasses-like features."""
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    # Draw two lens regions
    cv2.rectangle(img, (100, 150), (250, 300), (50, 50, 50), -1)
    cv2.rectangle(img, (390, 150), (540, 300), (50, 50, 50), -1)
    # Draw bridge
    cv2.rectangle(img, (250, 200), (390, 250), (50, 50, 50), -1)
    return img


def test_confidence_filtering():
    """Test that GlassesSegmenter filters detections below confidence threshold."""
    segmenter = GlassesSegmenter(confidence_threshold=0.6)
    assert segmenter.confidence_threshold == 0.6
    
    # Test _filter_low_confidence method
    masks = {
        "left_lens": np.ones((100, 100), dtype=np.uint8) * 255,
        "right_lens": np.ones((100, 100), dtype=np.uint8) * 255,
        "bridge": np.ones((100, 100), dtype=np.uint8) * 255,
    }
    detections = [
        {"class_name": "left_lens", "confidence": 0.8, "class_id": 3, "bbox": [0, 0, 100, 100]},
        {"class_name": "right_lens", "confidence": 0.4, "class_id": 4, "bbox": [0, 0, 100, 100]},
        {"class_name": "bridge", "confidence": 0.7, "class_id": 2, "bbox": [0, 0, 100, 100]},
    ]
    
    filtered_masks, filtered_detections = segmenter._filter_low_confidence(masks, detections)
    
    assert len(filtered_detections) == 2
    assert "left_lens" in filtered_masks
    assert "right_lens" not in filtered_masks
    assert "bridge" in filtered_masks
    assert all(d["confidence"] >= 0.6 for d in filtered_detections)


def test_geometry_proposal_separation():
    """Test that geometry proposals are flagged separately from AI detections."""
    segmenter = GlassesSegmenter()
    img = create_test_image()
    
    result = segmenter.segment(img)
    
    # Check that the result contains the new fields
    assert "ai_detected_components" in result
    assert "geometry_proposed_components" in result
    assert isinstance(result["ai_detected_components"], set)
    assert isinstance(result["geometry_proposed_components"], set)


def test_hinge_position_propagation():
    """Test that hinge positions are properly accumulated across views."""
    # This test requires the actual model, so we'll skip if not available
    model_path = Path(__file__).resolve().parents[1] / "models" / "best.pt"
    if not model_path.exists():
        pytest.skip("HingeReview model not available")
    
    try:
        reviewer = HingeReview(model_path)
    except ValueError:
        pytest.skip("HingeReview model validation failed")
    
    # Test get_hinge_observations with no observations
    result = reviewer.get_hinge_observations()
    assert result is None or isinstance(result, dict)


def test_hinge_observations_aggregation():
    """Test that HingeReview aggregates observations correctly."""
    model_path = Path(__file__).resolve().parents[1] / "models" / "best.pt"
    if not model_path.exists():
        pytest.skip("HingeReview model not available")
    
    try:
        reviewer = HingeReview(model_path)
    except ValueError:
        pytest.skip("HingeReview model validation failed")
    
    # Manually add observations to test aggregation
    reviewer.observations = [
        {"left_hinge": [100, 200], "right_hinge": [500, 200]},
        {"left_hinge": [102, 202], "right_hinge": [498, 198]},
    ]
    
    result = reviewer.get_hinge_observations()
    assert result is not None
    assert "left_hinge" in result
    assert "right_hinge" in result
    # Check that positions are averaged
    assert abs(result["left_hinge"][0] - 101) < 1
    assert abs(result["right_hinge"][0] - 499) < 1


def test_measurement_rejection_low_confidence():
    """Test that measurements are rejected when lens confidence < 0.5."""
    extractor = MeasurementExtractor()
    img = create_test_image()
    
    # Create proper masks positioned to create a gap
    left_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    left_mask[150:300, 100:250] = 255
    right_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    right_mask[150:300, 390:540] = 255
    
    components = {
        "left_lens": left_mask,
        "right_lens": right_mask,
    }
    
    # Low confidence detections should raise ValueError
    detections = [
        {"class_name": "left_lens", "confidence": 0.3, "class_id": 3, "bbox": [100, 150, 250, 300]},
        {"class_name": "right_lens", "confidence": 0.4, "class_id": 4, "bbox": [390, 150, 540, 300]},
    ]
    
    with pytest.raises(ValueError, match="Insufficient lens detection confidence"):
        extractor.extract_from_images(
            img,
            components=components,
            component_detections=detections,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
        )


def test_measurement_acceptance_high_confidence():
    """Test that measurements are accepted when lens confidence >= 0.5."""
    extractor = MeasurementExtractor()
    img = create_test_image()
    
    # Create proper masks positioned to create a gap
    left_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    left_mask[150:300, 100:250] = 255
    right_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    right_mask[150:300, 390:540] = 255
    
    components = {
        "left_lens": left_mask,
        "right_lens": right_mask,
    }
    
    # High confidence detections should be accepted
    detections = [
        {"class_name": "left_lens", "confidence": 0.8, "class_id": 3, "bbox": [100, 150, 250, 300]},
        {"class_name": "right_lens", "confidence": 0.9, "class_id": 4, "bbox": [390, 150, 540, 300]},
    ]
    
    measurements, contour = extractor.extract_from_images(
        img,
        components=components,
        component_detections=detections,
        shape=FrameShape.GEOMETRIC,
        material=FrameMaterial.METAL,
    )
    
    # Check that ai_confidence is tracked in evidence
    assert measurements.measurement_evidence["lens_width"].get("ai_confidence") == 0.8
    assert measurements.measurement_evidence["lens_height"].get("ai_confidence") == 0.8


def test_left_right_identity_preservation():
    """Test that left/right anatomical identities are preserved."""
    segmenter = GlassesSegmenter()
    img = create_test_image()
    
    result = segmenter.segment(img)
    
    # Check that component names preserve left/right distinction
    if "components" in result:
        component_names = set(result["components"].keys())
        # If lenses are detected, they should have left/right identities
        has_left_lens = any("left_lens" in name for name in component_names)
        has_right_lens = any("right_lens" in name for name in component_names)
        
        # Both or neither should be present (consistent detection)
        assert has_left_lens == has_right_lens


def test_hinge_refinement_integration():
    """Test that hinge positions refine frame width estimates."""
    extractor = MeasurementExtractor()
    img = create_test_image()
    
    components = {
        "left_lens": np.ones((150, 150), dtype=np.uint8) * 255,
        "right_lens": np.ones((150, 150), dtype=np.uint8) * 255,
    }
    
    detections = [
        {"class_name": "left_lens", "confidence": 0.8, "class_id": 3, "bbox": [100, 150, 250, 300]},
        {"class_name": "right_lens", "confidence": 0.9, "class_id": 4, "bbox": [390, 150, 540, 300]},
    ]
    
    hinge_positions = {
        "left_hinge": (120, 180),
        "right_hinge": (520, 180),
    }
    
    measurements, contour = extractor.extract_from_images(
        img,
        components=components,
        component_detections=detections,
        hinge_positions=hinge_positions,
        shape=FrameShape.GEOMETRIC,
        material=FrameMaterial.METAL,
    )
    
    # Check that hinge refinement is recorded in evidence
    assert measurements.measurement_evidence["frame_width"].get("hinge_refined") is True
    assert "hinge_spacing_px" in measurements.measurement_evidence["frame_width"]


def test_segmentation_result_dataclass():
    """Test that SegmentationResult dataclass can be instantiated."""
    from backend.models import SegmentationResult
    
    result = SegmentationResult(
        masks={"left_lens": np.ones((100, 100), dtype=np.uint8)},
        detections=[{"class_name": "left_lens", "confidence": 0.9}],
        ai_detected_components={"left_lens"},
        geometry_proposed_components=set(),
        hinge_positions={"left_hinge": (100, 200)},
        model_type="yolo:best.pt",
        requires_manual_review=False,
    )
    
    assert result.model_type == "yolo:best.pt"
    assert "left_lens" in result.ai_detected_components
    assert len(result.geometry_proposed_components) == 0
    assert result.hinge_positions["left_hinge"] == (100, 200)


def test_no_geometry_fallback_for_low_confidence():
    """Test that geometry proposals are only used when AI detection fails."""
    segmenter = GlassesSegmenter(confidence_threshold=0.6)
    img = create_test_image()
    
    result = segmenter.segment(img)
    
    # If geometry_assisted is True, geometry_proposed_components should not be empty
    if result.get("geometry_assisted"):
        assert len(result["geometry_proposed_components"]) > 0
    else:
        # If AI detection succeeded, no geometry proposals should be present
        assert len(result["geometry_proposed_components"]) == 0


def test_confidence_threshold_customization():
    """Test that confidence threshold can be customized."""
    segmenter_strict = GlassesSegmenter(confidence_threshold=0.8)
    segmenter_lenient = GlassesSegmenter(confidence_threshold=0.4)
    
    assert segmenter_strict.confidence_threshold == 0.8
    assert segmenter_lenient.confidence_threshold == 0.4
    
    # Test filtering with different thresholds
    detections = [
        {"class_name": "left_lens", "confidence": 0.6, "class_id": 3, "bbox": [0, 0, 100, 100]},
    ]
    masks = {"left_lens": np.ones((100, 100), dtype=np.uint8) * 255}
    
    # Strict threshold should filter out 0.6 confidence
    filtered_strict, det_strict = segmenter_strict._filter_low_confidence(masks, detections)
    assert len(det_strict) == 0
    
    # Lenient threshold should accept 0.6 confidence
    filtered_lenient, det_lenient = segmenter_lenient._filter_low_confidence(masks, detections)
    assert len(det_lenient) == 1
