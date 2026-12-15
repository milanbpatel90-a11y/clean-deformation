"""Tests for measurement provenance tracking and hinge integration."""

import cv2
import numpy as np
import pytest

from backend.measurement.calibration import Calibration
from backend.measurement.extractor import MeasurementExtractor
from backend.fusion.measurement_fuser import MeasurementFuser
from backend.models import FrameShape, FrameMaterial, Measurements, MeasurementProvenance


class TestMeasurementRejection:
    """Test rejection of measurements with insufficient provenance."""
    
    def test_reject_purely_assumed_dimensions(self):
        """Heuristic measurements should succeed with low confidence for exploratory workflows."""
        extractor = MeasurementExtractor()
        # Create a simple test image
        front = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Extractor should succeed for exploratory workflows
        measurements, _ = extractor.extract_from_images(
            front=front,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
            nose_pads=True,
            color="#000000"
        )
        
        # But all measurements should be marked as TEMPLATE_ASSUMED with low confidence
        for field in ("frame_width", "lens_width", "lens_height", "bridge_width", "temple_length"):
            evidence = measurements.measurement_evidence[field]
            assert evidence["source"] == MeasurementProvenance.TEMPLATE_ASSUMED.value
            assert evidence["confidence"] == 0.3  # Low confidence for heuristics
            assert evidence["detection_method"] == "heuristic"
    
    def test_accept_merchant_confirmed_dimensions(self):
        """Should accept measurements with merchant-confirmed frame width."""
        extractor = MeasurementExtractor()
        # Create test image with detectable content
        front = np.ones((480, 640, 3), dtype=np.uint8) * 128
        # Add a simple frame outline
        front[100:380, 100:540] = 255
        
        # Create proper component masks with correct positioning
        left_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(left_lens, (120, 150), (270, 350), 255, -1)
        
        right_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(right_lens, (350, 150), (500, 350), 255, -1)
        
        measurements, _ = extractor.extract_from_images(
            front=front,
            known_frame_width_mm=140.0,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
            nose_pads=True,
            color="#000000",
            components={
                "left_lens": left_lens,
                "right_lens": right_lens
            },
            component_detections=[
                {"class_name": "left_lens", "confidence": 0.85},
                {"class_name": "right_lens", "confidence": 0.85}
            ]
        )
        
        assert measurements.frame_width == 140.0
        assert measurements.measurement_evidence["frame_width"]["source"] == MeasurementProvenance.MERCHANT_CONFIRMED.value


class TestHingeIntegration:
    """Test hinge position integration into temple centerline computation."""
    
    def test_hinge_assisted_flag_set(self):
        """Temple length evidence should have hinge_assisted=True when hinges provided."""
        extractor = MeasurementExtractor()
        front = np.ones((480, 640, 3), dtype=np.uint8) * 128
        front[100:380, 100:540] = 255
        
        # Create proper component masks
        left_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(left_lens, (120, 150), (270, 350), 255, -1)
        
        right_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(right_lens, (350, 150), (500, 350), 255, -1)
        
        measurements, _ = extractor.extract_from_images(
            front=front,
            known_frame_width_mm=140.0,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
            nose_pads=True,
            color="#000000",
            hinge_positions={
                "left_hinge": [-65.0, 10.0, 0.0],
                "right_hinge": [65.0, 10.0, 0.0]
            },
            components={
                "left_lens": left_lens,
                "right_lens": right_lens
            },
            component_detections=[
                {"class_name": "left_lens", "confidence": 0.85},
                {"class_name": "right_lens", "confidence": 0.85}
            ]
        )
        
        assert measurements.measurement_evidence["temple_length"]["hinge_assisted"] is True
    
    def test_calibration_hinge_validation(self):
        """Calibration should validate hinge positions against frame geometry."""
        with pytest.raises(ValueError, match="Left hinge x coordinate must be negative"):
            Calibration(
                frame_width=140.0,
                hinge_left_mm=(10.0, 5.0, 0.0),  # Positive x for left hinge - invalid
                hinge_right_mm=(65.0, 5.0, 0.0)
            )
        
        with pytest.raises(ValueError, match="Right hinge x coordinate must be positive"):
            Calibration(
                frame_width=140.0,
                hinge_left_mm=(-65.0, 5.0, 0.0),
                hinge_right_mm=(-10.0, 5.0, 0.0)  # Negative x for right hinge - invalid
            )
    
    def test_hinge_spacing_validation(self):
        """Hinge spacing should be consistent with frame width."""
        from backend.measurement.calibration import apply_calibration
        
        base = Measurements(
            frame_width=140.0,
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={}
        )
        
        # Hinge spacing inconsistent with frame width
        calibration = Calibration(
            frame_width=140.0,
            hinge_left_mm=(-30.0, 5.0, 0.0),  # Too narrow
            hinge_right_mm=(30.0, 5.0, 0.0)
        )
        
        with pytest.raises(ValueError, match="Hinge spacing.*inconsistent"):
            apply_calibration(base, calibration)


class TestFusionQuality:
    """Test fusion quality scoring."""
    
    def test_fusion_quality_computed(self):
        """Fusion should compute and return quality metrics."""
        fuser = MeasurementFuser()
        
        m1 = Measurements(
            frame_width=140.0,
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={
                "frame_width": {
                    "source": MeasurementProvenance.AI_ESTIMATED.value,
                    "confidence": 0.9,
                    "detection_method": "ai_segmentation"
                }
            }
        )
        
        m2 = Measurements(
            frame_width=142.0,
            lens_width=51.0,
            lens_height=41.0,
            bridge_width=19.0,
            temple_length=141.0,
            rim_thickness=1.3,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={
                "frame_width": {
                    "source": MeasurementProvenance.AI_ESTIMATED.value,
                    "confidence": 0.85,
                    "detection_method": "ai_segmentation"
                }
            }
        )
        
        fused = fuser.fuse([("front", m1), ("front", m2)])
        
        assert fused.fusion_quality is not None
        assert "data_sources_count" in fused.fusion_quality
        assert "ai_detection_coverage" in fused.fusion_quality
        assert "confidence_range" in fused.fusion_quality
        assert "outliers_rejected" in fused.fusion_quality
        assert fused.fusion_quality["data_sources_count"] == 2
    
    def test_ai_detection_prioritized(self):
        """AI segmentation should be weighted higher than geometry proposals."""
        fuser = MeasurementFuser()
        
        m_ai = Measurements(
            frame_width=140.0,
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={
                "frame_width": {
                    "source": MeasurementProvenance.AI_ESTIMATED.value,
                    "confidence": 0.9,
                    "detection_method": "ai_segmentation"
                }
            }
        )
        
        m_geometry = Measurements(
            frame_width=150.0,  # Different value
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={
                "frame_width": {
                    "source": MeasurementProvenance.AI_ESTIMATED.value,
                    "confidence": 0.9,
                    "detection_method": "geometry_proposal"
                }
            }
        )
        
        fused = fuser.fuse([("front", m_ai), ("front", m_geometry)])
        
        # Result should be closer to AI detection due to higher weight
        assert abs(fused.frame_width - 140.0) < abs(fused.frame_width - 150.0)


class TestMerchantInputPreservation:
    """Test that merchant-confirmed measurements are never overridden."""
    
    def test_merchant_input_preserved(self):
        """Merchant-confirmed measurements should not be overridden by image estimates."""
        from backend.measurement.calibration import apply_calibration
        
        base = Measurements(
            frame_width=138.0,  # Image estimate
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            rim_thickness=1.2,
            material=FrameMaterial.METAL,
            shape=FrameShape.GEOMETRIC,
            nose_pads=True,
            measurement_evidence={
                "frame_width": {
                    "source": MeasurementProvenance.AI_ESTIMATED.value,
                    "confidence": 0.75
                }
            }
        )
        
        calibration = Calibration(
            frame_width=140.0,  # Merchant-provided
            source="merchant_provided"
        )
        
        result = apply_calibration(base, calibration)
        
        assert result.frame_width == 140.0
        assert result.measurement_evidence["frame_width"]["source"] == "merchant_provided"
        assert result.measurement_evidence["frame_width"]["confidence"] == 1.0


class TestAIConfidencePropagation:
    """Test AI confidence values are properly propagated through the pipeline."""
    
    def test_ai_confidence_in_evidence(self):
        """AI confidence should be recorded in measurement evidence."""
        extractor = MeasurementExtractor()
        front = np.ones((480, 640, 3), dtype=np.uint8) * 128
        front[100:380, 100:540] = 255
        
        # Create proper component masks
        left_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(left_lens, (120, 150), (270, 350), 255, -1)
        
        right_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(right_lens, (350, 150), (500, 350), 255, -1)
        
        measurements, _ = extractor.extract_from_images(
            front=front,
            known_frame_width_mm=140.0,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
            nose_pads=True,
            color="#000000",
            components={
                "left_lens": left_lens,
                "right_lens": right_lens
            },
            component_detections=[
                {"class_name": "left_lens", "confidence": 0.92},
                {"class_name": "right_lens", "confidence": 0.88}
            ]
        )
        
        # Should use minimum confidence from both lenses
        assert measurements.measurement_evidence["lens_width"]["ai_confidence"] == 0.88
        assert measurements.measurement_evidence["lens_height"]["ai_confidence"] == 0.88
    
    def test_low_confidence_rejection(self):
        """Should reject measurements with AI confidence below threshold."""
        extractor = MeasurementExtractor()
        front = np.ones((480, 640, 3), dtype=np.uint8) * 128
        front[100:380, 100:540] = 255
        
        # Create proper component masks
        left_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(left_lens, (120, 150), (270, 350), 255, -1)
        
        right_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(right_lens, (350, 150), (500, 350), 255, -1)
        
        with pytest.raises(ValueError, match="Insufficient lens detection confidence"):
            extractor.extract_from_images(
                front=front,
                known_frame_width_mm=140.0,
                shape=FrameShape.GEOMETRIC,
                material=FrameMaterial.METAL,
                nose_pads=True,
                color="#000000",
                components={
                    "left_lens": left_lens,
                    "right_lens": right_lens
                },
                component_detections=[
                    {"class_name": "left_lens", "confidence": 0.45},  # Below threshold
                    {"class_name": "right_lens", "confidence": 0.48}
                ]
            )


class TestCalibrationCompleteness:
    """Test calibration completeness scoring."""
    
    def test_completeness_score_all_dimensions(self):
        """Should return 1.0 when all five dimensions are merchant-provided."""
        calibration = Calibration(
            frame_width=140.0,
            lens_width=50.0,
            lens_height=40.0,
            bridge_width=18.0,
            temple_length=140.0,
            source="merchant_provided"
        )
        
        assert calibration.calibration_completeness_score() == 1.0
    
    def test_completeness_score_partial(self):
        """Should return proportional score for partial calibration."""
        calibration = Calibration(
            frame_width=140.0,
            lens_width=50.0,
            bridge_width=18.0,
            source="merchant_provided"
        )
        
        # 3 out of 5 dimensions
        assert calibration.calibration_completeness_score() == 0.6
    
    def test_completeness_score_none(self):
        """Should return 0.0 when no dimensions are provided."""
        calibration = Calibration(source="merchant_provided")
        
        assert calibration.calibration_completeness_score() == 0.0


class TestDetectionMethodEnum:
    """Test detection_method field in evidence."""
    
    def test_detection_method_values(self):
        """Evidence should contain detection_method with proper values."""
        extractor = MeasurementExtractor()
        front = np.ones((480, 640, 3), dtype=np.uint8) * 128
        front[100:380, 100:540] = 255
        
        # Create proper component masks
        left_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(left_lens, (120, 150), (270, 350), 255, -1)
        
        right_lens = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(right_lens, (350, 150), (500, 350), 255, -1)
        
        measurements, _ = extractor.extract_from_images(
            front=front,
            known_frame_width_mm=140.0,
            shape=FrameShape.GEOMETRIC,
            material=FrameMaterial.METAL,
            nose_pads=True,
            color="#000000",
            components={
                "left_lens": left_lens,
                "right_lens": right_lens
            },
            component_detections=[
                {"class_name": "left_lens", "confidence": 0.85},
                {"class_name": "right_lens", "confidence": 0.85}
            ]
        )
        
        assert measurements.measurement_evidence["frame_width"]["detection_method"] == "merchant_input"
        assert measurements.measurement_evidence["lens_width"]["detection_method"] == "ai_segmentation"
