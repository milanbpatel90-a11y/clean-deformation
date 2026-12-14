import cv2
import numpy as np
import pytest

from backend.measurement.extractor import MeasurementExtractor
from backend.models import MeasurementProvenance


def test_component_masks_use_known_width_and_report_detection_confidence():
    image = np.zeros((70, 160, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (149, 54), 255, -1)
    components = {}
    for name, x in [("left_lens", 20), ("right_lens", 86)]:
        component = np.zeros_like(mask)
        cv2.rectangle(component, (x, 16), (x+49, 51), 255, -1)
        components[name] = component
    m, _ = MeasurementExtractor().extract_from_images(image, mask=mask, known_frame_width_mm=140,
        components=components, component_detections=[{"class_name": k, "confidence": 0.92} for k in components])
    assert (m.frame_width, m.lens_width, m.lens_height, m.bridge_width) == (140, 50, 36, 16)
    assert m.measurement_evidence["lens_width"]["confidence_kind"] == "segmentation"
    # Temple length now has geometry_assisted source when computed from frame width
    assert m.measurement_evidence["temple_length"]["source"] == MeasurementProvenance.GEOMETRY_ASSISTED.value
    with pytest.raises(ValueError, match="segmentation|TEMPLATE_ASSUMED"):
        MeasurementExtractor().extract_from_images(image, mask=np.zeros_like(mask), known_frame_width_mm=140)

