# Validation Test Data

This directory contains ground truth measurement data for integration testing.

## Purpose

Integration tests use these files to validate that the pipeline produces accurate measurements
and correctly deformed GLB outputs for real product references.

## File Structure

Each test product should have:
- Product image: `test_NNN_<type>.jpg` (in parent test_images/ directory)
- Ground truth: `test_NNN_<type>_gt.json` (in this directory)

## Ground Truth JSON Format

```json
{
  "product_id": "test_000_metal",
  "frame_width": 140.5,
  "lens_width": 51.0,
  "lens_height": 35.5,
  "bridge_width": 18.0,
  "temple_length": 142.0,
  "material": "metal",
  "shape": "geometric",
  "notes": "Measured with calibrated ruler, confirmed by merchant",
  "tolerance_mm": {
    "frame_width": 5.0,
    "lens_width": 3.0,
    "lens_height": 3.0,
    "bridge_width": 2.0,
    "temple_length": 10.0
  }
}
```

## Measurement Tolerances

| Dimension | Tolerance | Reason |
|-----------|-----------|--------|
| Frame width | ±5mm | Mask boundary detection variance |
| Lens width | ±3mm | Contour extraction precision |
| Lens height | ±3mm | Contour extraction precision |
| Bridge width | ±2mm | Small component, high relative error |
| Temple length | ±10mm | Curved measurement, end-point ambiguity |

## Data Requirements

- **Authorized for testing**: All product images must have proper authorization for use in automated testing
- **No IP issues**: Confirm right to use product imagery
- **Human-reviewed measurements**: Ground truth measurements verified by human measurement, not AI estimation
- **Product-disjoint**: Test products should not appear in training data

## Adding New Test Products

1. Place product image in `test_images/` directory
2. Measure product dimensions manually or obtain merchant specifications
3. Create corresponding `*_gt.json` file in this directory
4. Run integration tests to verify: `pytest tests/integration/test_photo_to_glb.py -v`

## Current Test Products

- `test_000_metal_gt.json` - Metal geometric frame
- `test_004_browline_gt.json` - Browline acetate frame

Additional test products can be added as authorized imagery becomes available.
