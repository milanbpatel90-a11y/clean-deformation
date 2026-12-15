# Virtual Try-On (VTO) Scale Calibration

## Overview

The VTO system provides physically consistent eyewear rendering by calibrating frame scale based on facial measurements. Unlike unconditional face-width fitting, this approach preserves the relative dimensions of different frame sizes.

## Face Detection

### Technology

- **Engine**: MediaPipe Face Mesh
- **Landmarks**: 478 3D facial landmarks
- **Detection Confidence**: 0.5 (minimum threshold)
- **Tracking Mode**: Single face with refined landmarks

### Production Deployment Requirements

**MediaPipe Model**: The face detection system requires the MediaPipe Face Landmarker model file (`face_landmarker.task`, ~100MB).

**Installation**:
1. Download the model from [MediaPipe Models](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models)
2. Place it in `backend/vto/models/face_landmarker.task`
3. Or set the `MEDIAPIPE_MODEL_PATH` environment variable to point to the model file

**Testing Mode**: The system gracefully handles missing model files for unit testing by returning `None` for face detection. Production deployments **must** provide the model file or face detection will fail silently.

**Verification**:
```bash
# Test that model is accessible
python -c "from backend.vto.face_detector import FaceDetector; d = FaceDetector(model_path='backend/vto/models/face_landmarker.task'); print('Model loaded successfully')"
```

### Key Landmarks

| Landmark | Index | Purpose |
|----------|-------|---------|
| Left Pupil | 468 | IPD measurement |
| Right Pupil | 473 | IPD measurement |
| Nose Bridge | 168 | Frame positioning anchor |
| Left Temple | 234 | Face width estimation |
| Right Temple | 454 | Face width estimation |
| Nose Tip | 1 | Orientation reference |

## Interpupillary Distance (IPD) Measurement

### Method

IPD is measured as the Euclidean distance between the left and right pupil landmarks (indices 468 and 473) in pixel space.

```python
ipd_pixels = sqrt((right_pupil.x - left_pupil.x)² + (right_pupil.y - left_pupil.y)²)
```

### Calibration Constant

- **Average Human IPD**: 63.0 mm
- **Range**: Typically 50-75 mm for adults
- **Usage**: Convert pixel measurements to millimeters

```python
mm_per_pixel = 63.0 / ipd_pixels
```

## Scale Calibration Formula

### Objective

Ensure frames with different physical widths render at correct relative scales on the same face.

### Formula

```python
mm_per_pixel = average_ipd_mm / ipd_pixels
frame_width_pixels = frame_width_mm / mm_per_pixel
face_width_pixels = (right_temple.x - left_temple.x) * image_width
scale_factor = frame_width_pixels / face_width_pixels
```

### Example

For a face with IPD = 200 pixels and a 140mm frame:

1. `mm_per_pixel = 63.0 / 200 = 0.315 mm/px`
2. `frame_width_pixels = 140 / 0.315 = 444.4 px`
3. If `face_width_pixels = 320 px`, then `scale = 444.4 / 320 = 1.39`

### Validation

A 150mm frame on the same face should scale proportionally:

- `150mm / 140mm = 1.071x` relative scale
- Measured scale ratio should match within 1% tolerance

## Temporal Smoothing

### Kalman Filter

A 6-DOF Kalman filter smooths pose estimates to reduce jitter:

- **State Vector**: `[x, y, z, pitch, yaw, roll]`
- **Process Noise**: 0.01 (system uncertainty)
- **Measurement Noise**: 0.1 (sensor uncertainty)
- **Performance Target**: < 5° standard deviation in rotation

### Tracking Loss Detection

Tracking loss is detected when the innovation (residual) exceeds 3 sigma:

```python
mahalanobis_distance = sqrt(innovation^T * S^-1 * innovation)
threshold = 3 * sqrt(state_dimensions)  # ≈ 7.35 for 6-DOF
tracking_lost = mahalanobis_distance > threshold
```

**Recovery**: Reset filter and reinitialize on next valid detection.

## Occlusion Handling

### Depth Testing

The renderer uses standard depth testing (z-buffer) to ensure correct occlusion:

- **Face geometry**: Rendered with depth test enabled
- **Lens geometry**: Transparent material with depth testing
- **Result**: Face occludes lenses naturally when in front

### Rendering Order

1. Clear depth buffer
2. Render frame geometry (opaque materials)
3. Render face mesh (from VTO system)
4. Render lens geometry (transparent, depth test enabled)

## Transform Matrix

### Composition

The 4×4 transformation matrix combines rotation, scale, and translation:

```
T = Translation × Rotation × Scale
```

### Components

1. **Translation**: Position frame at nose bridge landmark
2. **Rotation**: Orient frame based on face yaw/pitch (from nose bridge to nose tip vector)
3. **Scale**: Apply calibrated scale factor

### Coordinate System

- **Input**: MediaPipe normalized coordinates [0, 1] × image dimensions
- **Output**: Pixel coordinates aligned with camera image
- **Units**: Transform uses pixel space; convert to meters for GLB

## Performance Targets

| Platform | Target FPS | Latency |
|----------|-----------|---------|
| Desktop | 30+ | < 33ms |
| Mobile | 20+ | < 50ms |

### Optimization

- MediaPipe Face Mesh runs efficiently on CPU and GPU
- Kalman filter adds < 1ms per frame
- Transform computation: < 0.5ms per frame

## API Endpoints

### POST /api/vto/detect-face

**Input**: Image file (JPEG, PNG)

**Output**:
```json
{
  "face_detected": true,
  "ipd_pixels": 192.5,
  "face_width_pixels": 315.8,
  "mm_per_pixel": 0.327,
  "landmarks_count": 478,
  "image_width": 640,
  "image_height": 480
}
```

### POST /api/vto/calibrate

**Input**:
```json
{
  "ipd_pixels": 192.5,
  "image_width": 640,
  "image_height": 480,
  "frame_width_mm": 140.0
}
```

**Output**:
```json
{
  "scale_factor": 1.39,
  "mm_per_pixel": 0.327,
  "frame_width_pixels": 444.4,
  "calibration_method": "ipd_calibrated"
}
```

## Testing

### Unit Tests

- **Face Detector**: 8 tests covering detection, IPD, and face width measurement
- **Frame Scaler**: 9 tests covering scale computation and transform matrices
- **Integration**: 11 tests covering end-to-end pipeline and temporal smoothing

### Acceptance Criteria

1. ✓ IPD measurement within 5mm of ground truth (63mm ± 5mm)
2. ✓ Face width estimation within 15mm (140mm ± 15mm)
3. ✓ Multiple frame widths scale proportionally (< 1% error)
4. ✓ Temporal smoothing reduces jitter to < 5° standard deviation
5. ✓ Tracking loss detection triggers correctly (> 3σ threshold)
6. ✓ Occlusion rendering works (depth test enabled)

### Manual Testing

Use `scripts/test_vto_live.py` for interactive testing:

```bash
python scripts/test_vto_live.py --glb output/model.glb --frame-width 142.5
```

## Limitations

### Current Implementation

- **Single Face**: Only one face detected per frame
- **Frontal Poses**: Best accuracy within ±30° yaw/pitch
- **Lighting**: Requires adequate illumination
- **Camera**: Assumes standard webcam FOV (60-75°)

### Future Enhancements

- Multi-face support for group try-on
- Eye gaze tracking for realistic looking direction
- Expression-aware deformation
- Advanced occlusion with hair and hand detection

## References

- MediaPipe Face Mesh: https://google.github.io/mediapipe/solutions/face_mesh
- Average IPD: Dodgson, N. A. (2004). "Variation and extrema of human interpupillary distance"
- Kalman Filter: Welch & Bishop (2006). "An Introduction to the Kalman Filter"
