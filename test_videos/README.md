# Test Videos Directory

This directory contains sample videos for integration testing of the video-to-GLB pipeline.

## Purpose

Integration tests use these videos to validate:
- Video frame extraction
- Multi-view measurement fusion
- Calibration data handling
- Temporal consistency
- Frame quality assessment

## Required Video Properties

### Format
- **Container**: MP4 or MOV
- **Resolution**: 720p or higher (1280x720 minimum)
- **Duration**: 5-10 seconds per video
- **Frame rate**: 24-30 fps

### Content Requirements
- **Well-lit**: Consistent, diffuse lighting
- **Product turntable**: Smooth 180-360° rotation
- **Clean background**: Minimal distractions
- **Sharp focus**: Product in focus throughout
- **Minimal motion blur**: Smooth rotation without judder

### Views Needed
- **Front view**: Clear frontal shot (0°)
- **Side view**: 90° profile shot
- **Optional top view**: Overhead shot for temple curve

## Calibration Data

Each test video should have an accompanying JSON file with calibration data:

```json
{
  "video_id": "sample_video_001",
  "product_name": "Metal Aviator - 142mm",
  "calibration": {
    "known_frame_width_mm": 142.5,
    "known_lens_width_mm": 52.0,
    "known_bridge_width_mm": 18.0,
    "known_temple_length_mm": 140.0,
    "source": "merchant_specification",
    "confirmed": true
  },
  "frame_annotations": {
    "front_frames": [15, 16, 17, 18],
    "side_frames": [45, 46, 47],
    "top_frames": [75, 76]
  },
  "notes": "Product turntable, 360° rotation in 10 seconds"
}
```

## Expected Test Videos

The integration test suite expects:
1. **video_001_calibrated.mp4** - Video with merchant calibration data
2. **video_002_uncalibrated.mp4** - Video without calibration (estimation test)
3. **video_003_low_quality.mp4** - Low quality video (rejection test)

## Usage in Tests

```python
# In tests/integration/test_video_to_glb.py
def test_video_processing():
    video_path = Path("test_videos/video_001_calibrated.mp4")
    calibration_path = Path("test_videos/video_001_calibrated_cal.json")
    
    # Load calibration
    with open(calibration_path) as f:
        cal_data = json.load(f)
    
    # Process video
    result = pipeline.process_video(video_path, calibration=cal_data["calibration"])
```

## Data Authorization

- **Authorized for testing**: All video content must be authorized for use
- **No IP issues**: Confirm rights to use product videos
- **Privacy compliant**: No personally identifiable information in videos

## Adding New Test Videos

1. Record or obtain authorized product video
2. Verify video meets quality requirements
3. Create calibration JSON file
4. Place both files in this directory
5. Update integration tests to include new video
6. Run tests: `pytest tests/integration/test_video_to_glb.py -v`

## Current Status

⚠️ **No test videos currently available**

Integration tests will skip video-specific tests until sample videos are added.

To contribute test videos, ensure they meet the requirements above and have proper authorization.
