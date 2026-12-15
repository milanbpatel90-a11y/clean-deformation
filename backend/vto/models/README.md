# MediaPipe Face Landmarker Model

## Production Deployment Requirement

The VTO face detection system requires the MediaPipe Face Landmarker model file to function in production.

## Model Download

**Model**: `face_landmarker.task` (~100MB)

**Source**: [MediaPipe Face Landmarker Models](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models)

**Direct Download Link**: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

## Installation

1. Download the model file from the link above
2. Place it in this directory as `face_landmarker.task`
3. Verify the file is accessible:

```bash
ls backend/vto/models/face_landmarker.task
```

## Alternative: Environment Variable

Instead of placing the model in this directory, you can set the `MEDIAPIPE_MODEL_PATH` environment variable:

```bash
export MEDIAPIPE_MODEL_PATH=/path/to/face_landmarker.task
```

## Testing Mode

For unit testing, the system gracefully handles missing model files by returning `None` for face detection. However, production deployments **must** provide the model file.

## Verification

Test that the model loads correctly:

```bash
python -c "from backend.vto.face_detector import FaceDetector; d = FaceDetector(model_path='backend/vto/models/face_landmarker.task'); print('✓ Model loaded successfully')"
```

## License

The MediaPipe Face Landmarker model is provided under the Apache 2.0 license. See https://github.com/google/mediapipe for details.
