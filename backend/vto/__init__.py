"""Virtual try-on (VTO) components for physically consistent eyewear rendering."""

from .face_detector import FaceDetector
from .frame_scaler import FrameScaler
from .temporal_smoother import TemporalSmoother

__all__ = ["FaceDetector", "FrameScaler", "TemporalSmoother"]
