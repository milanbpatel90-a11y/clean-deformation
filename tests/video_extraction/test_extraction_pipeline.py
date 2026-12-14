from __future__ import annotations

import gc
import weakref

import numpy as np

from backend.video_extraction import extraction_pipeline as pipeline_module
from backend.video_extraction.extraction_pipeline import VideoExtractionPipeline
from backend.video_extraction.schemas import (
    CalibrationStatus,
    DetectionResult,
    MeasurementsBundle,
    QualityMetrics,
    SelectedFrame,
    VideoMetadata,
    ViewLabel,
)
from backend.video_extraction.frame_extractor import RawFrame


def test_unselected_candidate_images_are_released_before_segmentation(monkeypatch, tmp_path):
    images = [np.full((16, 16, 3), value, dtype=np.uint8) for value in (10, 20, 30)]
    image_refs = [weakref.ref(image) for image in images]
    raw_frames = [RawFrame(index, float(index), image) for index, image in enumerate(images)]
    images.clear()

    class Detector:
        def detect(self, frame, settings):
            mask = np.ones(frame.shape[:2], dtype=np.uint8)
            return DetectionResult(detected=True, confidence=0.9), mask, {"frame": mask}

    class MeasurementPreprocessor:
        def build(self, frames_with_masks, calibration=None):
            assert len(frames_with_masks) == 1
            return MeasurementsBundle(calibration_status=CalibrationStatus.ESTIMATED)

    monkeypatch.setattr(pipeline_module, "probe_video", lambda *args: VideoMetadata(
        width=16, height=16, fps=1, frame_count=3, duration_sec=3
    ))
    monkeypatch.setattr(pipeline_module, "extract_candidate_frames", lambda *args: raw_frames)
    monkeypatch.setattr(pipeline_module, "analyze_frame", lambda *args: QualityMetrics(
        sharpness_score=100, is_blurry=False, dark_fraction=0, bright_fraction=0,
        exposure_ok=True, glare_fraction=0, glare_ok=True, overall_quality=90,
    ))
    monkeypatch.setattr(
        "backend.video_extraction.view_classifier.classify_frame",
        lambda *args: (ViewLabel.FRONT, 0.9),
    )
    monkeypatch.setattr(
        VideoExtractionPipeline,
        "_deduplicate_within_views",
        staticmethod(lambda candidates: candidates),
    )
    monkeypatch.setattr(
        pipeline_module,
        "select_best_per_view",
        lambda candidates, settings: {ViewLabel.FRONT: [candidates[0]]},
    )

    def persist_selected_frame(**kwargs):
        gc.collect()
        assert image_refs[1]() is None
        assert image_refs[2]() is None
        return SelectedFrame(
            frame_index=kwargs["frame_index"],
            timestamp_sec=kwargs["timestamp_sec"],
            view=kwargs["view"],
            view_confidence=kwargs["view_confidence"],
            composite_score=kwargs["composite_score"],
            image_path="extracted/front_0.png",
            detection=kwargs["detection"],
        )

    monkeypatch.setattr(pipeline_module, "persist_selected_frame", persist_selected_frame)
    monkeypatch.setattr(VideoExtractionPipeline, "_write_reports", staticmethod(lambda *args: None))

    pipeline = VideoExtractionPipeline(detector=Detector())
    pipeline.measurement_preprocessor = MeasurementPreprocessor()
    result = pipeline.run("job", tmp_path / "input.mp4", storage=None)

    assert [frame.frame_index for frame in result.selected_frames] == [0]
