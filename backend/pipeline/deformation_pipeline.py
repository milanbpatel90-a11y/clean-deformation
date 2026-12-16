"""End-to-end template deformation pipeline."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

from backend.classifier.shape_classifier import ShapeClassifier
from backend.deformer.engine import MeshDeformer
from backend.exporter.glb_exporter import GLBExporter
from backend.materials.pbr import apply_materials
from backend.measurement.extractor import MeasurementExtractor
from backend.models import ExportMetadata, Measurements, PipelineReport, StyleClassification
from backend.segmentation.segmenter import GlassesSegmenter
from backend.segmentation.anatomy_segmenter import AnatomySegmenter
from backend.segmentation.anatomy_schema import (
    ANATOMY_IDS,
    COMPONENT_NAMES,
    LEGACY_COMPONENT_NAMES,
    STATUS_AI_DETECTED,
    STATUS_GEOMETRY_PROPOSED,
    STATUS_UNAVAILABLE,
)
from backend.segmentation.multi_view import fuse_views
from backend.template_library.loader import TemplateLibrary
from backend.template_matching import FeatureExtractor, TemplateMatcher
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.deformation_context import DeformationContext
from backend.fusion.view_classifier import ViewClassifier
from backend.fusion.measurement_fuser import MeasurementFuser
from backend.fusion.opacity_detector import OpacityDetector


from backend.measurement.calibration import Calibration, apply_calibration, front_pixel_spans, fuse_front_spans, require_confirmation


class DeformationPipeline:
    """
    Full pipeline:
      Images → Segment → Classify → Measure → Features → Score Template → Deform → Material → GLB
    """

    def __init__(self, templates_dir: Path | None = None):
        self.segmenter = GlassesSegmenter()
        self.classifier = ShapeClassifier()
        self.measurer = MeasurementExtractor()
        self.library = TemplateLibrary(templates_dir)
        self.feature_extractor = FeatureExtractor()
        self.matcher = TemplateMatcher(self.library)
        self.exporter = GLBExporter()
        self.descriptor_loader = DescriptorLoader(self.library.templates_dir)
        self._anatomy_segmenter: AnatomySegmenter | None = None

    def _anatomy(self) -> AnatomySegmenter:
        if self._anatomy_segmenter is None:
            self._anatomy_segmenter = AnatomySegmenter(self.segmenter)
        return self._anatomy_segmenter

    @staticmethod
    def _mask_quality(mask, detections, name: str) -> float:
        """Evidence quality of one component mask.

        AI confidence dominates; mask area breaks ties. Returns -1 for
        missing/empty masks so they can never beat real evidence.
        """
        if mask is None or not np.any(mask):
            return -1.0
        area = float(cv2.countNonZero(mask))
        conf = max(
            (float(d.get("confidence") or 0.0) for d in detections or []
             if d.get("class_name") == name and d.get("confidence") is not None),
            default=0.0,
        )
        return conf * 1e6 + min(area, 1e6) / 1e6

    def _merge_anatomy_components(self, masks: dict, observation) -> dict:
        """Merge canonical anatomy masks into the legacy components dict.

        Deterministic evidence-based merge:
        - Anatomy masks for names absent from ``components`` are added.
        - An anatomy mask replaces a legacy mask only when its evidence
          quality (AI confidence, then area) is strictly higher; empty or
          lower-quality anatomy masks never overwrite valid evidence.
        - ``component_detections`` is kept consistent: entries describing a
          replaced mask are removed and anatomy provenance entries added.
        - Per-component provenance is recorded under ``anatomy_provenance``.
        """
        components = masks.setdefault("components", {})
        detections = masks.setdefault("component_detections", [])
        provenance = masks.setdefault("anatomy_provenance", {})

        def anatomy_quality(aid: int, mask) -> tuple[float, float | None, str]:
            conf = max(
                (float(d.get("confidence") or 0.0) for d in observation.detections
                 if d.get("annotation_id") == aid and d.get("provenance") == "ai"),
                default=None,
            )
            prov = STATUS_AI_DETECTED if aid in observation.ai_detected else STATUS_GEOMETRY_PROPOSED
            q = (conf or 0.0) * 1e6 + min(float(cv2.countNonZero(mask)), 1e6) / 1e6
            return q, conf, prov

        for aid, mask in observation.masks.items():
            name = LEGACY_COMPONENT_NAMES.get(aid)
            if not name or mask is None or not mask.any():
                continue
            aq, aconf, aprob = anatomy_quality(aid, mask)
            legacy_mask = components.get(name)
            legacy_dets = [d for d in detections if d.get("class_name") == name]
            lq = self._mask_quality(legacy_mask, legacy_dets, name)

            replaced = False
            if lq < 0 or aq > lq:
                components[name] = mask
                replaced = lq >= 0
                if replaced:
                    detections[:] = [d for d in detections if d.get("class_name") != name]
                x, y, w, h = cv2.boundingRect(mask)
                detections.append({
                    "class_name": name,
                    "confidence": aconf,
                    "bbox": [int(x), int(y), int(x + w), int(y + h)],
                    "source": "anatomy",
                    "annotation_id": aid,
                    "provenance": aprob,
                    "view": observation.view,
                })
            provenance[name] = {
                "annotation_id": aid,
                "provenance": aprob,
                "confidence": aconf,
                "view": observation.view,
                "replaced_legacy": replaced,
                "legacy_quality": lq,
                "anatomy_quality": aq,
            }
        return components

    def _anatomy_report(self, observations: list, fused=None, error: str | None = None,
                        rejected_views: list | None = None) -> dict:
        """Diagnostics for the canonical anatomy layer (schema vs detection)."""
        anat = self._anatomy_segmenter
        names = COMPONENT_NAMES

        def obs_summary(o):
            return {
                "view": o.view,
                "ai_detected": sorted(names.get(i, str(i)) for i in o.ai_detected),
                "geometry_proposed": sorted(names.get(i, str(i)) for i in o.geometry_proposed),
                "unavailable": sorted(names.get(i, str(i)) for i in o.unavailable),
                "unresolved": sorted(
                    names.get(i, str(i)) for i, s in o.component_status.items()
                    if s not in (STATUS_AI_DETECTED, STATUS_GEOMETRY_PROPOSED, STATUS_UNAVAILABLE)
                    and i not in o.masks
                ),
                "unpaired_evidence": sorted(o.unpaired_masks),
                "orientation_assumption": o.orientation_assumption,
                "requires_manual_review": o.requires_manual_review,
                "detections": len(o.detections),
            }

        return {
            "schema": "jigu-v2-11-component",
            "model_type": getattr(anat, "model_type", None),
            "checkpoint_classes": getattr(anat, "checkpoint_classes", []),
            "supports_full_v2_schema": bool(getattr(anat, "supports_full_v2", False)),
            "note": "supports_full_v2_schema describes class coverage only; "
                    "detection performance is reported per view below",
            "per_view": [obs_summary(o) for o in observations],
            "rejected_views": list(rejected_views or []),
            "fused": (
                {
                    "ai_detected": sorted(names.get(i, str(i)) for i in fused.ai_detected),
                    "geometry_proposed": sorted(names.get(i, str(i)) for i in fused.geometry_proposed),
                    "unavailable": sorted(names.get(i, str(i)) for i in fused.unavailable),
                    "unresolved": sorted(names.get(i, str(i)) for i in fused.unresolved),
                    "component_sources": {
                        names.get(int(k), str(k)): v for k, v in fused.component_sources.items()
                    },
                    "unpaired_evidence": fused.unpaired_evidence,
                }
                if fused is not None else None
            ),
            "error": error,
        }

    def _style_from_measurements(self, measurements: Measurements) -> StyleClassification:
        aspect_ratio = measurements.lens_width / max(measurements.lens_height, 1e-6)
        return StyleClassification(
            shape=measurements.shape,
            material=measurements.material,
            nose_pads=measurements.nose_pads,
            frame_family=self.classifier._infer_family(measurements.shape, aspect_ratio),
            rim_type=self.classifier._infer_rim_type(measurements.shape, measurements.material),
            bridge_type=self.classifier._infer_bridge_type(
                measurements.shape,
                measurements.material,
                measurements.nose_pads,
                aspect_ratio,
            ),
            lens_aspect_ratio=aspect_ratio,
            confidence=1.0,
            metrics={"source": "measurements"},
        )

    @staticmethod
    def _optimize_scene(scene: trimesh.Scene) -> trimesh.Scene:
        """Run non-destructive cleanup after deformation and material assignment."""
        for geom in scene.geometry.values():
            if not isinstance(geom, trimesh.Trimesh):
                continue
            if hasattr(geom, "fix_normals"):
                geom.fix_normals()
            geom._cache.clear()
        return scene

    @staticmethod
    def _imread(path: Path | str) -> np.ndarray | None:
        """Read common product-image formats from Windows-safe paths."""
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is not None:
            return image

        try:
            with Image.open(BytesIO(buf.tobytes())) as pil_image:
                rgb_image = pil_image.convert("RGB")
                return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    def inspect_front_measurements(self, path, calibration):
        image=self._imread(path)
        if image is None:
            raise ValueError("Unreadable front reference")
        masks=self.segmenter.segment(image)
        if not masks["front"].any():
            raise ValueError("No usable near-frontal eyewear mask")
        style=self.classifier.classify_style(image,masks["front"])
        measured,_=self.measurer.extract_from_images(image,mask=masks["front"],shape=style.shape,
                material=style.material,components=masks.get("components"),
                component_detections=masks.get("component_detections"))
        measured=apply_calibration(measured,calibration,front_pixel_spans(masks["front"],masks.get("components"),image))
        result=measured.model_dump(mode="json")
        result["reference"]={"width":image.shape[1],"height":image.shape[0],"family":style.shape,
            "focus_variance":float(cv2.Laplacian(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()),
            "boxes":{name:cv2.boundingRect(mask) for name,mask in masks.get("components",{}).items() if mask.any()},
            "production_template":None}
        return result

    def run_from_images(
        self,
        front_path: Path | str,
        side_path: Path | str | None = None,
        output_path: Path | str | None = None,
        color: str = "#d9a7a2",
        template_override: str | None = None,
        top_path: Path | str | None = None,
        known_frame_width_mm: float | None = None,
        calibration: Calibration | None = None,
    ) -> dict:
        front = self._imread(front_path)
        if front is None:
            raise ValueError(f"Cannot read front image: {front_path}")

        side = self._imread(side_path) if side_path else None
        top = self._imread(top_path) if top_path else None

        return self.run_from_arrays(front, side, output_path, color, template_override, top=top, known_frame_width_mm=known_frame_width_mm, calibration=calibration)

    def run_from_measurements(
        self,
        measurements: Measurements,
        output_path: Path | str,
        template_name: str | None = None,
        strict_validation: bool = False,
    ) -> dict:
        style = self._style_from_measurements(measurements)
        features = self.feature_extractor.from_measurements(measurements, style)
        match = self.matcher.match(features, template_name, measurements=measurements)
        template_info = match.best.template
        template_name = template_info.name

        scene = trimesh.load(template_info.glb_path, force="scene")
        
        descriptor = self.descriptor_loader.load(template_name, measurements=measurements, template_info=template_info)
        ctx = DeformationContext(
            template_info=template_info,
            template_scene=scene,
            descriptor=descriptor,
            measurements=measurements,
        )
        rim_pull = self.library.rim_pull_strength(template_name)
        deformer = MeshDeformer(scene, template_info.dimensions, rim_pull_strength=rim_pull,
                                continuous="verified_configurations" not in descriptor.raw)
        deformed_ctx, quality = deformer.deform(ctx)
        if not quality.passed:
            raise ValueError("Geometry validation failed: " + ", ".join(quality.warnings))
        deformed = deformed_ctx.template_scene
        deformed = apply_materials(deformed, measurements)

        out = Path(output_path)
        self.exporter.export(deformed, out, measurements, template_name)

        meta_path = out.with_suffix(".metadata.json")
        anchors = self.exporter._compute_anchors(deformed, measurements)

        metadata = ExportMetadata(
            shape=measurements.shape.value,
            material=measurements.material.value,
            frame_width=measurements.frame_width,
            bridge_width=measurements.bridge_width,
            temple_length=measurements.temple_length,
            template_used=template_name,
            color=measurements.color,
        )
        self.exporter.export_metadata_json(metadata, anchors, meta_path, scene=deformed)

        return {
            "output_glb": str(out),
            "metadata_json": str(meta_path),
            "measurement_source": "merchant_provided",
            "measurements": measurements.model_dump(),
            "template": template_name,
            "features": features.model_dump(mode="json"),
            "template_selection": {
                "reason": match.best.reason,
                "score": match.best.score,
                "breakdown": match.best.breakdown,
                "top_candidates": [
                    {"template": candidate.template.name, "score": candidate.score, "reason": candidate.reason}
                    for candidate in match.candidates[:3]
                ],
            },
            "scale_factors": self._scale_summary(measurements, template_info.dimensions),
        }

    def run_from_arrays(
        self,
        front: np.ndarray,
        side: np.ndarray | None = None,
        output_path: Path | str | None = None,
        color: str = "#d9a7a2",
        template_override: str | None = None,
        top: np.ndarray | None = None,
        known_frame_width_mm: float | None = None,
        calibration: Calibration | None = None,
    ) -> dict:
        report = PipelineReport()

        s1 = report.add("YOLO Segmentation")
        t = s1.start()
        yolo_results = self.segmenter.infer(front)
        masks = self.segmenter.segment(front, results=yolo_results)
        if not np.any(masks["front"]):
            raise ValueError("No eyewear detected in the front image; provide a clear front view")
        anatomy_obs = None
        anatomy_error = None
        try:
            anatomy_obs = self._anatomy().segment_anatomy(front, view="front", results=yolo_results)
            self._merge_anatomy_components(masks, anatomy_obs)
        except Exception as exc:  # anatomy layer must never break the base pipeline
            anatomy_error = f"{type(exc).__name__}: {exc}"
        anatomy_report = self._anatomy_report(
            [anatomy_obs] if anatomy_obs is not None else [], error=anatomy_error)
        s1.finish(t, model=masks.get("model_type", "unknown"), detections=masks.get("detections", 0),
                  anatomy=anatomy_report)

        s2 = report.add("Shape Classification")
        t = s2.start()
        style = self.classifier.classify_style(front, masks["front"])
        s2.finish(
            t,
            shape=style.shape.value,
            material=style.material.value,
            frame_family=style.frame_family.value,
            rim_type=style.rim_type.value,
            bridge_type=style.bridge_type.value,
            lens_aspect_ratio=style.lens_aspect_ratio,
            confidence=style.confidence,
            metrics=style.metrics,
        )

        s3 = report.add("Measurement Extraction")
        t = s3.start()
        measurements, lens_contour = self.measurer.extract_from_images(
            front,
            side,
            masks["front"],
            style.shape,
            style.material,
            style.nose_pads,
            color,
            top=top,
            known_frame_width_mm=known_frame_width_mm,
            components=masks.get("components"), component_detections=masks.get("component_detections"),
        )
        measurements = apply_calibration(measurements, Calibration.with_frame_reference(calibration,known_frame_width_mm),
                                         front_pixel_spans(masks["front"], masks.get("components"),front))
        require_confirmation(measurements)
        s3.finish(
            t,
            frame_width=measurements.frame_width,
            lens=f"{measurements.lens_width}×{measurements.lens_height}mm",
            bridge=measurements.bridge_width,
            temple=measurements.temple_length,
            rim_thickness=measurements.rim_thickness,
        )

        s4 = report.add("Feature Extraction")
        t = s4.start()
        features = self.feature_extractor.extract(masks["front"], measurements, style, top=top)
        s4.finish(t, **features.model_dump(mode="json"))

        s5 = report.add("Template Scoring")
        t = s5.start()
        match = self.matcher.match(features, template_override, measurements=measurements)
        template_info = match.best.template
        template_name = template_info.name
        s5.finish(
            t,
            template=template_name,
            score=match.best.score,
            reason=match.best.reason,
            breakdown=match.best.breakdown,
            top_candidates=[
                {"template": candidate.template.name, "score": candidate.score, "reason": candidate.reason}
                for candidate in match.candidates[:3]
            ],
        )

        s6 = report.add("Template Deformation")
        t = s6.start()
        scene = trimesh.load(template_info.glb_path, force="scene")
        descriptor = self.descriptor_loader.load(template_name, measurements=measurements, template_info=template_info)
        ctx = DeformationContext(
            template_info=template_info,
            template_scene=scene,
            descriptor=descriptor,
            measurements=measurements,
        )
        rim_pull = self.library.rim_pull_strength(template_name)
        deformer = MeshDeformer(scene, template_info.dimensions, rim_pull_strength=rim_pull,
                                continuous="verified_configurations" not in descriptor.raw)
        deformed_ctx, quality = deformer.deform(ctx, None if descriptor.raw.get("hinge_surfaces_mm") else lens_contour)
        if not quality.passed:
            raise ValueError("Geometry validation failed: " + ", ".join(quality.warnings))
        deformed = deformed_ctx.template_scene
        s6.finish(
            t,
            rim_pull_strength=rim_pull,
            deformation_mode="template_vertex_groups",
            contour_used=False,
            scale_factors=self._scale_summary(measurements, template_info.dimensions),
        )

        s7 = report.add("Texture Mapping")
        t = s7.start()
        deformed = apply_materials(deformed, measurements)
        frame_parts = [name for name in deformed.geometry if name not in {"LeftLens", "RightLens"}]
        s7.finish(
            t,
            material=measurements.material.value,
            color=measurements.color,
            frame_parts=frame_parts,
            lens_parts=["LeftLens", "RightLens"],
        )

        s8 = report.add("Mesh Quality Optimization")
        t = s8.start()
        deformed = self._optimize_scene(deformed)
        s8.finish(t, preserved_topology=True, preserved_materials=True)

        s9 = report.add("GLB Export")
        t = s9.start()
        if output_path is None:
            output_path = Path("output") / f"{template_name}_deformed.glb"
        out = Path(output_path)

        self.exporter.export(deformed, out, measurements, template_name)
        meta_path = out.with_suffix(".metadata.json")
        anchors = self.exporter._compute_anchors(deformed, measurements)

        metadata = ExportMetadata(
            shape=measurements.shape.value,
            material=measurements.material.value,
            frame_width=measurements.frame_width,
            bridge_width=measurements.bridge_width,
            temple_length=measurements.temple_length,
            template_used=template_name,
            color=measurements.color,
        )
        self.exporter.export_metadata_json(metadata, anchors, meta_path, scene=deformed)
        s9.finish(t, output=str(out), size_kb=round(out.stat().st_size / 1024, 1))

        return {
            "output_glb": str(out),
            "metadata_json": str(meta_path),
            "measurement_source": "front_width_calibrated" if known_frame_width_mm else "estimated_from_uncalibrated_images",
            "measurement_evidence": measurements.measurement_evidence,
            "measurements": measurements.model_dump(),
            "template": template_name,
            "features": features.model_dump(mode="json"),
            "template_selection": {
                "reason": match.best.reason,
                "score": match.best.score,
                "breakdown": match.best.breakdown,
                "top_candidates": [
                    {"template": candidate.template.name, "score": candidate.score, "reason": candidate.reason}
                    for candidate in match.candidates[:3]
                ],
            },
            "scale_factors": self._scale_summary(measurements, template_info.dimensions),
            "lens_contour": lens_contour.model_dump(),
            "anatomy": anatomy_report,
            "pipeline": report.to_dict(),
        }

    def run_from_multiple_images(
        self,
        image_paths: list[Path | str],
        output_path: Path | str | None = None,
        color: str = "#d9a7a2",
        template_override: str | None = None,
        return_quality: bool = False,
        known_frame_width_mm: float | None = None,
        calibration: Calibration | None = None,
        review_observer=None,
        view_roles: list[str] | None = None,
    ) -> dict:
        """
        Run the full pipeline on 4-6 images:
        1. Read and segment all images.
        2. Classify each view (front, side, top, perspective).
        3. Extract measurements and contours from each view.
        4. Fuse the measurements.
        5. Detect lens opacity & dominant color from the front view's lens region.
        6. Apply template deformation and material mapping using the fused measurements.
        """
        report = PipelineReport()
        s1 = report.add("Multi-View Classification and Extraction")
        t = s1.start()
        
        view_classifier = ViewClassifier()
        fuser = MeasurementFuser()
        opacity_detector = OpacityDetector()
        
        extracted_views = []
        front_image = None
        front_observations = []
        front_lens_contour = None
        anatomy_observations = []
        rejected_views = []
        anatomy_errors = []

        if view_roles is not None:
            if (len(view_roles) != len(image_paths) or 'front' not in view_roles
                    or any(v not in {'front','side','top','folded','perspective'} for v in view_roles)):
                raise ValueError("Expected one valid role per photo including a front")
        for index,path in enumerate(image_paths):
            img = self._imread(path)
            if img is None:
                rejected_views.append({"path": str(path), "reason": "unreadable_image"})
                continue

            # One YOLO inference per accepted photo feeds both the legacy
            # segmenter and the canonical anatomy layer.
            yolo_results = self.segmenter.infer(img)
            masks = self.segmenter.segment(img, results=yolo_results)
            if not np.any(masks["front"]):
                rejected_views.append({"path": str(path), "reason": "no_foreground_mask"})
                continue
            view_type = (view_roles[index] if view_roles is not None
                         else view_classifier.classify_view(img, masks["front"]))

            anatomy_obs = None
            try:
                anatomy_obs = self._anatomy().segment_anatomy(img, view=view_type, results=yolo_results)
                self._merge_anatomy_components(masks, anatomy_obs)
                anatomy_observations.append(anatomy_obs)
            except Exception as exc:  # anatomy layer must never break the base pipeline
                anatomy_errors.append({
                    "path": str(path), "view": view_type,
                    "error": f"{type(exc).__name__}: {exc}",
                })

            style = self.classifier.classify_style(img, masks["front"])
            measurements, lens_contour = self.measurer.extract_from_images(
                img,
                side=img if view_type == "side" else None,
                top=img if view_type == "top" else None,
                known_frame_width_mm=known_frame_width_mm if view_type == "front" else None,
                components=masks.get("components"), component_detections=masks.get("component_detections"),
                mask=masks["front"],
                shape=style.shape,
                material=style.material,
                nose_pads=style.nose_pads,
                color=color,
            )
            
            extracted_views.append((view_type, measurements))
            
            if view_type == "front":
                front_observations.append(front_pixel_spans(masks["front"], masks.get("components"),img))
            if view_type == "front" and front_image is None:
                front_image = img
                front_lens_contour = lens_contour
                
        if not extracted_views:
            raise ValueError("No valid images could be processed")
            
        if front_image is None:
            raise ValueError("A front-facing reference image is required to estimate the lens and bridge dimensions")

        # Fuse measurements
        fused_measurements = fuser.fuse(extracted_views)
        if known_frame_width_mm is not None:
            fused_measurements.frame_width = known_frame_width_mm
        view_types = {view for view, _ in extracted_views}
        measurement_evidence = {view: [m.measurement_evidence for v, m in extracted_views if v == view]
                                for view in sorted(view_types)}

        references=Calibration.with_frame_reference(calibration,known_frame_width_mm)
        fused_measurements = apply_calibration(fused_measurements, references, fuse_front_spans(front_observations,references))
        if review_observer is not None:
            review_observer(fused_measurements.model_dump(mode="json"), [v for v,_ in extracted_views])
        require_confirmation(fused_measurements)

        # Detect lens opacity and dominant color
        lens_opacity, lens_color = opacity_detector.detect(front_image, front_lens_contour)
        fused_measurements.lens_color = lens_color
        fused_measurements.lens_opacity = lens_opacity
        
        fused_anatomy = fuse_views(anatomy_observations, rejected_views=rejected_views)
        anatomy_report = self._anatomy_report(
            anatomy_observations, fused=fused_anatomy, rejected_views=rejected_views,
            error="; ".join(f"{e['path']}: {e['error']}" for e in anatomy_errors) or None,
        )
        anatomy_report["anatomy_errors"] = anatomy_errors

        s1.finish(t, views=[v[0] for v in extracted_views], anatomy=anatomy_report)
        
        # Run template selection, deformation, material mapping, and export
        s2 = report.add("Template Scoring")
        t = s2.start()
        
        style = self._style_from_measurements(fused_measurements)
        features = self.feature_extractor.from_measurements(fused_measurements, style)
        match = self.matcher.match(features, template_override, measurements=fused_measurements)
        template_info = match.best.template
        template_name = template_info.name
        s2.finish(
            t,
            template=template_name,
            score=match.best.score,
            reason=match.best.reason,
            breakdown=match.best.breakdown,
            top_candidates=[
                {"template": candidate.template.name, "score": candidate.score, "reason": candidate.reason}
                for candidate in match.candidates[:3]
            ],
        )

        s3 = report.add("Template Deformation")
        t = s3.start()
        scene = trimesh.load(template_info.glb_path, force="scene")
        descriptor = self.descriptor_loader.load(template_name, measurements=fused_measurements, template_info=template_info)
        ctx = DeformationContext(
            template_info=template_info,
            template_scene=scene,
            descriptor=descriptor,
            measurements=fused_measurements,
        )
        rim_pull = self.library.rim_pull_strength(template_name)
        deformer = MeshDeformer(scene, template_info.dimensions, rim_pull_strength=rim_pull,
                                continuous="verified_configurations" not in descriptor.raw)
        deformed_ctx, quality = deformer.deform(ctx, None if descriptor.raw.get("hinge_surfaces_mm") else front_lens_contour)
        if not quality.passed:
            raise ValueError("Geometry validation failed: " + ", ".join(quality.warnings))
        deformed = deformed_ctx.template_scene

        s3.finish(
            t,
            rim_pull_strength=rim_pull,
            deformation_mode="template_vertex_groups",
            scale_factors=self._scale_summary(fused_measurements, template_info.dimensions),
        )

        s4 = report.add("Texture Mapping")
        t = s4.start()
        deformed = apply_materials(deformed, fused_measurements)
        frame_parts = [name for name in deformed.geometry if name not in {"LeftLens", "RightLens"}]
        s4.finish(
            t,
            material=fused_measurements.material.value,
            color=fused_measurements.color,
            lens_color=fused_measurements.lens_color,
            lens_opacity=fused_measurements.lens_opacity,
            frame_parts=frame_parts,
            lens_parts=["LeftLens", "RightLens"],
        )

        s5 = report.add("Mesh Quality Optimization")
        t = s5.start()
        deformed = self._optimize_scene(deformed)
        s5.finish(t, preserved_topology=True, preserved_materials=True)

        s6 = report.add("GLB Export")
        t = s6.start()
        if output_path is None:
            output_path = Path("output") / f"{template_name}_deformed.glb"
        out = Path(output_path)

        self.exporter.export(deformed, out, fused_measurements, template_name)
        meta_path = out.with_suffix(".metadata.json")
        anchors = self.exporter._compute_anchors(deformed, fused_measurements)

        metadata = ExportMetadata(
            shape=fused_measurements.shape.value,
            material=fused_measurements.material.value,
            frame_width=fused_measurements.frame_width,
            bridge_width=fused_measurements.bridge_width,
            temple_length=fused_measurements.temple_length,
            template_used=template_name,
            color=fused_measurements.color,
            lens_color=fused_measurements.lens_color,
            lens_opacity=fused_measurements.lens_opacity,
        )
        self.exporter.export_metadata_json(metadata, anchors, meta_path, scene=deformed)
        s6.finish(t, output=str(out), size_kb=round(out.stat().st_size / 1024, 1))

        result = {
            "output_glb": str(out),
            "metadata_json": str(meta_path),
            "measurement_source": "front_width_calibrated" if known_frame_width_mm else "estimated_from_uncalibrated_views",
            "measurement_evidence": measurement_evidence,
            "measurements": fused_measurements.model_dump(),
            "template": template_name,
            "features": features.model_dump(mode="json"),
            "scale_factors": self._scale_summary(fused_measurements, template_info.dimensions),
            "lens_contour": front_lens_contour.model_dump(),
            "anatomy": anatomy_report,
            "pipeline": report.to_dict(),
        }
        if return_quality:
            result["quality"] = quality.to_dict()
        return result

    def _scale_summary(self, m: Measurements, t) -> dict:
        return {
            "frame_x": round(m.frame_width / t.frame_width, 4),
            "lens_x": round(m.lens_width / t.lens_width, 4),
            "lens_y": round(m.lens_height / t.lens_height, 4),
            "bridge_x": round(m.bridge_width / t.bridge_width, 4),
            "temple_length": round(m.temple_length / t.temple_length, 4),
        }
