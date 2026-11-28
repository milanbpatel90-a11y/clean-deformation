"""Template-preserving mesh deformation for eyewear GLB assets."""

from __future__ import annotations



import numpy as np
import trimesh

from backend.models import LensContour, Measurements, TemplateDimensions

from backend.deformer.bridge_deformer import BridgeDeformer
from backend.deformer.constraints import ConstraintSolver
from backend.deformer.lens_deformer import LensDeformer
from backend.deformer.rim_deformer import RimDeformer, fit_calibrated_front, fit_outer_frame_width
from backend.deformer.temple_deformer import TempleDeformer
from backend.deformer.interface_geometry import bind_interfaces, fit_temple_length
from backend.deformer.continuous import apply_contours, ear_bend, adjust_brow_wall
from backend.deformer.symmetry import SymmetrySolver
from backend.deformer.smoother import MeshSmoother
from backend.deformer.quality_checker import QualityChecker, QualityReport
from backend.deformer.deformation_context import DeformationContext


class MeshDeformer:
    """Deform a professional template GLB using a modular stage pipeline."""

    def __init__(
        self,
        template_scene: trimesh.Scene,
        template_dims: TemplateDimensions,
        rim_pull_strength: float = 0.65,
        continuous: bool = False,
    ):
        self.template_scene = template_scene
        self.continuous = continuous
        self.template_dims = template_dims
        self.rim_pull_strength = float(np.clip(rim_pull_strength, 0.0, 1.0))

        self.stages = [
            RimDeformer(contour_strength=self.rim_pull_strength),
            BridgeDeformer(),
            TempleDeformer(),
            LensDeformer(),
            ConstraintSolver(),
            SymmetrySolver(),
            MeshSmoother(lam=0.5, mu=-0.53, iterations=12),
        ]
        self.quality_checker = QualityChecker()

    def deform(
        self,
        context: DeformationContext,
        lens_contour: LensContour | None = None,
    ) -> tuple[DeformationContext, QualityReport]:
        verified = context.descriptor.raw.get("verified_configurations")
        if verified and not self.continuous:
            if lens_contour is not None or not any(all(np.isclose(getattr(context.measurements,key),value,
                    rtol=0,atol=1e-6) for key,value in row.items()) for row in verified):
                raise ValueError("Unsupported parameter combination or custom contour for the calibrated template")
        for parameter, limits in context.descriptor.raw.get("safe_ranges", {}).items():
            value = getattr(context.measurements, parameter)
            if not limits[0] <= value <= limits[1]:
                raise ValueError(f"{parameter} outside calibrated range {limits}")
        dimensions = ("frame_width", "lens_width", "lens_height", "bridge_width", "temple_length",
                      "rim_thickness", "temple_curve_angle", "nose_pad_height", "nose_pad_angle", "nose_pad_distance")
        native = lens_contour is None and all(
            getattr(context.measurements, key) is None or
            np.isclose(getattr(context.measurements, key), getattr(self.template_dims, key), atol=1e-9, rtol=0)
            for key in dimensions
        )
        calibrated_front = context.descriptor.raw.get("front_parameterization") == "split_full_front_v1"
        native = native and context.measurements.ear_bend_delta == 0
        if not native and calibrated_front and (lens_contour is None or self.continuous):
            for key in ("rim_thickness", "nose_pad_height", "nose_pad_angle", "nose_pad_distance"):
                if self.continuous and key=="rim_thickness":
                    continue
                value = getattr(context.measurements, key)
                if value is not None and not np.isclose(value, getattr(self.template_dims, key)):
                    raise ValueError(f"Uncalibrated {key} change for {context.template_info.name}")
            if any(not np.isclose(getattr(context.measurements,key),getattr(self.template_dims,key),
                                  atol=1e-9,rtol=0) for key in
                   ("frame_width","lens_width","lens_height","bridge_width")):
                fit_calibrated_front(context)
            if lens_contour is not None:
                apply_contours(context,lens_contour)
            wall_delta=context.measurements.rim_thickness-self.template_dims.rim_thickness
            if self.continuous and abs(wall_delta)>1e-6:
                context.template_scene.metadata["brow_wall_targets_mm"]=adjust_brow_wall(context,wall_delta)
            for side in ("Left", "Right"):
                arm = context.mesh(side + "Temple")
                pivot = context.mesh(side + "Hinge").bounds.mean(axis=0)
                if context.measurements.ear_bend_delta:
                    ear_bend(arm,context.measurements.ear_bend_delta)
                if context.measurements.ear_bend_delta or not np.isclose(context.measurements.temple_length, self.template_dims.temple_length):
                    fit_temple_length(arm, context.measurements.temple_length,pivot)
                angle = context.measurements.temple_curve_angle - self.template_dims.temple_curve_angle
                if angle:
                    radians = np.deg2rad(angle if side == "Right" else -angle)
                    arm.apply_transform(trimesh.transformations.rotation_matrix(radians, [0, 1, 0], pivot))
        elif not native:
            for stage in self.stages:
                if isinstance(stage, RimDeformer):
                    stage.apply(context, lens_contour)
                else:
                    if isinstance(stage, ConstraintSolver):
                        fit_outer_frame_width(context)
                    stage.apply(context)
            fit_outer_frame_width(context)
        interfaces = context.descriptor.raw.get("interfaces", {})
        if "hinge_surfaces_mm" in context.descriptor.raw:
            interfaces = bind_interfaces(context, context.descriptor.raw["hinge_surfaces_mm"])
        self._refresh_normals(context)
        anchors = {}
        bindings = {"NoseBridge": ("Bridge", context.descriptor.bridge_center)}
        for side in ("left", "right"):
            hinge = context.descriptor.hinges[side]
            lens = context.descriptor.lens_planes[side]
            bindings[side.title() + "Hinge"] = (hinge.part, hinge.pivot)
            bindings[side.title() + "LensCenter"] = (lens.part, lens.origin)
        for key, (name, point) in bindings.items():
            original = context.original_vertices[name]
            idx = np.argmin(np.linalg.norm(original - point, axis=1))
            anchors[key] = (point + context.mesh(name).vertices[idx] - original[idx]).tolist()
        context.template_scene.metadata.update(
            interfaces=interfaces,
            actual_final_measurements={},
            landmarks_mm=anchors, requested_measurements=context.metadata["requested_measurements"],
            constrained_target_measurements=context.measurements.model_dump(mode="json"))
        quality = self.quality_checker.evaluate(context)
        return context, quality

    def _refresh_normals(self, context: DeformationContext) -> None:
        for geom in context.meshes.values():
            if hasattr(geom, "fix_normals"):
                geom.fix_normals()
            if hasattr(geom, "_cache"):
                geom._cache.clear()
