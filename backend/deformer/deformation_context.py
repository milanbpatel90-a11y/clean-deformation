"""Shared runtime container passed through topology-aware deformation stages."""

from __future__ import annotations

from backend.deformer.scene import deformation_meshes, prepare_template
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh

from backend.deformer.descriptor_loader import TemplateDescriptor
from backend.models import Measurements, TemplateInfo
from backend.template_matching.feature_extractor import EyewearFeatureSet


@dataclass
class DeformationContext:
    """Mutable runtime state for specialized deformer modules."""

    template_info: TemplateInfo
    template_scene: trimesh.Scene
    descriptor: TemplateDescriptor
    measurements: Measurements
    feature_set: EyewearFeatureSet | None = None
    materials: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Per-side in-plane warps (callables: (N,3) vertices -> (N,3)) published by RimDeformer so
    # later stages (lenses) move with the rim instead of being re-fitted to it.
    rim_warps: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.template_scene = prepare_template(self.template_scene, self.descriptor.raw)
        self.meshes = deformation_meshes(self.template_scene, self.descriptor.raw)
        if self.measurements is not None:
            self.metadata["requested_measurements"] = self.measurements.model_dump(mode="json")
            self.measurements = self.measurements.model_copy(deep=True)
        # Pristine (baked) template vertices, so stages can tell what has actually moved.
        self.original_vertices = {name: mesh.vertices.copy() for name, mesh in self.meshes.items()}
        if not self.materials:
            self.materials = {
                name: getattr(mesh.visual, "material", None)
                for name, mesh in self.meshes.items()
            }

    meshes: dict[str, trimesh.Trimesh] = field(init=False, default_factory=dict)
    original_vertices: dict[str, np.ndarray] = field(init=False, default_factory=dict)

    def mesh(self, name: str) -> trimesh.Trimesh:
        mesh = self.meshes.get(name)
        if mesh is None:
            raise KeyError(f"Mesh '{name}' not found in deformation context.")
        return mesh

    def vertex_group_meshes(self, group_name: str) -> list[trimesh.Trimesh]:
        parts = self.descriptor.vertex_groups.get(group_name, [])
        return [self.mesh(part) for part in parts]

    def update_metadata(self, **values: Any) -> None:
        self.metadata.update(values)
