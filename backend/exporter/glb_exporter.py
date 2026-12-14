"""Export deformed scene to GLB with metadata and anchors."""

from __future__ import annotations

import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import trimesh

from backend.models import ExportMetadata, Measurements
from backend.exporter.final_validation import validate_bytes


# Standard VTO anchor points (nose bridge, temple hinges)
ANCHOR_NAMES = ["NoseBridge", "LeftHinge", "RightHinge"]


class GLBExporter:
    """Export trimesh scene to GLB with embedded metadata."""

    def export(
        self,
        scene: trimesh.Scene,
        output_path: Path | str,
        measurements: Measurements,
        template_name: str,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        metadata = ExportMetadata(
            shape=measurements.shape.value,
            material=measurements.material.value,
            frame_width=measurements.frame_width,
            bridge_width=measurements.bridge_width,
            temple_length=measurements.temple_length,
            template_used=template_name,
            color=measurements.color,
        )

        export_scene = scene.copy()
        anchors = self._compute_anchors(scene, measurements)
        self._attach_metadata(export_scene, metadata, anchors)
        export_scene.apply_scale(0.001)
        export_scene.metadata.update(coordinate_units="m", measurement_units="mm", schema_version=1)
        data = export_scene.export(file_type="glb", include_normals=True)
        actual = validate_bytes(data, export_scene, measurements, scene.metadata.get("interfaces", {}))
        scene.metadata["actual_final_measurements"] = actual
        with NamedTemporaryFile(dir=output_path.parent, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
        try:
            temp.write_bytes(data)
            os.replace(temp, output_path)
        finally:
            temp.unlink(missing_ok=True)
        return output_path

    def _compute_anchors(self, scene, measurements):
        anchors = scene.metadata.get("landmarks_mm", {})
        required = ("NoseBridge", "LeftHinge", "RightHinge", "LeftLensCenter", "RightLensCenter")
        result = {}
        for key in required:
            value = np.asarray(anchors.get(key), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"Missing or invalid final landmark {key}")
            result[key] = (value * 0.001).tolist()
        return result

    def _attach_metadata(
        self,
        scene: trimesh.Scene,
        metadata: ExportMetadata,
        anchors: dict[str, list[float]],
    ) -> None:
        payload = {
            "defirmation": metadata.to_dict(),
            "anchors": anchors,
            "anchor_units": "m",
            "vto_approved": scene.metadata.get("vto_approved") is True,
        }
        scene.metadata = scene.metadata or {}
        scene.metadata["extras"] = payload

        # Also write sidecar JSON for non-GLB consumers
        scene.metadata.pop("landmarks_mm", None)
        scene.metadata["generator"] = "defirmation/1.0"

    def export_metadata_json(
        self,
        metadata: ExportMetadata,
        anchors: dict[str, list[float]],
        output_path: Path | str,
        scene=None,
    ) -> Path:
        output_path = Path(output_path)
        payload = {
            **metadata.to_dict(),
            "anchors": anchors,
            "anchor_units": "m",
            "vto_approved": scene is not None and scene.metadata.get("vto_approved") is True,
        }
        if scene is not None:
            for key in ("requested_measurements", "constrained_target_measurements", "actual_final_measurements"):
                payload[key] = scene.metadata[key]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return output_path
