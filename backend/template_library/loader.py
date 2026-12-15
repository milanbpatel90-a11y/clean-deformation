"""Template library loader for metadata-driven eyewear retrieval."""

from __future__ import annotations

import hashlib
import re
import json
from pathlib import Path

from backend.template_library.contract import read_bundle
from backend.models import (
    BridgeType,
    FrameFamily,
    FrameMaterial,
    FrameShape,
    RimType,
    TemplateDimensions,
    TemplateInfo,
    TemplateProfile,
)

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"


class TemplateLibrary:
    """Load template metadata and resolve the backing GLB for deformation."""

    def __init__(self, templates_dir: Path | None = None):
        self.templates_dir = templates_dir or TEMPLATES_DIR

    _NON_TEMPLATE_STEMS = {"templates", "registry"}

    def list_templates(self) -> list[str]:
        names: list[str] = []
        for path in self.templates_dir.glob("*.json"):
            if path.stem in self._NON_TEMPLATE_STEMS:
                continue
            try:
                with open(path, encoding="utf-8") as handle:
                    data = json.load(handle)
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(data, dict) or "dimensions" not in data:
                continue
            # Skip placeholder metadata that only points at another template's GLB
            if data.get("placeholder") is True:
                continue
            names.append(path.stem)
        return sorted(names)

    def load(self, name: str) -> TemplateInfo:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid template ID")

        bundle = self.templates_dir / "production" / name
        bundled = bundle.is_dir()
        if bundled:
            read_bundle(bundle)
        meta_path = bundle / "metadata.json" if bundled else self.templates_dir / f"{name}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Template metadata not found: {meta_path}")

        with open(meta_path, encoding="utf-8") as handle:
            data = json.load(handle)

        dims = TemplateDimensions(**data["dimensions"])
        shape = FrameShape(data["shape"])
        material = self._coerce_material(data["material"])
        source_glb = data.get("glb_file", f"{name}.glb")
        if data.get("placeholder") or data["name"] != name or source_glb != ("template.glb" if bundled else f"{name}.glb"):
            raise ValueError(f"Template metadata does not identify its own geometry: {name}")
        resolved_glb = meta_path.parent / source_glb
        if not resolved_glb.is_file():
            raise FileNotFoundError(f"Missing template geometry: {resolved_glb}")
        fallback_glb = None
        profile = self._build_profile(name, data, shape, material, dims, source_glb, fallback_glb)

        info = TemplateInfo(
            name=data["name"],
            shape=shape,
            material=material,
            glb_path=str(resolved_glb),
            dimensions=dims,
            parts=data["parts"],
            profile=profile,
        )
        return info

    def glb_path(self, name: str) -> Path:
        return Path(self.load(name).glb_path)

    def rim_pull_strength(self, name: str) -> float:
        meta_path = self.templates_dir / f"{name}.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as handle:
                data = json.load(handle)
            if "rim_pull_strength" in data:
                return float(data["rim_pull_strength"])
        return 0.65

    def production_names(self):
        registry = json.loads((self.templates_dir / "registry.json").read_text(encoding="utf-8"))
        if not isinstance(registry, list) or len({row["name"] for row in registry}) != len(registry):
            raise ValueError("Invalid registry or duplicate template ID")
        names = []
        for entry in sorted(registry, key=lambda item: item.get("priority", 100)):
            if entry.get("state") != "production":
                continue
            name = entry["name"]
            info = self.load(name)
            bundle = self.templates_dir / "production" / name
            if not bundle.is_dir() or read_bundle(bundle)["state"] != "production":
                raise ValueError(f"Missing approved bundle for {name}")
            descriptor = bundle / "descriptor.json"
            if entry.get("schema_version") != 1 or not entry.get("license"):
                raise ValueError(f"Missing production certification for {name}")
            approval = entry.get("commercial_approval", {})
            evidence = bundle / "rights-evidence"
            if (not approval.get("rights_holder") or not approval.get("reviewer")
                    or not all(approval.get(key) is True for key in
                               ("commercial_use", "modification", "redistribution", "saas_use"))
                    or not evidence.is_file()
                    or hashlib.sha256(evidence.read_bytes()).hexdigest() != approval.get("evidence_sha256")
                    or not all(entry.get(key) is True for key in
                               ("technical_certification", "real_product_validation", "vto_validation"))):
                raise ValueError(f"Missing rights evidence or release validation for {name}")
            for path, key in [(Path(info.glb_path), "geometry_sha256"), (descriptor, "descriptor_sha256"),
                              (bundle / "metadata.json", "metadata_sha256")]:
                if hashlib.sha256(path.read_bytes()).hexdigest() != entry.get(key):
                    raise ValueError(f"Stale certification for {path.name}")
            spec = json.loads(descriptor.read_text(encoding="utf-8"))
            required = {"frame_width", "lens_width", "lens_height", "bridge_width", "temple_length"}
            if (spec.get("geometry_units") != "m" or spec.get("template_name") != name
                    or spec.get("source_sha256") != entry["geometry_sha256"]
                    or not required.issubset(spec.get("safe_ranges", {}))
                    or set(spec.get("hinge_surfaces_mm", spec.get("interfaces", {}))) != {"Left", "Right"}
                    or not entry.get("geometry_version") or not entry.get("validation_passed")):
                raise ValueError(f"Incomplete production contract for {name}")
            names.append(name)
        return names

    def validate_template_completeness(self, name: str) -> dict[str, bool]:
        """Validate that a template bundle has all required fields for certification."""
        bundle = self.templates_dir / "production" / name
        if not bundle.is_dir():
            return {"complete": False, "error": "Template bundle directory not found"}
        
        results = {"complete": True}
        
        # Check descriptor.json
        descriptor_path = bundle / "descriptor.json"
        if not descriptor_path.exists():
            results["descriptor_exists"] = False
            results["complete"] = False
        else:
            try:
                with open(descriptor_path, encoding="utf-8") as f:
                    descriptor = json.load(f)
                
                required_fields = ["hinges", "bridge", "rim_loops", "vertex_groups", "hinge_surfaces_mm"]
                results["descriptor_has_required_fields"] = all(field in descriptor for field in required_fields)
                
                # Check hinge_surfaces_mm has Left and Right
                if "hinge_surfaces_mm" in descriptor:
                    hinge_sides = set(descriptor["hinge_surfaces_mm"].keys())
                    results["hinge_surfaces_complete"] = hinge_sides == {"Left", "Right"}
                else:
                    results["hinge_surfaces_complete"] = False
                
                # Check verified_configurations
                verified_configs = descriptor.get("verified_configurations", [])
                results["has_verified_configurations"] = len(verified_configs) >= 10
                results["verified_configuration_count"] = len(verified_configs)
                
                # Check safe_ranges
                safe_ranges = descriptor.get("safe_ranges", {})
                results["has_safe_ranges"] = len(safe_ranges) >= 5
                results["safe_ranges_parameters"] = list(safe_ranges.keys())
                
                if not all([results.get("descriptor_has_required_fields", False),
                           results.get("hinge_surfaces_complete", False),
                           results.get("has_verified_configurations", False),
                           results.get("has_safe_ranges", False)]):
                    results["complete"] = False
                    
            except (json.JSONDecodeError, OSError) as e:
                results["descriptor_valid"] = False
                results["descriptor_error"] = str(e)
                results["complete"] = False
        
        # Check metadata.json
        metadata_path = bundle / "metadata.json"
        if not metadata_path.exists():
            results["metadata_exists"] = False
            results["complete"] = False
        else:
            try:
                with open(metadata_path, encoding="utf-8") as f:
                    metadata = json.load(f)
                
                results["metadata_has_dimensions"] = "dimensions" in metadata
                if "dimensions" in metadata:
                    dims = metadata["dimensions"]
                    required_dims = ["frame_width", "lens_width", "lens_height", "bridge_width", "temple_length"]
                    results["metadata_dimensions_complete"] = all(dim in dims for dim in required_dims)
                else:
                    results["metadata_dimensions_complete"] = False
                
                results["metadata_has_constraints"] = "constraints" in descriptor if descriptor_path.exists() else False
                
                if not all([results.get("metadata_has_dimensions", False),
                           results.get("metadata_dimensions_complete", False)]):
                    results["complete"] = False
                    
            except (json.JSONDecodeError, OSError) as e:
                results["metadata_valid"] = False
                results["metadata_error"] = str(e)
                results["complete"] = False
        
        # Check template.glb exists
        glb_path = bundle / "template.glb"
        results["glb_exists"] = glb_path.exists()
        if not results["glb_exists"]:
            results["complete"] = False
        
        return results

    def _build_profile(
        self,
        name: str,
        data: dict,
        shape: FrameShape,
        material: FrameMaterial,
        dims: TemplateDimensions,
        source_glb: str,
        fallback_glb: str | None,
    ) -> TemplateProfile:
        family = self._infer_family(name, data, shape)
        rim_type = self._infer_rim_type(name, data, shape)
        bridge_type = self._infer_bridge_type(name, data, material, shape)
        tags = sorted({shape.value, family.value, material.value, rim_type.value, bridge_type.value})
        return TemplateProfile(
            frame_family=family,
            material=material,
            rim_type=rim_type,
            bridge_type=bridge_type,
            lens_aspect_ratio=round(dims.lens_aspect_ratio, 4),
            source_glb=source_glb,
            fallback_glb=fallback_glb,
            tags=tags,
        )

    @staticmethod
    def _coerce_material(value: str) -> FrameMaterial:
        if value == "metal":
            return FrameMaterial.METAL
        return FrameMaterial(value)

    @staticmethod
    def _infer_family(name: str, data: dict, shape: FrameShape) -> FrameFamily:
        style = (data.get("toolkit_style") or data.get("style") or name).lower()
        if "wayfarer" in style:
            return FrameFamily.WAYFARER
        if "aviator" in style or shape == FrameShape.AVIATOR:
            return FrameFamily.AVIATOR
        if "cat" in style or shape == FrameShape.CAT_EYE:
            return FrameFamily.CAT_EYE
        if "browline" in style or "clubmaster" in style or shape == FrameShape.BROWLINE:
            return FrameFamily.BROWLINE
        if "rimless" in style or shape == FrameShape.RIMLESS:
            return FrameFamily.RIMLESS
        # Check oversized before round so "oversized_round" maps correctly
        if "oversized" in style:
            return FrameFamily.OVERSIZED
        if "round" in style or shape == FrameShape.ROUND:
            return FrameFamily.ROUND
        if "slim" in style or "rectangle" in style or shape == FrameShape.RECTANGLE:
            return FrameFamily.RECTANGLE
        if shape == FrameShape.SQUARE:
            return FrameFamily.SQUARE
        return FrameFamily.GEOMETRIC

    @staticmethod
    def _infer_rim_type(name: str, data: dict, shape: FrameShape) -> RimType:
        style = (data.get("toolkit_style") or data.get("style") or name).lower()
        if "rimless" in style or shape == FrameShape.RIMLESS:
            return RimType.RIMLESS
        if "browline" in style or "clubmaster" in style or shape == FrameShape.BROWLINE:
            return RimType.SEMI_RIMLESS
        return RimType.FULL_RIM

    @staticmethod
    def _infer_bridge_type(name: str, data: dict, material: FrameMaterial, shape: FrameShape) -> BridgeType:
        style = (data.get("toolkit_style") or data.get("style") or name).lower()
        if "aviator" in style or shape == FrameShape.AVIATOR:
            return BridgeType.DOUBLE
        if "keyhole" in style or material in {FrameMaterial.ACETATE, FrameMaterial.PLASTIC}:
            return BridgeType.KEYHOLE
        if shape == FrameShape.RIMLESS:
            return BridgeType.STRAIGHT
        if material in {FrameMaterial.METAL, FrameMaterial.TITANIUM}:
            return BridgeType.PAD
        return BridgeType.SADDLE
