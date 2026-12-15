"""Compare extracted features against the template library and rank all candidates."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from backend.template_library.loader import TemplateLibrary
from backend.template_matching.feature_extractor import EyewearFeatureSet
from backend.template_matching.scoring import ScoredTemplate, WeightedTemplateScorer


def supported_configuration(template, spec, measurements):
    """A bounded interval is not approval for interpolated CAD settings."""
    rows = spec.get("verified_configurations")
    if "verified_configurations" not in spec:
        return template.name != "browline_orange"
    if not isinstance(rows, list) or not rows or measurements is None:
        return False
    fields = set(spec.get("safe_ranges", {}))
    if not fields or any(not isinstance(row, dict) or set(row) != fields for row in rows):
        return False
    if measurements.ear_bend_delta != 0:
        return False
    if template.name == "browline_orange" and not measurements.nose_pads:
        return False
    # Optional pad values default to the authored geometry. A supplied value
    # must match it unless it is itself part of the discrete approval.
    for field, value in template.dimensions.model_dump().items():
        requested = getattr(measurements, field, None)
        if field not in fields and requested is not None and not math.isclose(
                requested, value, rel_tol=0, abs_tol=1e-6):
            return False
    return any(all(isinstance(value, (float, int)) and not isinstance(value, bool)
                   and math.isclose(getattr(measurements, key), value, rel_tol=0, abs_tol=1e-6)
                   for key, value in row.items()) for row in rows)


@dataclass(frozen=True)
class TemplateMatchResult:
    """Best template plus ranked alternatives."""

    best: ScoredTemplate
    candidates: list[ScoredTemplate]


class TemplateMatcher:
    """Rank templates from `registry.json` with metadata-file fallback."""

    def __init__(self, library: TemplateLibrary, scorer: WeightedTemplateScorer | None = None):
        self.library = library
        self.scorer = scorer or WeightedTemplateScorer()

    def match(
        self,
        features: EyewearFeatureSet,
        override: str | None = None,
        measurements=None,
    ) -> TemplateMatchResult:
        names = self.library.production_names()
        if override is not None:
            # For explicit override, allow any available template (not just production)
            # This enables testing and manual selection while production matching stays restricted
            all_templates = self.library.list_templates()
            if override not in all_templates:
                raise ValueError(f"Unknown template override: {override}")
            names = [override]
        candidates = []
        for name in names:
            template = self.library.load(name)
            if template.material != features.material:
                continue
            spec = json.loads(Path(template.glb_path).with_name("descriptor.json").read_text(encoding="utf-8"))
            if not supported_configuration(template, spec, measurements):
                continue
            if measurements is not None:
                if any(not lo<=getattr(measurements,key)<=hi for key,(lo,hi) in spec.get("safe_ranges",{}).items()):
                    continue
                if name=="browline_orange" and (not measurements.nose_pads or
                        abs(measurements.rim_thickness-template.dimensions.rim_thickness)>.16):
                    continue
            if template.profile.frame_family != features.frame_family or template.profile.rim_type != features.rim_type:
                continue
            match = self.scorer.score(features, template)
            if match.score >= 70:
                candidates.append(match)
        if not candidates:
            raise ValueError("No production-approved compatible eyewear template")
        ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
        return TemplateMatchResult(best=ranked[0], candidates=ranked)
