"""Compare extracted features against the template library and rank all candidates."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from backend.template_library.loader import TemplateLibrary
from backend.template_matching.feature_extractor import EyewearFeatureSet
from backend.template_matching.scoring import ScoredTemplate, WeightedTemplateScorer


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
            if override not in names:
                raise ValueError(f"Unknown or unapproved template override: {override}")
            names = [override]
        candidates = []
        for name in names:
            template = self.library.load(name)
            if template.material != features.material:
                continue
            if measurements is not None:
                spec=json.loads(Path(template.glb_path).with_name("descriptor.json").read_text())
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
