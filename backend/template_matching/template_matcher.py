"""Compare extracted features against the template library and rank all candidates."""

from __future__ import annotations

from dataclasses import dataclass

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
    ) -> TemplateMatchResult:
        names = self.library.production_names()
        if override is not None:
            if override not in names:
                raise ValueError(f"Unknown or unapproved template override: {override}")
            names = [override]
        candidates = []
        for name in names:
            template = self.library.load(name)
            if template.profile.frame_family != features.frame_family or template.profile.rim_type != features.rim_type:
                continue
            match = self.scorer.score(features, template)
            if match.score >= 70:
                candidates.append(match)
        if not candidates:
            raise ValueError("No production-approved compatible eyewear template")
        ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
        return TemplateMatchResult(best=ranked[0], candidates=ranked)
