"""Local review routing. Only pre-fit uncertainty can trigger studio measurement."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from backend.geometry_fitting.imported import SOURCES, match_product
from backend.pipeline import beta, sunglasses
from backend.pipeline.review_generation import export_review


def tinted(view):
    """Estimate bilateral tint relative to a light studio backdrop."""
    gray = cv2.cvtColor(view["image"], cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    white = float(np.median(border))
    if white < 190:
        raise ValueError("Use a light background to distinguish lens tint")
    ratios = []
    for side in beta.SIDES:
        pixels = gray[view["masks"][side + "_lens"] != 0]
        if pixels.size < 100:
            raise ValueError("Insufficient lens area")
        ratios.append(float(np.median(pixels)) / white)
    if min(ratios) < 0.75 <= max(ratios):
        raise ValueError("Inconsistent lens tint. Retake the front photograph")
    return max(ratios) < 0.75


def reconstruct(views, destination):
    destination = Path(destination)
    pair = beta.front_pair(views)
    index = pair[0]
    if tinted(views[index]):
        ordered = [views[index], *views[:index], *views[index + 1 :]]
        try:
            report, score = sunglasses.preview(ordered, None, destination)
        except beta.StudioCandidate:
            return studio_preview(views, pair, destination)
        return {
            "workflow": "sunglasses",
            "template": "sun_" + report["profile"],
            "front_index": index,
            "normalized_rms": score,
            "measured": report["measured_mm"],
            "sha256": report["sha256"],
        }

    try:
        scene, target, evidence = beta.fit(views, pair=pair)
    except beta.StudioCandidate:
        return studio_preview(views, pair, destination)
    # Imported contours specialize a valid beta fit. A mismatch leaves the
    # independent beta profile intact. Invalid inputs or export errors propagate.
    match = (
        None if target.nose_pads else match_product(scene, target, None, optional=True)
    )
    name = evidence["template"]
    score = None
    if match:
        score, source = match
        name = "import_" + source
        scene.metadata.update(
            aperture_source_sha256=SOURCES[source]["sha256"], normalized_rms=score
        )
    actual = export_review(scene, destination, target, name)
    return {
        "workflow": "imported" if match else "beta",
        "template": name,
        "front_index": index,
        "normalized_rms": score,
        "measured": actual,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }


def studio_preview(views, pair, destination):
    scene, target, evidence = beta.fit(views, pair=pair, studio=True)
    name = evidence["template"]
    actual = export_review(scene, destination, target, name)
    return {
        "workflow": "beta",
        "template": name,
        "front_index": pair[0],
        "normalized_rms": None,
        "measured": actual,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }


class UnifiedPipeline(beta.BetaPipeline):
    def run(self, paths, destination):
        return reconstruct(self.observe(paths), destination)
