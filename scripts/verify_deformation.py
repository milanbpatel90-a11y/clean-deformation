"""Exercise the real Browline deformer and measure its serialized review output."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from backend.deformer.deformation_context import DeformationContext
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.engine import MeshDeformer
from backend.models import Measurements
from backend.pipeline.review_generation import export_review
from backend.template_library.loader import TemplateLibrary


def browline_case(info, values, export_sample=True):
    target = Measurements(**values, shape=info.shape, material=info.material)
    descriptor = DescriptorLoader().load(info.name, measurements=target, template_info=info)
    scene = trimesh.load_scene(info.glb_path, process=False)
    ctx = DeformationContext(info, scene, descriptor, target)
    ctx, quality = MeshDeformer(scene, info.dimensions, continuous=True).deform(ctx)
    if not quality.passed:
        raise ValueError(quality.warnings)
    displacement = max(float(np.linalg.norm(ctx.mesh(name).vertices - original, axis=1).max())
                       for name, original in ctx.original_vertices.items())
    root = Path(__file__).resolve().parents[1] / "output/internal-review"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        path = (root if export_sample else Path(temp)) / "browline_review.glb"
        actual = export_review(ctx.template_scene, path, target, info.name)
    errors = {key: actual[key] - getattr(target, key) for key in ("frame_width", "bridge_width")}
    for side in ("left", "right"):
        for field in ("lens_width", "lens_height", "temple_length"):
            key = f"{side}_{field}"
            errors[key] = actual[key] - getattr(target, field)
    return {"max_native_displacement_mm": displacement, "error_mm": errors}


if __name__ == "__main__":
    template = TemplateLibrary().load("browline_orange")
    print(browline_case(template, template.dimensions.model_dump()))
