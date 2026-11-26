"""Run from repository root with python -m scripts.verify_deformation."""
import cProfile
import io
import json
import pstats
import os
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from backend.deformer.basis_deformer import BasisDeformer
from backend.deformer.deformation_context import DeformationContext
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.engine import MeshDeformer
from backend.deformer.scene import prepare_scene
from backend.models import Measurements
from backend.template_library.loader import TemplateLibrary

REPORT = Path("reports/production_hardening")


def browline_case(info, values, *, export_sample=True):
    m = Measurements(**values)
    scene = trimesh.load_scene(info.glb_path)
    descriptor = DescriptorLoader().load(info.name, measurements=m, template_info=info)
    ctx = DeformationContext(info, scene, descriptor, m)
    ctx, quality = MeshDeformer(scene, info.dimensions).deform(ctx)
    candidate_path = REPORT / "candidates" / (info.name + ".glb")
    sample = None
    if export_sample and descriptor.raw.get("hinge_surfaces_mm") and values["frame_width"] != info.dimensions.frame_width:
        candidate = ctx.template_scene.copy()
        candidate.apply_scale(.001)
        candidate.metadata = {"review_only":True,"coordinate_units":"m"}
        sample = candidate_path.with_stem(info.name + "_deformed")
        candidate.export(sample, include_normals=True)
        np.testing.assert_allclose(trimesh.load_scene(sample).bounds, candidate.bounds, atol=1e-7)
    elif export_sample and candidate_path.exists() and values["frame_width"] != info.dimensions.frame_width:
        candidate = prepare_scene(trimesh.load_scene(candidate_path, process=False))
        bridge = ctx.original_vertices["Bridge"]
        origin = (bridge.min(0) + bridge.max(0)) / 2
        for name, mesh in candidate.geometry.items():
            original = ctx.original_vertices[name]
            distances, idx = cKDTree(original).query(mesh.vertices * 1000 + origin)
            if distances.max() > 0.002:
                raise ValueError(f"{name}: candidate no longer corresponds to source vertices")
            mesh.vertices += (ctx.mesh(name).vertices[idx] - original[idx]) / 1000
        # The candidate's native empties do not describe this diagnostic output.
        for node in list(candidate.graph.nodes):
            if node.startswith("Anchor_"):
                candidate.graph.transforms.remove_node(node)
        candidate.metadata = {"review_only": True, "coordinate_units": "m", "stage_quality": quality.to_dict()}
        sample = candidate_path.with_stem(info.name + "_deformed")
        candidate.export(sample, include_normals=True)
        np.testing.assert_allclose(trimesh.load_scene(sample).bounds, candidate.bounds, atol=1e-7)
    measured = {name: float(ctx.mesh(part).extents[axis]) for name, part, axis in
                [("frame_width", "Frame", 0), ("bridge_width", "Bridge", 0),
                 ("lens_width", "LeftLens", 0), ("lens_height", "LeftLens", 1)]}
    return dict(target=values, measured=measured, error_mm={k: measured[k] - values[k] for k in measured},
                max_native_displacement_mm=max(float(np.linalg.norm(ctx.mesh(k).vertices-v, axis=1).max())
                                               for k, v in ctx.original_vertices.items()),
                stage_quality=quality.to_dict(), review_glb=sample.as_posix() if sample else None, approved=False)


def main():
    started = time.perf_counter()
    result = {}
    profile = cProfile.Profile()
    profile.enable()
    info = TemplateLibrary().load("browline_orange")
    native = info.dimensions.model_dump()
    for label, changes in [("native", {}), ("combined", {"frame_width": 144, "temple_length": 145, "temple_curve_angle": 10})]:
        start = time.perf_counter()
        row = browline_case(info, native | changes)
        row["elapsed_s"] = time.perf_counter() - start
        result["browline_" + label] = row
    for dimension in ("frame_width", "lens_width", "lens_height", "bridge_width", "temple_length", "temple_curve_angle"):
        values = native | {dimension: 145 if dimension=="temple_length" else native[dimension] + 1}
        start = time.perf_counter()
        row = browline_case(info, values, export_sample=False)
        row["elapsed_s"] = time.perf_counter() - start
        result["browline_" + dimension] = row
    for source in sorted(Path("templates").glob("*.glb")):
        if source.stem == info.name or not (REPORT/"candidates"/source.name).exists():
            continue
        other = TemplateLibrary().load(source.stem)
        values = other.dimensions.model_dump()
        values["frame_width"] += 2
        start = time.perf_counter()
        try:
            row = browline_case(other, values)
        except (ValueError, KeyError) as exc:
            row = dict(target=values, rejection=str(exc), approved=False)
        row["elapsed_s"] = time.perf_counter() - start
        result[source.stem + "_combined"] = row
    gold = BasisDeformer(Path("templates/review/GT_001"))
    native = gold.reference_measurements
    cases = {"native": {}, "combined": {"frame_width": 142, "lens_width": 56, "lens_height": 37,
             "bridge_width": 18, "temple_length": 155}, "invalid": {"frame_width": 80},
             "min": {p["name"]: p["min"] for p in gold.parameters},
             "max": {p["name"]: p["max"] for p in gold.parameters}}
    cases.update({name: {name: value + 1} for name, value in native.items()})
    for name, changes in cases.items():
        start = time.perf_counter()
        values = native | changes
        row = dict(target=values, approved=False)
        try:
            scene, quality = gold.deform(Measurements(**values))
            row.update(scene.metadata["deformation_validation"])
            if name in ("native", "combined"):
                scene = prepare_scene(scene)
                nose = np.array(scene.metadata["vto_anchors"]["NoseBridge"])
                scene.apply_translation(-nose)
                scene.apply_scale(.001)
                scene.metadata = {"coordinate_units": "m", "review_only": True}
                path = REPORT / "candidates" / f"GT_001_{name}.glb"
                scene.export(path, include_normals=True)
                reloaded = trimesh.load_scene(path)
                np.testing.assert_allclose(reloaded.bounds, scene.bounds, atol=1e-7)
                row["review_glb"] = path.as_posix()
        except ValueError as exc:
            row["rejection"] = str(exc)
        row["elapsed_s"] = time.perf_counter() - start
        result["GT_001_" + name] = row
    profile.disable()
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(20)
    (REPORT/"performance_report.md").write_text("# CPU profile\n\nOffline legacy and basis sweep, including review export and reload.\n\n```text\n" + stream.getvalue() + "\n```\n")
    (REPORT/"deformation_accuracy_report.json").write_text(json.dumps(result, indent=2, allow_nan=False))

    import psutil
    process = psutil.Process()
    if os.name == "nt":
        peak = process.memory_info().peak_wset
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    (REPORT/"profile_run.json").write_text(json.dumps(dict(elapsed_s=time.perf_counter()-started,
        peak_rss_bytes=peak, scope="single Python process, offline deformation and export sweep")))


if __name__ == "__main__":
    main()
