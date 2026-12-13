"""Run from the repository root with python -m scripts.audit_templates after npm ci.
Reports are offline engineering evidence. No registry, approvals or source meshes are changed.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/template_certification"
T = ROOT / "templates"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_format(path):
    js = """require('gltf-validator').validateBytes(
      new Uint8Array(require('fs').readFileSync(process.argv[1])), {maxIssues:0}
    ).then(({issues:i})=>console.log(JSON.stringify({
      errors:i.numErrors,warnings:i.numWarnings,
      issues:[...new Set(i.messages.filter(m=>m.severity<2).map(m=>m.code))]
    })))"""
    return json.loads(subprocess.check_output(["node", "-e", js, str(path)], cwd=ROOT, timeout=120))


def inspect(path):
    fmt = validate_format(path)
    scene = trimesh.load_scene(path, process=False, allow_remote=False)
    if not scene.graph.nodes_geometry:
        raise ValueError("Empty scene")
    # Evaluate indexed instances in world space, including repeated mesh instances.
    triangles = vertices = degenerate = 0
    finite = True
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        triangles += len(mesh.faces)
        vertices += len(mesh.vertices)
        finite &= bool(np.isfinite(mesh.vertices).all())
        degenerate += int((mesh.area_faces == 0).sum())
    return dict(**fmt, instances=len(scene.graph.nodes_geometry), vertices=vertices,
                triangles=triangles, finite=finite, zero_area=degenerate)


def inventory():
    rows, seen = [], {}
    for path in sorted(T.rglob("*.glb")):
        file = path.relative_to(ROOT).as_posix()
        key = digest(path)
        row = dict(file=file, sha256=key, duplicate_of=seen.get(key, ""))
        seen.setdefault(key, file)
        try:
            row.update(inspect(path))
        except Exception as exc:
            row["inspection_error"] = str(exc)
        rows.append(row)
        print(file, row.get("errors"), row.get("inspection_error", ""), flush=True)
    write("inventory.json", rows)
    with (OUT / "inventory.csv").open("w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        table = csv.DictWriter(f, fieldnames=keys)
        table.writeheader()
        table.writerows(rows)
    return rows


def trial(info, values, *, strict):
    from backend.deformer.deformation_context import DeformationContext
    from backend.deformer.descriptor_loader import DescriptorLoader
    from backend.deformer.engine import MeshDeformer
    from backend.models import Measurements
    from backend.pipeline.review_generation import export_review

    target = Measurements(**values, shape=info.shape, material=info.material)
    desc = DescriptorLoader().load(info.name, measurements=target, template_info=info)
    scene = trimesh.load_scene(info.glb_path, process=False)
    ctx = DeformationContext(info, scene, desc, target)
    ctx, quality = MeshDeformer(scene, info.dimensions, continuous=not strict).deform(ctx)
    if not quality.passed:
        raise ValueError(str(quality.warnings))
    root = ROOT / "output/internal-review"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "trial.glb"
        actual = export_review(ctx.template_scene, dest, target, info.name)
        fmt = validate_format(dest)
        if fmt["errors"]:
            raise ValueError(str(fmt))
        errors = {k: abs(actual[k]-values[k]) for k in ("frame_width", "bridge_width")}
        for side in ("left", "right"):
            for field in ("lens_width", "lens_height", "temple_length"):
                key = side + "_" + field
                errors[key] = abs(actual[key]-values[field])
            errors[side+"_hinge_drift"] = actual[side+"_hinge_drift"]
        return dict(actual_mm=actual, absolute_errors_mm=errors, glb_sha256=digest(dest), format=fmt)


def check_case(info, values, strict=False):
    try:
        return dict(target_mm_degrees=values, passed=True, **trial(info, values, strict=strict))
    except Exception as exc:
        return dict(target_mm_degrees=values, passed=False, error=f"{type(exc).__name__}: {exc}")


def check_templates():
    from backend.template_library.loader import TemplateLibrary
    library = TemplateLibrary(T)
    registry = {entry["name"]:entry for entry in read(T / "registry.json")}
    results = {}
    for name in sorted(set(library.list_templates()) | set(registry)):
        entry = registry.get(name, {})
        folder = T / "production" / name
        result = results[name] = dict(registry=entry.get("state", "unregistered"),
                                      bundle=folder.is_dir(), rights_file=(folder/"rights-evidence").is_file())
        try:
            info = library.load(name)
            descriptor = folder/"descriptor.json" if folder.is_dir() else T/"descriptors"/(name+".json")
            spec = read(descriptor)
            result.update(source=digest(Path(info.glb_path)), descriptor=digest(descriptor),
                          units=spec.get("geometry_units"), ranges=spec.get("safe_ranges", {}),
                          bilateral_bindings=set(spec.get("hinge_surfaces_mm", spec.get("interfaces", {}))) == {"Left","Right"})
            native = info.dimensions.model_dump()
            result["native_review"] = check_case(info, native)
            configs = spec.get("verified_configurations", [])
            if configs:
                result["discrete"] = [check_case(info, native | c, True) for c in configs]
                probes = []
                for key, (lo, hi) in result["ranges"].items():
                    for value in (lo-.1, hi+.1):
                        case = check_case(info, native | {key:value})
                        probes.append(dict(field=key, value=value, rejected=(
                            not case["passed"] and "outside calibrated range" in case["error"]),
                            reason=case.get("error")))
                result["outside_range"] = probes
        except Exception as exc:
            result["load_error"] = str(exc)
        print(name, result.get("load_error") or result.get("native_review",{}).get("error","PASS"), flush=True)
    write("engineering.json", results)
    return results


def repair_animation(source, dest):
    """Remove redundant stride declarations only for tightly packed float animation tracks."""
    import struct
    data = source.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20+size])
    for animation in doc["animations"]:
        for sampler in animation["samplers"]:
            for key in ("input", "output"):
                a = doc["accessors"][sampler[key]]
                view = doc["bufferViews"][a["bufferView"]]
                if "byteStride" in view:
                    if a["componentType"] != 5126 or view["byteStride"] != {"VEC3":12, "VEC4":16}[a["type"]]:
                        raise ValueError("Animation data requires repacking")
                    del view["byteStride"]
    chunk = json.dumps(doc, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    body = struct.pack("<I", len(chunk)) + b"JSON" + chunk + data[20+size:]
    dest.write_bytes(data[:8] + struct.pack("<I", len(body)+12) + body)
    return validate_format(dest)


def triangle_keys(mesh):
    return [tuple(sorted(map(tuple, t))) for t in mesh.triangles.round(6)]


def repair_candidates():
    from backend.deformer.scene import prepare_scene
    from backend.deformer.interface_geometry import lens_seating
    folder = ROOT / "output/internal-review/geometry-candidates"
    folder.mkdir(exist_ok=True, parents=True)
    path = T/"raw/nerd_glasses.glb"
    repaired = folder / path.name
    fmt = repair_animation(path, repaired)
    rows = {path.name: dict(format=fmt, source=digest(path), candidate=digest(repaired))}
    for name in ("cat_eye_gold", "oversized_clear", "rectangle_metal", "round_wire_metal", "slim_rectangle_steel"):
        path = T / (name + ".glb")
        scene = prepare_scene(trimesh.load_scene(path, process=False))
        frame = scene.geometry["Frame"]
        other = set().union(*(triangle_keys(scene.geometry[k]) for k in ("LeftRim","RightRim","Bridge")))
        keep = np.array([k not in other for k in triangle_keys(frame)])
        if keep.all():
            raise ValueError(f"{name}: no matching triangles")
        if keep.any():
            frame.update_faces(keep)
            frame.remove_unreferenced_vertices()
        else:
            scene.delete_geometry("Frame")
        row = rows[path.name] = dict(source=digest(path), duplicate_frame_faces_removed=int((~keep).sum()))
        # These are diagnostic copies. Named interface bindings must be re-authored after edits.
        scene.metadata.update(review_only=True, vto_approved=False, commercially_approved=False)
        scene.apply_scale(.001)
        dest = folder / path.name
        scene.export(dest, file_type="glb")
        trial_scene = prepare_scene(trimesh.load_scene(dest, process=False), scale=1000)
        row.update(candidate=digest(dest), format=validate_format(dest))
        keys = [k for mesh in trial_scene.geometry.values() for k in triangle_keys(mesh)]
        row["remaining_duplicate_faces"] = len(keys)-len(set(keys))
        for side in ("Left","Right"):
            try:
                row[side] = lens_seating(trial_scene.geometry[side+"Rim"],trial_scene.geometry[side+"Lens"])
            except ValueError as exc:
                row[side] = str(exc)
    write("repair_trials.json", rows)
    return rows


def gold_review():
    from backend.deformer.basis_deformer import BasisDeformer
    from backend.models import Measurements
    from template_registry import TemplateBundle
    bundle = TemplateBundle.load("GT_001")
    model = BasisDeformer(bundle.root)
    target = Measurements(**model.reference_measurements)
    scene, quality = model.deform_for_review(target)
    report = dict(bundle=bundle.validate(), source=digest(bundle.assets["glb"]),
                  basis=digest(bundle.assets["basis"]), native_passed=quality.passed,
                  dimensions=scene.metadata["deformation_validation"],
                  before_after_temple_arc_mm=scene.metadata["physical_arc_mm"],
                  production_approved=False)
    write("gold_review.json", report)
    return report


def certificate(record):
    """Issue only a geometry assessment for the specific hashed Browline bundle."""
    from backend.template_library.contract import read_bundle
    folder = T / "production/browline_orange"
    manifest = read_bundle(folder)
    spec = read(folder / "descriptor.json")
    approved = spec["verified_configurations"]
    expected = [read(folder / "metadata.json")["dimensions"] | row for row in approved]
    cases = record.get("discrete", [])
    probes = record.get("outside_range", [])
    bounds = {(key, v) for key, (lo, hi) in spec["safe_ranges"].items()
              for v in (lo-.1, hi+.1)}
    checks = {
        "same_bundle": (record["source"] == manifest["sha256"]["template.glb"]
                        and record["descriptor"] == manifest["sha256"]["descriptor.json"]),
        "all_declared_cases": bool(expected) and [c["target_mm_degrees"] for c in cases] == expected,
        "export_and_reload": all(c["passed"] for c in cases),
        "format_clean": all(c.get("format", {}).get("errors") == 0 and
                            c.get("format", {}).get("warnings") == 0 for c in cases),
        "outside_range": bool(bounds) and len(probes) == len(bounds)
                         and {(p["field"], p["value"]) for p in probes if p["rejected"]} == bounds,
    }
    limits = {"frame_width": .5, "bridge_width": .5}
    for side in ("left_", "right_"):
        limits.update({side+"lens_width": .5, side+"lens_height": .5,
                       side+"temple_length": 1., side+"hinge_drift": .3})
    worst = {}
    for key, limit in limits.items():
        errors = [c.get("absolute_errors_mm", {}).get(key) for c in cases]
        valid = bool(errors) and all(v is not None and np.isfinite(v) and v >= 0 for v in errors)
        worst[key] = max(errors) if valid else None
        checks[key] = bool(valid and worst[key] <= limit)
    return dict(template=folder.name, version=manifest["geometry_version"],
                scope="Only the ordered descriptor configurations. CAD geometry, no optical or live fit claim.",
                geometry_verdict="PASS" if all(checks.values()) else "HOLD",
                cases=len(cases), negative_probes=len(probes), checks=checks,
                limits_mm=limits, worst_mm=worst, bundle_sha256=manifest["sha256"],
                evidence_sha256=digest(OUT/"engineering.json"), audit_sha256=digest(Path(__file__)),
                production_approved=False, outstanding=["rights evidence", "measured real products", "live VTO"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cert = OUT / "browline_geometry.json"
    cert.unlink(missing_ok=True)
    inventory()
    results = check_templates()
    gold_review()
    repair_candidates()
    report = certificate(results["browline_orange"])
    write(cert.name, report)
    print("Browline discrete geometry:", report["geometry_verdict"])
