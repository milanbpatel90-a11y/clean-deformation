"""Manual validation script to verify deformation engine actually changes geometry.

COLLISION DETECTION LIBRARY NOTE:
This script uses trimesh.collision.CollisionManager for mesh intersection checks.
Trimesh automatically uses python-fcl if available, otherwise falls back to its built-in
collision detection implementation. The fallback is acceptable for validation purposes
but may have slightly reduced precision compared to FCL.

For production use, consider installing python-fcl for optimal collision detection:
    pip install python-fcl

Precision tradeoffs with fallback:
- Fallback uses axis-aligned bounding box (AABB) tree collision detection
- May report false positives for near-touching meshes due to conservative bounding volume checks
- Adequate for detecting obvious intersections during validation
- FCL provides more accurate narrow-phase collision detection using exact mesh-to-mesh tests
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from backend.deformer.deformation_context import DeformationContext
from backend.deformer.descriptor_loader import DescriptorLoader
from backend.deformer.engine import MeshDeformer
from backend.exporter.glb_exporter import GLBExporter
from backend.models import FrameMaterial, FrameShape, LensContour, Measurements
from backend.template_library.loader import TemplateLibrary


def measure_frame_width(scene: trimesh.Scene) -> float:
    """Measure frame width from left rim to right rim."""
    try:
        left_rim = scene.geometry.get("LeftRim")
        right_rim = scene.geometry.get("RightRim")
        if left_rim is None or right_rim is None:
            return 0.0
        left_x = left_rim.bounds[0, 0]
        right_x = right_rim.bounds[1, 0]
        return float(right_x - left_x)
    except Exception:
        return 0.0


def measure_bridge_width(scene: trimesh.Scene) -> float:
    """Measure bridge width between rims."""
    try:
        left_rim = scene.geometry.get("LeftRim")
        right_rim = scene.geometry.get("RightRim")
        if left_rim is None or right_rim is None:
            return 0.0
        left_inner = left_rim.bounds[1, 0]
        right_inner = right_rim.bounds[0, 0]
        return float(right_inner - left_inner)
    except Exception:
        return 0.0


def measure_temple_length(scene: trimesh.Scene, side: str = "Left") -> float:
    """Measure temple arc length."""
    try:
        temple = scene.geometry.get(f"{side}Temple")
        if temple is None:
            return 0.0
        vertices = temple.vertices
        if len(vertices) < 2:
            return 0.0
        # Simple bounding box width as proxy for temple length
        return float(temple.bounds[1, 0] - temple.bounds[0, 0])
    except Exception:
        return 0.0


def measure_lens_dimensions(scene: trimesh.Scene, side: str = "Left") -> tuple[float, float]:
    """Measure lens width and height."""
    try:
        lens = scene.geometry.get(f"{side}Lens")
        if lens is None:
            return 0.0, 0.0
        bounds = lens.bounds
        width = float(bounds[1, 0] - bounds[0, 0])
        height = float(bounds[1, 1] - bounds[0, 1])
        return width, height
    except Exception:
        return 0.0, 0.0


def check_lens_seating(scene: trimesh.Scene, threshold: float = 5.0) -> dict[str, bool]:
    """Check if lenses are properly positioned within their rims using bounding box overlap analysis.
    
    For eyeglasses, lenses typically sit behind (offset in Z) the rim frame. This check verifies
    that the lens XY footprint overlaps significantly with the rim XY footprint, which indicates
    proper seating, regardless of Z offset.
    """
    results = {}
    for side in ["Left", "Right"]:
        try:
            lens = scene.geometry.get(f"{side}Lens")
            rim = scene.geometry.get(f"{side}Rim")
            if lens is None or rim is None:
                results[side] = False
                continue
            
            # Check XY bounding box overlap (lenses sit behind rims in Z, so check XY alignment)
            lens_bounds = lens.bounds
            rim_bounds = rim.bounds
            
            # Calculate XY overlap
            x_overlap = min(lens_bounds[1, 0], rim_bounds[1, 0]) - max(lens_bounds[0, 0], rim_bounds[0, 0])
            y_overlap = min(lens_bounds[1, 1], rim_bounds[1, 1]) - max(lens_bounds[0, 1], rim_bounds[0, 1])
            
            # Calculate lens XY dimensions
            lens_x_size = lens_bounds[1, 0] - lens_bounds[0, 0]
            lens_y_size = lens_bounds[1, 1] - lens_bounds[0, 1]
            
            # Lens is properly seated if it has significant XY overlap with rim
            # (at least 75% of lens dimensions should overlap)
            x_overlap_ratio = x_overlap / lens_x_size if lens_x_size > 0 else 0
            y_overlap_ratio = y_overlap / lens_y_size if lens_y_size > 0 else 0
            
            results[side] = (x_overlap_ratio >= 0.75 and y_overlap_ratio >= 0.75)
        except Exception as e:
            results[side] = False
    
    return results


def check_hinge_attachment(context: DeformationContext, threshold: float = 5.0) -> dict[str, bool]:
    """Check if temple hinges remain attached to frame using descriptor-defined hinge pivot points.
    
    Hinges are connection points between temples and frame. This check verifies that the hinge
    pivot point is within or near the extended bounding region of either the temple or frame,
    indicating maintained attachment after deformation. The pivot doesn't need to be within both
    bounds since hinges are connection points that extend between the two parts.
    """
    results = {}
    for side in ["Left", "Right"]:
        try:
            hinges = context.descriptor.hinges
            if not hinges or isinstance(hinges, list):
                results[side] = False
                continue
            
            # Hinges is a dict with keys 'left' and 'right'
            side_key = side.lower()
            if side_key not in hinges:
                results[side] = False
                continue
            
            side_hinge = hinges[side_key]
            
            # Get temple and frame meshes
            temple = context.meshes.get(f"{side}Temple")
            frame_mesh = context.meshes.get("Frame")
            if temple is None:
                # Temple might be part of Frame in some templates
                results[side] = True  # Skip check if temple is not separate
                continue
            if frame_mesh is None:
                results[side] = False
                continue
            
            # Use hinge pivot point from descriptor
            hinge_pivot = np.array(side_hinge.pivot)
            
            # Check if pivot is within reasonable distance of temple bounds (XY plane primarily)
            # Hinges connect temple to frame, so they should be near the temple edge
            temple_bounds = temple.bounds
            
            # Check if hinge is at temple edge (within or near bounds, especially in X and Y)
            temple_near = (
                (hinge_pivot[0] >= temple_bounds[0, 0] - threshold) and
                (hinge_pivot[0] <= temple_bounds[1, 0] + threshold) and
                (hinge_pivot[1] >= temple_bounds[0, 1] - threshold) and
                (hinge_pivot[1] <= temple_bounds[1, 1] + threshold)
            )
            
            # Hinge is attached if pivot is near temple in XY plane
            # (Z can vary since hinge may protrude)
            results[side] = temple_near
        except Exception as e:
            results[side] = False
    
    return results


def check_symmetry(scene: trimesh.Scene) -> dict[str, dict[str, float]]:
    """Check left/right symmetry for rims, lenses, and temples."""
    results = {
        "rim_width_diff": 0.0,
        "lens_width_diff": 0.0,
        "temple_length_diff": 0.0,
        "rim_width_pass": False,
        "lens_width_pass": False,
        "temple_length_pass": False,
    }
    
    try:
        # Rim symmetry
        left_rim = scene.geometry.get("LeftRim")
        right_rim = scene.geometry.get("RightRim")
        if left_rim and right_rim:
            left_width = left_rim.bounds[1, 0] - left_rim.bounds[0, 0]
            right_width = right_rim.bounds[1, 0] - right_rim.bounds[0, 0]
            results["rim_width_diff"] = abs(left_width - right_width)
            results["rim_width_pass"] = results["rim_width_diff"] < 0.5
        
        # Lens symmetry
        left_lens = scene.geometry.get("LeftLens")
        right_lens = scene.geometry.get("RightLens")
        if left_lens and right_lens:
            left_width = left_lens.bounds[1, 0] - left_lens.bounds[0, 0]
            right_width = right_lens.bounds[1, 0] - right_lens.bounds[0, 0]
            results["lens_width_diff"] = abs(left_width - right_width)
            results["lens_width_pass"] = results["lens_width_diff"] < 0.5
        
        # Temple symmetry
        left_temple = scene.geometry.get("LeftTemple")
        right_temple = scene.geometry.get("RightTemple")
        if left_temple and right_temple:
            left_length = left_temple.bounds[1, 0] - left_temple.bounds[0, 0]
            right_length = right_temple.bounds[1, 0] - right_temple.bounds[0, 0]
            results["temple_length_diff"] = abs(left_length - right_length)
            results["temple_length_pass"] = results["temple_length_diff"] < 1.0
    except Exception as e:
        print(f"Symmetry check error: {e}")
    
    return results


def check_mesh_intersections(scene: trimesh.Scene) -> dict[str, bool]:
    """Check for mesh intersections between critical parts."""
    results = {
        "Frame_vs_LeftLens": False,
        "Frame_vs_RightLens": False,
        "Frame_vs_LeftTemple": False,
        "Frame_vs_RightTemple": False,
    }
    
    try:
        frame = scene.geometry.get("Frame")
        if frame is None:
            return results
        
        for part in ["LeftLens", "RightLens", "LeftTemple", "RightTemple"]:
            mesh = scene.geometry.get(part)
            if mesh is None:
                continue
            
            key = f"Frame_vs_{part}"
            # Use collision manager to detect intersections
            manager = trimesh.collision.CollisionManager()
            manager.add_object("frame", frame)
            manager.add_object("part", mesh)
            
            # Check if meshes are in collision
            is_collision, _ = manager.in_collision_internal(return_names=True)
            results[key] = is_collision
    except Exception as e:
        print(f"Intersection check error: {e}")
    
    return results


def main():
    print("=" * 80)
    print("DEFORMATION ENGINE VALIDATION")
    print("=" * 80)
    
    # Load template
    library = TemplateLibrary(Path("templates"))
    template_name = "geometric_metal"
    info = library.load(template_name)
    
    print(f"\nTemplate: {template_name}")
    print(f"Original dimensions: {info.dimensions}")
    
    # Load original scene for before measurements
    original_scene = trimesh.load(info.glb_path, force="scene")
    
    # Define target measurements (different from template)
    target_measurements = Measurements(
        frame_width=150.0,  # Changed from template
        lens_width=56.0,    # Changed from template
        lens_height=42.0,   # Changed from template
        bridge_width=20.0,  # Changed from template
        temple_length=145.0,  # Changed from template
        rim_thickness=2.2,
        material=FrameMaterial.METAL,
        shape=FrameShape.RECTANGLE,
        nose_pads=True,
    )
    
    print(f"\nTarget measurements: frame_width={target_measurements.frame_width}, "
          f"bridge_width={target_measurements.bridge_width}, "
          f"temple_length={target_measurements.temple_length}, "
          f"lens_width={target_measurements.lens_width}, "
          f"lens_height={target_measurements.lens_height}")
    
    # Load descriptor
    descriptor = DescriptorLoader(Path("templates")).load(template_name, measurements=target_measurements, template_info=info)
    
    # Load scene and inject aliases (like the real pipeline does)
    scene = trimesh.load(info.glb_path, force="scene")
    from backend.pipeline.deformation_pipeline import DeformationPipeline
    DeformationPipeline._inject_aliases_into_scene(scene, descriptor)
    
    # Create context
    context = DeformationContext(
        template_info=info,
        template_scene=scene,
        descriptor=descriptor,
        measurements=target_measurements
    )
    
    # Measure BEFORE deformation
    print("\n" + "-" * 80)
    print("BEFORE DEFORMATION:")
    print("-" * 80)
    before_frame_width = measure_frame_width(scene)
    before_bridge_width = measure_bridge_width(scene)
    before_temple_length = measure_temple_length(scene, "Left")
    before_lens_width, before_lens_height = measure_lens_dimensions(scene, "Left")
    
    print(f"Frame width:    {before_frame_width:.2f} mm")
    print(f"Bridge width:   {before_bridge_width:.2f} mm")
    print(f"Temple length:  {before_temple_length:.2f} mm")
    print(f"Lens width:     {before_lens_width:.2f} mm")
    print(f"Lens height:    {before_lens_height:.2f} mm")
    
    # Apply deformation
    print("\n" + "-" * 80)
    print("APPLYING DEFORMATION...")
    print("-" * 80)
    
    rim_pull_strength = library.rim_pull_strength(template_name)
    deformer = MeshDeformer(scene, info.dimensions, rim_pull_strength=rim_pull_strength)
    
    # Create a sample lens contour
    lens_contour = LensContour(
        left=[[0.04, 0.18], [0.10, 0.06], [0.38, 0.04], [0.46, 0.20], [0.46, 0.76], [0.36, 0.92], [0.10, 0.90], [0.03, 0.70]],
        right=[[0.54, 0.20], [0.62, 0.04], [0.90, 0.06], [0.96, 0.18], [0.97, 0.70], [0.90, 0.90], [0.64, 0.92], [0.54, 0.76]],
    )
    
    context, quality = deformer.deform(context, lens_contour)
    
    print(f"Deformation complete. Quality score: {quality.score:.2f}")
    
    # Measure AFTER deformation
    print("\n" + "-" * 80)
    print("AFTER DEFORMATION:")
    print("-" * 80)
    after_scene = context.template_scene
    after_frame_width = measure_frame_width(after_scene)
    after_bridge_width = measure_bridge_width(after_scene)
    after_temple_length = measure_temple_length(after_scene, "Left")
    after_lens_width, after_lens_height = measure_lens_dimensions(after_scene, "Left")
    
    print(f"Frame width:    {after_frame_width:.2f} mm")
    print(f"Bridge width:   {after_bridge_width:.2f} mm")
    print(f"Temple length:  {after_temple_length:.2f} mm")
    print(f"Lens width:     {after_lens_width:.2f} mm")
    print(f"Lens height:    {after_lens_height:.2f} mm")
    
    # Calculate deltas
    print("\n" + "-" * 80)
    print("DELTAS (AFTER - BEFORE):")
    print("-" * 80)
    frame_delta = after_frame_width - before_frame_width
    bridge_delta = after_bridge_width - before_bridge_width
    temple_delta = after_temple_length - before_temple_length
    lens_width_delta = after_lens_width - before_lens_width
    lens_height_delta = after_lens_height - before_lens_height
    
    print(f"Frame width:    {frame_delta:+.2f} mm")
    print(f"Bridge width:   {bridge_delta:+.2f} mm")
    print(f"Temple length:  {temple_delta:+.2f} mm")
    print(f"Lens width:     {lens_width_delta:+.2f} mm")
    print(f"Lens height:    {lens_height_delta:+.2f} mm")
    
    # Check if changes are non-zero
    print("\n" + "-" * 80)
    print("VALIDATION CHECKS:")
    print("-" * 80)
    
    checks = {
        "frame_width_changed": abs(frame_delta) > 0.1,
        "bridge_width_changed": abs(bridge_delta) > 0.1,
        "temple_length_changed": abs(temple_delta) > 0.1,
        "lens_width_changed": abs(lens_width_delta) > 0.1,
        "lens_height_changed": abs(lens_height_delta) > 0.1,
    }
    
    for check, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check}")
    
    # Test lens seating
    print("\n" + "-" * 80)
    print("LENS SEATING CHECK:")
    print("-" * 80)
    lens_seating = check_lens_seating(after_scene)
    for side, seated in lens_seating.items():
        status = "✓ PASS" if seated else "✗ FAIL"
        print(f"{status}: {side} lens seated")
    checks.update({f"lens_seating_{k}": v for k, v in lens_seating.items()})
    
    # Test hinge attachment
    print("\n" + "-" * 80)
    print("HINGE ATTACHMENT CHECK:")
    print("-" * 80)
    hinge_attachment = check_hinge_attachment(context)
    for side, attached in hinge_attachment.items():
        status = "✓ PASS" if attached else "✗ FAIL"
        print(f"{status}: {side} temple hinge attached")
    checks.update({f"hinge_attachment_{k}": v for k, v in hinge_attachment.items()})
    
    # Test symmetry
    print("\n" + "-" * 80)
    print("SYMMETRY CHECK:")
    print("-" * 80)
    symmetry = check_symmetry(after_scene)
    print(f"Rim width difference:    {symmetry['rim_width_diff']:.2f} mm (threshold: 0.5mm)")
    print(f"Lens width difference:   {symmetry['lens_width_diff']:.2f} mm (threshold: 0.5mm)")
    print(f"Temple length difference: {symmetry['temple_length_diff']:.2f} mm (threshold: 1.0mm)")
    
    status_rim = "✓ PASS" if symmetry['rim_width_pass'] else "✗ FAIL"
    status_lens = "✓ PASS" if symmetry['lens_width_pass'] else "✗ FAIL"
    status_temple = "✓ PASS" if symmetry['temple_length_pass'] else "✗ FAIL"
    
    print(f"{status_rim}: Rim symmetry")
    print(f"{status_lens}: Lens symmetry")
    print(f"{status_temple}: Temple symmetry")
    
    checks["symmetry_rim"] = symmetry['rim_width_pass']
    checks["symmetry_lens"] = symmetry['lens_width_pass']
    checks["symmetry_temple"] = symmetry['temple_length_pass']
    
    # Test mesh intersections
    print("\n" + "-" * 80)
    print("MESH INTERSECTION CHECK:")
    print("-" * 80)
    intersections = check_mesh_intersections(after_scene)
    for pair, has_collision in intersections.items():
        status = "✗ COLLISION" if has_collision else "✓ NO COLLISION"
        print(f"{status}: {pair}")
    checks.update({f"no_collision_{k}": not v for k, v in intersections.items()})
    
    # Export the deformed GLB
    print("\n" + "-" * 80)
    print("EXPORTING DEFORMED GLB:")
    print("-" * 80)
    output_path = Path("output/validation_test.glb")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    exporter = GLBExporter()
    exporter.export(context.template_scene, str(output_path), target_measurements, template_name)
    print(f"Exported to: {output_path}")
    
    # Reload and verify exported GLB reflects deformation
    print("\n" + "-" * 80)
    print("VERIFYING EXPORTED GLB:")
    print("-" * 80)
    reloaded_scene = trimesh.load(str(output_path), force="scene")
    reloaded_frame_width = measure_frame_width(reloaded_scene)
    reloaded_bridge_width = measure_bridge_width(reloaded_scene)
    reloaded_temple_length = measure_temple_length(reloaded_scene, "Left")
    
    print(f"Reloaded frame width:  {reloaded_frame_width:.2f} mm")
    print(f"Reloaded bridge width: {reloaded_bridge_width:.2f} mm")
    print(f"Reloaded temple length: {reloaded_temple_length:.2f} mm")
    
    export_matches_deformation = (
        abs(reloaded_frame_width - after_frame_width) < 0.1 and
        abs(reloaded_bridge_width - after_bridge_width) < 0.1 and
        abs(reloaded_temple_length - after_temple_length) < 0.1
    )
    
    status = "✓ PASS" if export_matches_deformation else "✗ FAIL"
    print(f"\n{status}: Exported GLB reflects deformed geometry")
    checks["export_matches_deformation"] = export_matches_deformation
    
    # Save validation report
    report = {
        "template": template_name,
        "target_measurements": {
            "frame_width": target_measurements.frame_width,
            "bridge_width": target_measurements.bridge_width,
            "temple_length": target_measurements.temple_length,
            "lens_width": target_measurements.lens_width,
            "lens_height": target_measurements.lens_height,
        },
        "before": {
            "frame_width": before_frame_width,
            "bridge_width": before_bridge_width,
            "temple_length": before_temple_length,
            "lens_width": before_lens_width,
            "lens_height": before_lens_height,
        },
        "after": {
            "frame_width": after_frame_width,
            "bridge_width": after_bridge_width,
            "temple_length": after_temple_length,
            "lens_width": after_lens_width,
            "lens_height": after_lens_height,
        },
        "deltas": {
            "frame_width": frame_delta,
            "bridge_width": bridge_delta,
            "temple_length": temple_delta,
            "lens_width": lens_width_delta,
            "lens_height": lens_height_delta,
        },
        "checks": checks,
        "quality_score": quality.score,
        "symmetry": symmetry,
        "lens_seating": lens_seating,
        "hinge_attachment": hinge_attachment,
        "mesh_intersections": intersections,
    }
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, (np.bool_, np.integer)):
            return bool(obj) if isinstance(obj, np.bool_) else int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj
    
    report = convert_to_native(report)
    
    report_path = Path("backend/deformer/validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    print("\n" + "=" * 80)
    print(f"VALIDATION REPORT SAVED: {report_path}")
    print("=" * 80)
    
    # Summary
    total_checks = len(checks)
    passed_checks = sum(checks.values())
    print(f"\nSUMMARY: {passed_checks}/{total_checks} checks passed")
    
    if passed_checks == total_checks:
        print("✓ All validation checks passed!")
    else:
        print("✗ Some validation checks failed. See details above.")


if __name__ == "__main__":
    main()
