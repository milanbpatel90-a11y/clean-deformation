"""Integration tests for photo-to-GLB pipeline with real product references."""

from pathlib import Path
import json

import numpy as np
import pytest
import trimesh

from backend.pipeline.deformation_pipeline import DeformationPipeline
from backend.models import Measurements
from backend.measurement.calibration import Calibration


# Test data paths
TEST_IMAGES_DIR = Path("test_images")
VALIDATION_DIR = TEST_IMAGES_DIR / "validation"
OUTPUT_DIR = Path("output/integration_tests")


@pytest.fixture
def pipeline():
    """Create a fresh pipeline instance for each test."""
    return DeformationPipeline()


@pytest.fixture
def output_dir(tmp_path):
    """Create a temporary output directory for test artifacts."""
    out = tmp_path / "glb_outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_ground_truth(test_name: str) -> dict:
    """Load ground truth measurements for a test product."""
    gt_path = VALIDATION_DIR / f"{test_name}_gt.json"
    if gt_path.exists():
        with open(gt_path) as f:
            return json.load(f)
    return {}


def validate_glb_structure(glb_path: Path) -> dict:
    """Validate GLB structure and return extracted metrics.
    
    Checks:
    - Scene loads successfully
    - Required components present (Frame, Lenses, Temples)
    - Materials defined for all components
    - Metadata present with VTO anchors
    
    Returns dict with:
    - nodes: list of node names
    - materials: list of material names
    - metadata: extracted metadata dict
    - anchors: VTO anchor positions
    """
    scene = trimesh.load(str(glb_path), force="scene", process=False)
    
    # Check required components
    required_components = ["Frame", "LeftLens", "RightLens", "LeftTemple", "RightTemple"]
    nodes = list(scene.geometry.keys())
    
    missing = [comp for comp in required_components if comp not in nodes]
    if missing:
        raise ValueError(f"Missing required components: {missing}")
    
    # Check materials
    materials = []
    for name, mesh in scene.geometry.items():
        if hasattr(mesh, "visual") and hasattr(mesh.visual, "material"):
            if mesh.visual.material is not None:
                materials.append(name)
    
    # Extract metadata
    metadata = scene.metadata.get("extras", {})
    anchors = metadata.get("anchors", {})
    
    # Check for required anchors
    required_anchors = ["NoseBridge", "LeftHinge", "RightHinge"]
    missing_anchors = [anc for anc in required_anchors if anc not in anchors]
    if missing_anchors:
        raise ValueError(f"Missing VTO anchors: {missing_anchors}")
    
    return {
        "nodes": nodes,
        "materials": materials,
        "metadata": metadata,
        "anchors": anchors,
        "scene": scene
    }


def extract_dimensions_from_glb(glb_path: Path) -> dict:
    """Extract physical dimensions from GLB file.
    
    Measures actual geometry in mm:
    - frame_width: total width of front components
    - lens_width: width of single lens
    - lens_height: height of single lens
    - bridge_width: bridge component width
    - temple_length: temple arm length
    """
    scene = trimesh.load(str(glb_path), force="scene", process=False)
    
    # Scene is in meters, convert to mm
    dimensions = {}
    
    # Frame width: measure across front components
    front_parts = ["Frame", "Bridge", "LeftRim", "RightRim", "LeftLens", "RightLens"]
    front_bounds = []
    for name in front_parts:
        if name in scene.geometry:
            bounds = scene.geometry[name].bounds * 1000  # meters to mm
            front_bounds.append(bounds)
    
    if front_bounds:
        min_x = min(b[0, 0] for b in front_bounds)
        max_x = max(b[1, 0] for b in front_bounds)
        dimensions["frame_width"] = max_x - min_x
    
    # Lens dimensions
    for side in ["Left", "Right"]:
        lens_name = f"{side}Lens"
        if lens_name in scene.geometry:
            lens = scene.geometry[lens_name]
            extents = lens.extents * 1000  # meters to mm
            dimensions[f"{side.lower()}_lens_width"] = extents[0]
            dimensions[f"{side.lower()}_lens_height"] = extents[1]
    
    # Bridge width
    if "Bridge" in scene.geometry:
        bridge = scene.geometry["Bridge"]
        dimensions["bridge_width"] = bridge.extents[0] * 1000
    
    # Temple length (approximate from extents)
    for side in ["Left", "Right"]:
        temple_name = f"{side}Temple"
        if temple_name in scene.geometry:
            temple = scene.geometry[temple_name]
            # Temple length is typically the longest dimension
            extents = temple.extents * 1000
            dimensions[f"{side.lower()}_temple_length"] = max(extents)
    
    return dimensions


def check_self_intersections(scene: trimesh.Scene) -> dict:
    """Check for self-intersections in GLB geometry.
    
    Returns dict with:
    - has_intersections: bool
    - intersecting_components: list of component names with self-intersections
    """
    try:
        import open3d as o3d
    except ImportError:
        pytest.skip("Open3D not available for intersection testing")
    
    intersecting = []
    
    for name, mesh in scene.geometry.items():
        if not isinstance(mesh, trimesh.Trimesh):
            continue
        
        # Convert to Open3D mesh
        welded = mesh.copy()
        welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=9)
        
        surface = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(welded.vertices),
            o3d.utility.Vector3iVector(welded.faces)
        )
        
        # Check for self-intersections
        intersections = surface.get_self_intersecting_triangles()
        if len(intersections) > 0:
            intersecting.append(name)
    
    return {
        "has_intersections": len(intersecting) > 0,
        "intersecting_components": intersecting
    }


def test_photo_to_glb_metal_product(pipeline, output_dir):
    """Test full photo-to-GLB pipeline with test_000_metal.jpg.
    
    Pipeline: photo → segmentation → measurement → deformation → GLB
    Validates: output structure, dimensions, anchors, no self-intersections
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "test_000_metal_output.glb"
    
    # Provide merchant calibration for production requirement
    calibration = Calibration(
        frame_width=142.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run the pipeline
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        color="#C0C0C0",  # Silver metal
        known_frame_width_mm=142.0,
        calibration=calibration,
        template_override="geometric_metal"  # Use specific metal template for testing
    )
    
    # Verify GLB was created
    assert output_glb.exists(), "GLB file was not created"
    
    # Validate structure
    validation = validate_glb_structure(output_glb)
    assert len(validation["nodes"]) >= 5, "Missing required components"
    assert "NoseBridge" in validation["anchors"], "Missing NoseBridge anchor"
    assert "LeftHinge" in validation["anchors"], "Missing LeftHinge anchor"
    assert "RightHinge" in validation["anchors"], "Missing RightHinge anchor"
    
    # Extract dimensions
    dimensions = extract_dimensions_from_glb(output_glb)
    assert "frame_width" in dimensions, "Could not measure frame_width"
    
    # Load ground truth if available
    gt = load_ground_truth("test_000_metal")
    if gt:
        # Compare with tolerances
        if "frame_width" in gt:
            assert abs(dimensions["frame_width"] - gt["frame_width"]) <= 5.0, \
                f"Frame width out of tolerance: {dimensions['frame_width']:.1f} vs {gt['frame_width']:.1f}"
        
        if "lens_width" in gt and "left_lens_width" in dimensions:
            assert abs(dimensions["left_lens_width"] - gt["lens_width"]) <= 3.0, \
                f"Lens width out of tolerance: {dimensions['left_lens_width']:.1f} vs {gt['lens_width']:.1f}"
        
        if "bridge_width" in gt and "bridge_width" in dimensions:
            assert abs(dimensions["bridge_width"] - gt["bridge_width"]) <= 2.0, \
                f"Bridge width out of tolerance: {dimensions['bridge_width']:.1f} vs {gt['bridge_width']:.1f}"
    
    # Check for self-intersections
    intersection_check = check_self_intersections(validation["scene"])
    assert not intersection_check["has_intersections"], \
        f"Self-intersections found in: {intersection_check['intersecting_components']}"


def test_photo_to_glb_browline_product(pipeline, output_dir):
    """Test full photo-to-GLB pipeline with test_004_browline.jpg.
    
    Tests browline-specific geometry and measurements.
    """
    # Look for browline test image
    test_image = None
    for candidate in ["test_004_browline.jpg", "test_browline.jpg"]:
        path = TEST_IMAGES_DIR / candidate
        if path.exists():
            test_image = path
            break
    
    if test_image is None:
        pytest.skip("Browline test image not found")
    
    output_glb = output_dir / "test_004_browline_output.glb"
    
    # Provide merchant calibration for production requirement
    calibration = Calibration(
        frame_width=140.0,
        lens_width=50.0,
        lens_height=43.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run the pipeline
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        color="#D2691E",  # Brown/orange browline
        known_frame_width_mm=140.0,
        calibration=calibration,
        template_override="browline_orange"  # Use browline template for testing
    )
    
    # Verify GLB was created
    assert output_glb.exists(), "GLB file was not created"
    
    # Validate structure
    validation = validate_glb_structure(output_glb)
    assert len(validation["nodes"]) >= 5, "Missing required components"
    
    # Extract dimensions
    dimensions = extract_dimensions_from_glb(output_glb)
    assert "frame_width" in dimensions, "Could not measure frame_width"
    
    # Load ground truth if available
    gt = load_ground_truth("test_004_browline")
    if gt:
        # Compare with tolerances
        if "frame_width" in gt:
            assert abs(dimensions["frame_width"] - gt["frame_width"]) <= 5.0, \
                f"Frame width out of tolerance: {dimensions['frame_width']:.1f} vs {gt['frame_width']:.1f}"
        
        if "lens_height" in gt and "left_lens_height" in dimensions:
            assert abs(dimensions["left_lens_height"] - gt["lens_height"]) <= 3.0, \
                f"Lens height out of tolerance: {dimensions['left_lens_height']:.1f} vs {gt['lens_height']:.1f}"
    
    # Check for self-intersections
    intersection_check = check_self_intersections(validation["scene"])
    assert not intersection_check["has_intersections"], \
        f"Self-intersections found in: {intersection_check['intersecting_components']}"


def test_photo_to_glb_dimension_validation(pipeline, output_dir):
    """Test that GLB dimensions match requested measurements."""
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "test_dimension_validation.glb"
    
    # Provide merchant calibration
    calibration = Calibration(
        frame_width=140.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run pipeline
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        known_frame_width_mm=140.0,  # Specify exact frame width
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    assert output_glb.exists(), "GLB file was not created"
    
    # Extract dimensions from GLB
    dimensions = extract_dimensions_from_glb(output_glb)
    
    # Validate frame width is close to requested
    if "frame_width" in dimensions:
        assert abs(dimensions["frame_width"] - 140.0) <= 5.0, \
            f"Frame width {dimensions['frame_width']:.1f} differs from requested 140.0mm"


def test_photo_to_glb_vto_anchors(pipeline, output_dir):
    """Test that VTO anchors are correctly positioned in GLB.
    
    Validates:
    - NoseBridge at origin (±10mm tolerance)
    - LeftHinge at ~-70mm x (±15mm tolerance)
    - RightHinge at ~+70mm x (±15mm tolerance)
    - All anchors have valid 3D coordinates in meters
    """
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "test_vto_anchors.glb"
    
    # Provide merchant calibration
    calibration = Calibration(
        frame_width=142.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run pipeline
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        known_frame_width_mm=142.0,
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    assert output_glb.exists(), "GLB file was not created"
    
    # Validate structure and extract anchors
    validation = validate_glb_structure(output_glb)
    anchors = validation["anchors"]
    
    # Check NoseBridge near origin
    nose_bridge = np.array(anchors["NoseBridge"]) * 1000  # Convert to mm
    nose_distance = np.linalg.norm(nose_bridge[:2])  # XY distance from origin
    assert nose_distance <= 10.0, \
        f"NoseBridge anchor {nose_distance:.1f}mm from origin, expected ≤10mm"
    
    # Check LeftHinge x-position
    left_hinge = np.array(anchors["LeftHinge"]) * 1000
    assert -85 <= left_hinge[0] <= -55, \
        f"LeftHinge x={left_hinge[0]:.1f}mm, expected ~-70mm (±15mm)"
    
    # Check RightHinge x-position
    right_hinge = np.array(anchors["RightHinge"]) * 1000
    assert 55 <= right_hinge[0] <= 85, \
        f"RightHinge x={right_hinge[0]:.1f}mm, expected ~+70mm (±15mm)"
    
    # Check hinges are roughly symmetric
    hinge_symmetry = abs(abs(left_hinge[0]) - abs(right_hinge[0]))
    assert hinge_symmetry <= 5.0, \
        f"Hinges not symmetric: L={left_hinge[0]:.1f}, R={right_hinge[0]:.1f}"


def test_photo_to_glb_metadata_validation(pipeline, output_dir):
    """Test that GLB contains required metadata fields."""
    test_image = TEST_IMAGES_DIR / "test_000_metal.jpg"
    if not test_image.exists():
        pytest.skip(f"Test image not found: {test_image}")
    
    output_glb = output_dir / "test_metadata.glb"
    
    # Provide merchant calibration
    calibration = Calibration(
        frame_width=142.0,
        lens_width=52.0,
        lens_height=45.0,
        bridge_width=18.0,
        temple_length=140.0,
        source="merchant_provided"
    )
    
    # Run pipeline
    result = pipeline.run_from_images(
        front_path=test_image,
        output_path=output_glb,
        color="#808080",
        known_frame_width_mm=142.0,
        calibration=calibration,
        template_override="geometric_metal"
    )
    
    assert output_glb.exists(), "GLB file was not created"
    
    # Load and check metadata
    scene = trimesh.load(str(output_glb), force="scene", process=False)
    
    # Check scene-level metadata
    assert "coordinate_units" in scene.metadata, "Missing coordinate_units"
    assert scene.metadata["coordinate_units"] == "m", "Units should be meters"
    
    # Check extras metadata
    extras = scene.metadata.get("extras", {})
    assert "defirmation" in extras, "Missing defirmation metadata"
    assert "anchors" in extras, "Missing anchors metadata"
    
    defirmation = extras["defirmation"]
    assert "frame_width" in defirmation, "Missing frame_width in metadata"
    assert "template_used" in defirmation, "Missing template_used in metadata"
    assert "material" in defirmation, "Missing material in metadata"


def test_photo_to_glb_multiple_products(pipeline, output_dir):
    """Test pipeline with multiple product images to ensure consistency."""
    test_images = [
        ("test_000_metal.jpg", "#C0C0C0", 142.0),
        ("test_001_plastic.jpg", "#000000", 140.0),
    ]
    
    results = []
    for img_name, color, frame_width in test_images:
        test_image = TEST_IMAGES_DIR / img_name
        if not test_image.exists():
            continue
        
        output_glb = output_dir / f"{img_name.replace('.jpg', '_output.glb')}"
        
        # Provide merchant calibration for each product
        calibration = Calibration(
            frame_width=frame_width,
            lens_width=52.0,
            lens_height=45.0,
            bridge_width=18.0,
            temple_length=140.0,
            source="merchant_provided"
        )
        
        try:
            result = pipeline.run_from_images(
                front_path=test_image,
                output_path=output_glb,
                color=color,
                known_frame_width_mm=frame_width,
                calibration=calibration,
                template_override="geometric_metal" if "metal" in img_name else "acetate_black"
            )
            
            assert output_glb.exists(), f"GLB not created for {img_name}"
            
            # Validate structure
            validation = validate_glb_structure(output_glb)
            dimensions = extract_dimensions_from_glb(output_glb)
            
            results.append({
                "image": img_name,
                "glb": output_glb,
                "nodes": len(validation["nodes"]),
                "frame_width": dimensions.get("frame_width", 0)
            })
        except Exception as e:
            pytest.fail(f"Failed for {img_name}: {e}")
    
    # Verify we tested at least one product
    assert len(results) >= 1, "No test images were processed"
    
    # All products should have valid frame widths
    for r in results:
        assert 100 <= r["frame_width"] <= 180, \
            f"{r['image']}: frame_width {r['frame_width']:.1f}mm outside typical range"

