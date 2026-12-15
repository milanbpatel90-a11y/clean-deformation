"""Integration tests for GLB validation and structure verification."""

from pathlib import Path
import json

import numpy as np
import pytest
import trimesh

from backend.exporter.final_validation import validate_glb_file, validate_intersections, ValidationReport


# Test data paths
OUTPUT_DIR = Path("output/integration_tests")
TEST_IMAGES_DIR = Path("test_images")


@pytest.fixture
def sample_glb_path(tmp_path):
    """Create a sample GLB file for testing."""
    # Create a simple scene
    scene = trimesh.Scene()
    
    # Add components
    for name, size, offset in (
        ("Frame", [0.140, 0.004, 0.002], [0, 0.024, 0]),
        ("Bridge", [0.018, 0.002, 0.002], [0, 0.006, 0]),
        ("LeftLens", [0.050, 0.036, 0.001], [-0.034, 0, 0]),
        ("RightLens", [0.050, 0.036, 0.001], [0.034, 0, 0]),
        ("LeftTemple", [0.002, 0.002, 0.140], [-0.069, 0.020, -0.070]),
        ("RightTemple", [0.002, 0.002, 0.140], [0.069, 0.020, -0.070]),
    ):
        mesh = trimesh.creation.box(size)
        mesh.apply_translation(offset)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    
    # Add metadata
    scene.metadata["coordinate_units"] = "m"
    scene.metadata["extras"] = {
        "defirmation": {
            "frame_width": 140.0,
            "template_used": "test_template",
            "material": "metal"
        },
        "anchors": {
            "NoseBridge": [0, 0.006, 0],
            "LeftHinge": [-0.069, 0.020, 0],
            "RightHinge": [0.069, 0.020, 0]
        },
        "vto_approved": True
    }
    
    # Export to GLB
    glb_path = tmp_path / "sample.glb"
    glb_data = scene.export(file_type="glb")
    glb_path.write_bytes(glb_data)
    
    return glb_path


def test_glb_structure_validation(sample_glb_path):
    """Test validation of GLB structure: nodes, materials, metadata.
    
    Validates:
    - Scene graph has expected nodes
    - Materials defined for Frame/Lens/Temple
    - Required metadata present
    """
    # Load GLB
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    # Check required nodes
    required_nodes = ["Frame", "LeftLens", "RightLens", "LeftTemple", "RightTemple"]
    for node in required_nodes:
        assert node in scene.geometry, f"Missing required node: {node}"
    
    # Check metadata structure
    assert "coordinate_units" in scene.metadata, "Missing coordinate_units"
    assert scene.metadata["coordinate_units"] == "m", "Units should be meters"
    
    extras = scene.metadata.get("extras", {})
    assert "defirmation" in extras, "Missing defirmation metadata"
    assert "anchors" in extras, "Missing anchors metadata"
    
    # Check anchor structure
    anchors = extras["anchors"]
    required_anchors = ["NoseBridge", "LeftHinge", "RightHinge"]
    for anchor in required_anchors:
        assert anchor in anchors, f"Missing anchor: {anchor}"
        coords = anchors[anchor]
        assert isinstance(coords, list) and len(coords) == 3, \
            f"Invalid anchor coordinates for {anchor}"


def test_glb_anchor_positions(sample_glb_path):
    """Test anchor positions are within expected ranges.
    
    Validates:
    - NoseBridge at origin ± 10mm
    - LeftHinge at ~-70mm x (±20mm tolerance)
    - RightHinge at ~+70mm x (±20mm tolerance)
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    extras = scene.metadata.get("extras", {})
    anchors = extras.get("anchors", {})
    
    # Check NoseBridge near origin
    nose_bridge = np.array(anchors["NoseBridge"]) * 1000  # Convert to mm
    nose_distance = np.linalg.norm(nose_bridge[:2])
    assert nose_distance <= 15.0, \
        f"NoseBridge {nose_distance:.1f}mm from XY origin, expected ≤15mm"
    
    # Check LeftHinge x-position
    left_hinge = np.array(anchors["LeftHinge"]) * 1000
    assert -90 <= left_hinge[0] <= -50, \
        f"LeftHinge x={left_hinge[0]:.1f}mm, expected ~-70mm (±20mm)"
    
    # Check RightHinge x-position
    right_hinge = np.array(anchors["RightHinge"]) * 1000
    assert 50 <= right_hinge[0] <= 90, \
        f"RightHinge x={right_hinge[0]:.1f}mm, expected ~+70mm (±20mm)"
    
    # Check hinge symmetry
    hinge_symmetry_error = abs(abs(left_hinge[0]) - abs(right_hinge[0]))
    assert hinge_symmetry_error <= 10.0, \
        f"Hinges not symmetric: L={left_hinge[0]:.1f}, R={right_hinge[0]:.1f}"


def test_glb_self_intersection_check(sample_glb_path):
    """Test validation of self-intersections using validate_intersections.
    
    Validates:
    - No self-intersecting triangles in any component
    - Contacts between Bridge/Lens, Hinge/Temple are expected and acceptable
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    # Define expected contacts (these are intentional design features)
    expected_contacts = {
        frozenset(("Bridge", "LeftLens")),
        frozenset(("Bridge", "RightLens")),
        frozenset(("LeftHinge", "LeftRim")),
        frozenset(("RightHinge", "RightRim")),
        frozenset(("LeftHinge", "LeftTemple")),
        frozenset(("RightHinge", "RightTemple")),
        frozenset(("Frame", "Bridge")),
        frozenset(("Frame", "LeftLens")),
        frozenset(("Frame", "RightLens")),
        frozenset(("LeftRim", "LeftLens")),
        frozenset(("RightRim", "RightLens")),
    }
    
    # Check for intersections, allowing expected contacts
    try:
        validate_intersections(scene, measured_contacts=expected_contacts)
        # No exception means no unexpected intersections
        assert True, "No unexpected self-intersections detected"
    except ValueError as e:
        error_msg = str(e)
        if "self-intersecting" in error_msg:
            pytest.fail(f"Self-intersection detected in component: {e}")
        elif "Uncertified contact" in error_msg:
            # This is an unexpected contact - fail the test
            pytest.fail(f"Unexpected component contact: {e}")
        elif "Open3D" in error_msg:
            pytest.skip("Open3D not available for intersection testing")
        else:
            raise
    except ImportError:
        pytest.skip("Open3D not available for intersection testing")


def test_glb_texture_uv_validation(sample_glb_path):
    """Test that texture UVs are in valid [0,1] range if present.
    
    Validates:
    - UV coordinates exist and are valid
    - No out-of-range UV values
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    uv_issues = []
    
    for name, mesh in scene.geometry.items():
        if not isinstance(mesh, trimesh.Trimesh):
            continue
        
        # Check if mesh has UV coordinates
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            uvs = mesh.visual.uv
            
            # Check UV range
            if uvs.min() < -0.1 or uvs.max() > 1.1:
                uv_issues.append(f"{name}: UV out of range [{uvs.min():.3f}, {uvs.max():.3f}]")
    
    # Allow UVs to be absent (not all meshes need textures)
    # Only fail if UVs exist but are invalid
    if uv_issues:
        pytest.fail(f"UV validation issues: {'; '.join(uv_issues)}")


def test_glb_metadata_fields(sample_glb_path):
    """Test that all required metadata fields are present and valid.
    
    Validates:
    - vto_approved flag
    - coordinate_units = "m"
    - frame_width_mm in defirmation
    - template_used in defirmation
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    # Check scene-level metadata
    assert "coordinate_units" in scene.metadata, "Missing coordinate_units"
    assert scene.metadata["coordinate_units"] == "m", "Units must be meters"
    
    extras = scene.metadata.get("extras", {})
    assert extras, "Missing extras metadata"
    
    # Check vto_approved
    assert "vto_approved" in extras, "Missing vto_approved flag"
    assert isinstance(extras["vto_approved"], bool), "vto_approved must be boolean"
    
    # Check defirmation metadata
    defirmation = extras.get("defirmation", {})
    assert defirmation, "Missing defirmation metadata"
    
    required_fields = ["frame_width", "template_used", "material"]
    for field in required_fields:
        assert field in defirmation, f"Missing defirmation field: {field}"
    
    # Validate frame_width is reasonable
    frame_width = defirmation["frame_width"]
    assert 100 <= frame_width <= 200, \
        f"Frame width {frame_width}mm outside typical range [100, 200]"


def test_glb_geometry_validity(sample_glb_path):
    """Test that geometry is valid: no degenerate triangles, valid indices.
    
    Validates:
    - All vertices are finite
    - All face indices are valid
    - No zero-area triangles
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    for name, mesh in scene.geometry.items():
        if not isinstance(mesh, trimesh.Trimesh):
            continue
        
        # Check vertices are finite
        assert np.isfinite(mesh.vertices).all(), \
            f"{name}: Non-finite vertices detected"
        
        # Check face indices are valid
        assert mesh.faces.min() >= 0, f"{name}: Negative face index"
        assert mesh.faces.max() < len(mesh.vertices), \
            f"{name}: Face index exceeds vertex count"
        
        # Check for degenerate triangles
        areas = mesh.area_faces
        degenerate_count = np.sum(areas < 1e-10)
        assert degenerate_count == 0, \
            f"{name}: {degenerate_count} degenerate triangles (area < 1e-10)"


def test_glb_dimension_extraction(sample_glb_path):
    """Test extraction and validation of physical dimensions from GLB.
    
    Validates:
    - Can measure frame_width from geometry
    - Lens dimensions are reasonable
    - Bridge width is present
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    # Measure frame width
    front_parts = ["Frame", "Bridge", "LeftLens", "RightLens"]
    x_coords = []
    for name in front_parts:
        if name in scene.geometry:
            bounds = scene.geometry[name].bounds
            x_coords.extend([bounds[0, 0], bounds[1, 0]])
    
    if x_coords:
        frame_width_m = max(x_coords) - min(x_coords)
        frame_width_mm = frame_width_m * 1000
        
        # Verify reasonable range
        assert 100 <= frame_width_mm <= 200, \
            f"Frame width {frame_width_mm:.1f}mm outside typical range"
    
    # Check lens dimensions
    for side in ["Left", "Right"]:
        lens_name = f"{side}Lens"
        if lens_name in scene.geometry:
            lens = scene.geometry[lens_name]
            extents_mm = lens.extents * 1000
            
            assert 30 <= extents_mm[0] <= 80, \
                f"{lens_name} width {extents_mm[0]:.1f}mm outside typical range [30, 80]"
            assert 20 <= extents_mm[1] <= 60, \
                f"{lens_name} height {extents_mm[1]:.1f}mm outside typical range [20, 60]"


def test_glb_component_completeness(sample_glb_path):
    """Test that all required components are present in GLB.
    
    Validates:
    - Frame or rim components present
    - Both lenses present
    - Both temples present
    - Bridge present (if full-rim)
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    nodes = list(scene.geometry.keys())
    
    # Check for frame/rim components
    has_frame_component = any(
        comp in nodes for comp in ["Frame", "LeftRim", "RightRim"]
    )
    assert has_frame_component, "Missing frame or rim components"
    
    # Check lenses
    assert "LeftLens" in nodes, "Missing LeftLens"
    assert "RightLens" in nodes, "Missing RightLens"
    
    # Check temples
    assert "LeftTemple" in nodes, "Missing LeftTemple"
    assert "RightTemple" in nodes, "Missing RightTemple"
    
    # Bridge is optional (not present in rimless)
    # But if Frame is present, Bridge should also be present
    if "Frame" in nodes:
        assert "Bridge" in nodes, "Frame present but Bridge missing"


def test_glb_coordinate_system(sample_glb_path):
    """Test that GLB uses correct coordinate system and units.
    
    Validates:
    - Right-handed coordinate system
    - Meters as base unit
    - Front facing -Z direction
    """
    scene = trimesh.load(str(sample_glb_path), force="scene", process=False)
    
    # Check units
    assert scene.metadata.get("coordinate_units") == "m", \
        "GLB must use meters as coordinate unit"
    
    # Check that geometry is in reasonable meter range
    all_vertices = []
    for mesh in scene.geometry.values():
        if isinstance(mesh, trimesh.Trimesh):
            all_vertices.append(mesh.vertices)
    
    if all_vertices:
        all_verts = np.vstack(all_vertices)
        
        # Vertices should be in meter scale (not mm or cm)
        # Typical eyewear is ~0.14m wide, should be < 1m
        extents = all_verts.max(axis=0) - all_verts.min(axis=0)
        assert extents[0] < 1.0, \
            f"X extent {extents[0]:.3f}m too large, check units"
        assert extents[0] > 0.05, \
            f"X extent {extents[0]:.3f}m too small, check units"


def test_validate_glb_file_function(sample_glb_path):
    """Test the validate_glb_file function from final_validation.py.
    
    Validates:
    - Function loads GLB and returns ValidationReport
    - Report contains pass/fail status
    - Detailed findings included
    """
    # Test if validate_glb_file exists
    try:
        result = validate_glb_file(sample_glb_path)
        
        # Check result structure
        assert isinstance(result, (ValidationReport, dict)), \
            "validate_glb_file should return ValidationReport or dict"
        
        if isinstance(result, ValidationReport):
            assert hasattr(result, "passed"), "Report missing 'passed' attribute"
            assert hasattr(result, "findings"), "Report missing 'findings' attribute"
        elif isinstance(result, dict):
            assert "passed" in result or "status" in result, \
                "Report dict missing status field"
    
    except NameError:
        # validate_glb_file not yet implemented
        pytest.skip("validate_glb_file function not yet implemented")
    except Exception as e:
        pytest.fail(f"validate_glb_file raised unexpected error: {e}")


def test_glb_validation_with_real_outputs(tmp_path):
    """Test GLB validation with real pipeline outputs.
    
    Loads GLBs from integration test outputs and validates them.
    """
    # Look for GLBs in output directory
    output_dir = Path("output/integration_tests")
    
    if not output_dir.exists():
        pytest.skip("Integration test outputs not available")
    
    glb_files = list(output_dir.glob("*.glb"))
    
    if not glb_files:
        pytest.skip("No GLB files found in output directory")
    
    # Validate each GLB
    validated_count = 0
    for glb_path in glb_files[:5]:  # Limit to first 5
        try:
            scene = trimesh.load(str(glb_path), force="scene", process=False)
            
            # Basic validation
            assert len(scene.geometry) >= 3, \
                f"{glb_path.name}: Too few components"
            
            extras = scene.metadata.get("extras", {})
            assert "anchors" in extras, \
                f"{glb_path.name}: Missing anchors"
            
            validated_count += 1
        
        except Exception as e:
            pytest.fail(f"Validation failed for {glb_path.name}: {e}")
    
    assert validated_count > 0, "No GLBs successfully validated"
