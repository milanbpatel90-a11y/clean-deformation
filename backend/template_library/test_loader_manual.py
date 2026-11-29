"""Manual test script for TemplateLibrary validation."""

import sys
from pathlib import Path

# Add backend to path so imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.template_library.loader import TemplateLibrary


def main():
    """Test TemplateLibrary manually and report results."""
    print("=" * 70)
    print("TemplateLibrary Manual Validation")
    print("=" * 70)
    
    # Initialize library
    library = TemplateLibrary()
    print(f"\n✓ TemplateLibrary initialized")
    print(f"  Templates directory: {library.templates_dir}")
    
    # List templates
    templates = library.list_templates()
    print(f"\n✓ list_templates() returned {len(templates)} templates:")
    for name in templates:
        print(f"    - {name}")
    
    if not templates:
        print("\n✗ FAIL: No templates found!")
        return 1
    
    # Load each template
    print(f"\n{'=' * 70}")
    print("Loading and validating each template:")
    print("=" * 70)
    
    success_count = 0
    fail_count = 0
    failures = []
    
    for name in templates:
        try:
            template = library.load(name)
            glb_path = Path(template.glb_path)
            
            # Check required fields
            assert template.name, f"{name}: missing name"
            assert template.shape, f"{name}: missing shape"
            assert template.material, f"{name}: missing material"
            assert template.glb_path, f"{name}: missing glb_path"
            assert template.dimensions, f"{name}: missing dimensions"
            assert template.parts, f"{name}: missing parts"
            
            # Check dimensions are populated
            dims = template.dimensions
            assert dims.frame_width > 0, f"{name}: invalid frame_width"
            assert dims.lens_width > 0, f"{name}: invalid lens_width"
            assert dims.lens_height > 0, f"{name}: invalid lens_height"
            assert dims.bridge_width > 0, f"{name}: invalid bridge_width"
            assert dims.temple_length > 0, f"{name}: invalid temple_length"
            
            # Check parts list is non-empty
            assert len(template.parts) > 0, f"{name}: empty parts list"
            
            # Check GLB exists
            if not glb_path.exists():
                print(f"  ✗ {name}: GLB file not found at {glb_path}")
                fail_count += 1
                failures.append({
                    "template": name,
                    "error": f"GLB file not found: {glb_path}"
                })
                continue
            
            print(f"  ✓ {name}")
            print(f"      Shape: {template.shape.value}, Material: {template.material.value}")
            print(f"      Dimensions: {dims.frame_width}×{dims.lens_height}mm")
            print(f"      Parts: {len(template.parts)}")
            print(f"      GLB: {glb_path.name} ({glb_path.stat().st_size / 1024:.1f} KB)")
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            fail_count += 1
            failures.append({
                "template": name,
                "error": str(e)
            })
    
    # Summary
    print(f"\n{'=' * 70}")
    print(f"Summary: {success_count} passed, {fail_count} failed")
    print("=" * 70)
    
    if failures:
        print("\nFailures:")
        for failure in failures:
            print(f"  - {failure['template']}: {failure['error']}")
        return 1
    
    print("\n✓ All templates validated successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
