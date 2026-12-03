"""Test template GLB fallback behavior."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.template_library.loader import TemplateLibrary


def test_fallback_behavior():
    """Test that missing GLB files fall back to geometric_metal.glb."""
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    
    print("=" * 70)
    print("Testing GLB Fallback Behavior")
    print("=" * 70)
    
    # Check if geometric_metal.glb exists (this is the default fallback)
    default_fallback = templates_dir / "geometric_metal.glb"
    print(f"\nDefault fallback GLB: {default_fallback}")
    print(f"Exists: {default_fallback.exists()}")
    
    if not default_fallback.exists():
        print("\n✗ FAIL: Default fallback geometric_metal.glb does not exist!")
        return 1
    
    # Test by checking which templates use fallback
    library = TemplateLibrary()
    templates = library.list_templates()
    
    print(f"\nAnalyzing {len(templates)} templates for fallback usage:\n")
    
    fallback_users = []
    
    for name in templates:
        # Read metadata to check declared GLB vs actual GLB used
        meta_path = templates_dir / f"{name}.json"
        with open(meta_path, encoding="utf-8") as f:
            data = json.load(f)
        
        declared_glb = data.get("glb_file", f"{name}.glb")
        declared_path = templates_dir / Path(declared_glb).name
        
        template = library.load(name)
        actual_glb = Path(template.glb_path)
        
        if declared_path.name != actual_glb.name:
            print(f"  {name}:")
            print(f"    Declared: {declared_glb}")
            print(f"    Declared exists: {declared_path.exists()}")
            print(f"    Actual used: {actual_glb.name}")
            print(f"    ✓ Fallback working")
            fallback_users.append(name)
    
    if fallback_users:
        print(f"\n✓ Fallback mechanism working for {len(fallback_users)} templates:")
        for name in fallback_users:
            print(f"    - {name}")
    else:
        print("\n✓ All templates have their declared GLB files")
        print("  (No fallback needed)")
    
    # Test explicit missing file scenario
    print(f"\n{'=' * 70}")
    print("Testing explicit missing GLB scenario:")
    print("=" * 70)
    
    # Create a temporary template JSON with non-existent GLB
    test_template_path = templates_dir / "test_missing_glb.json"
    test_data = {
        "name": "test_missing_glb",
        "shape": "rectangle",
        "material": "metal",
        "glb_file": "this_file_does_not_exist_12345.glb",
        "fallback_glb": "geometric_metal.glb",
        "dimensions": {
            "frame_width": 135.0,
            "lens_width": 50.0,
            "lens_height": 40.0,
            "bridge_width": 18.0,
            "temple_length": 140.0
        },
        "parts": ["Frame"]
    }
    
    try:
        # Write test template
        with open(test_template_path, "w", encoding="utf-8") as f:
            json.dump(test_data, f, indent=2)
        
        # Try to load it
        test_library = TemplateLibrary()
        test_template = test_library.load("test_missing_glb")
        
        print(f"\nTest template loaded:")
        print(f"  Declared GLB: {test_data['glb_file']}")
        print(f"  Actual GLB used: {Path(test_template.glb_path).name}")
        
        if Path(test_template.glb_path).name == "geometric_metal.glb":
            print(f"  ✓ Fallback to geometric_metal.glb working correctly")
            result = 0
        else:
            print(f"  ✗ FAIL: Expected geometric_metal.glb, got {Path(test_template.glb_path).name}")
            result = 1
            
    finally:
        # Clean up test file
        if test_template_path.exists():
            test_template_path.unlink()
            print(f"\n✓ Cleaned up test template file")
    
    print(f"\n{'=' * 70}")
    print("Fallback behavior validation complete")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    sys.exit(test_fallback_behavior())
