"""Validate template metadata JSON schema compliance."""

import json
import sys
from pathlib import Path

# Required schema keys
REQUIRED_KEYS = {
    "name",
    "shape",
    "material",
    "dimensions",
    "parts",
    "glb_file"
}

REQUIRED_DIMENSION_KEYS = {
    "frame_width",
    "lens_width",
    "lens_height",
    "bridge_width",
    "temple_length"
}


def validate_template_schema(json_path: Path) -> dict:
    """Validate a single template JSON file."""
    result = {
        "path": str(json_path),
        "name": json_path.stem,
        "valid": True,
        "missing_keys": [],
        "missing_dimension_keys": [],
        "errors": []
    }
    
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        
        # Check required top-level keys
        missing = REQUIRED_KEYS - set(data.keys())
        if missing:
            result["missing_keys"] = sorted(missing)
            result["valid"] = False
        
        # Check dimensions
        if "dimensions" in data:
            if not isinstance(data["dimensions"], dict):
                result["errors"].append("dimensions is not a dict")
                result["valid"] = False
            else:
                missing_dims = REQUIRED_DIMENSION_KEYS - set(data["dimensions"].keys())
                if missing_dims:
                    result["missing_dimension_keys"] = sorted(missing_dims)
                    result["valid"] = False
                
                # Check dimension values are numeric and positive
                for key in REQUIRED_DIMENSION_KEYS:
                    if key in data["dimensions"]:
                        val = data["dimensions"][key]
                        if not isinstance(val, (int, float)) or val <= 0:
                            result["errors"].append(f"dimensions.{key} is not a positive number: {val}")
                            result["valid"] = False
        
        # Check parts is a non-empty list
        if "parts" in data:
            if not isinstance(data["parts"], list):
                result["errors"].append("parts is not a list")
                result["valid"] = False
            elif len(data["parts"]) == 0:
                result["errors"].append("parts list is empty")
                result["valid"] = False
        
    except json.JSONDecodeError as e:
        result["valid"] = False
        result["errors"].append(f"JSON decode error: {e}")
    except Exception as e:
        result["valid"] = False
        result["errors"].append(f"Unexpected error: {e}")
    
    return result


def main():
    """Validate all template metadata files."""
    templates_dir = Path(__file__).resolve().parents[2] / "templates"
    
    print("=" * 70)
    print("Template Metadata Schema Validation")
    print("=" * 70)
    print(f"\nTemplates directory: {templates_dir}\n")
    
    results = []
    valid_count = 0
    invalid_count = 0
    
    # Find all JSON files (excluding non-template files)
    non_template_files = {"templates.json", "registry.json"}
    
    for json_path in sorted(templates_dir.glob("*.json")):
        if json_path.name in non_template_files:
            continue
        
        result = validate_template_schema(json_path)
        results.append(result)
        
        if result["valid"]:
            print(f"✓ {result['name']}")
            valid_count += 1
        else:
            print(f"✗ {result['name']}")
            if result["missing_keys"]:
                print(f"    Missing keys: {', '.join(result['missing_keys'])}")
            if result["missing_dimension_keys"]:
                print(f"    Missing dimension keys: {', '.join(result['missing_dimension_keys'])}")
            if result["errors"]:
                for error in result["errors"]:
                    print(f"    Error: {error}")
            invalid_count += 1
    
    print(f"\n{'=' * 70}")
    print(f"Summary: {valid_count} valid, {invalid_count} invalid")
    print("=" * 70)
    
    # Save validation report
    report = {
        "valid_templates": [r["name"] for r in results if r["valid"]],
        "invalid_templates": [r for r in results if not r["valid"]],
        "total_valid": valid_count,
        "total_invalid": invalid_count
    }
    
    report_path = templates_dir.parent / "backend" / "template_library" / "template_validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✓ Validation report saved to {report_path}")
    
    return 0 if invalid_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
