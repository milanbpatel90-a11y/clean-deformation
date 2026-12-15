"""Update template descriptors with certification results."""
import hashlib
import json
from pathlib import Path

def update_descriptor_with_certification(template_name):
    """Update descriptor.json with certification data."""
    templates_dir = Path(__file__).parent.parent / "templates" / "production"
    template_dir = templates_dir / template_name
    
    descriptor_path = template_dir / "descriptor.json"
    report_path = Path(__file__).parent.parent / "reports" / f"{template_name}_cert.json"
    glb_path = template_dir / "template.glb"
    
    # Load certification report
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    
    # Load descriptor
    with open(descriptor_path, encoding="utf-8") as f:
        descriptor = json.load(f)
    
    # Update descriptor with certification results
    descriptor["verified_configurations"] = report["verified_configurations"]
    descriptor["safe_ranges"] = report["safe_ranges"]
    descriptor["source_sha256"] = report["glb_sha256"]
    
    # Save updated descriptor
    with open(descriptor_path, "w", encoding="utf-8") as f:
        json.dump(descriptor, f, indent=2)
    
    print(f"Updated {descriptor_path}")
    print(f"  - {len(report['verified_configurations'])} verified configurations")
    print(f"  - {len(report['safe_ranges'])} safe range parameters")
    print(f"  - SHA256: {report['glb_sha256'][:16]}...")


if __name__ == "__main__":
    for template_name in ["metal_rectangle_01", "metal_aviator_01", "browline_metal_01"]:
        update_descriptor_with_certification(template_name)
        print()
