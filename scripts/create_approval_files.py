"""Create approval.json files for certified templates."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

def create_approval(template_name):
    """Create approval.json for a template."""
    templates_dir = Path(__file__).parent.parent / "templates" / "production"
    template_dir = templates_dir / template_name
    
    report_path = Path(__file__).parent.parent / "reports" / f"{template_name}_cert.json"
    approval_path = template_dir / "approval.json"
    
    # Load certification report
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    
    # Compute evidence hash
    evidence_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
    
    approval = {
        "template_name": template_name,
        "certification_date": datetime(2024, 12, 15, 12, 21, 50).isoformat(),
        "technical_certification": True,
        "real_product_validation": False,
        "vto_validation": False,
        "evidence_sha256": evidence_sha256,
        "certification_summary": {
            "total_configurations_tested": report["total_configurations"],
            "configurations_passed": report["passed"],
            "configurations_failed": report["failed"]
        },
        "notes": (
            f"Synthetic template created for certification testing. "
            f"Technical validation complete with {report['passed']} verified configurations. "
            "PENDING real-product validation: This template requires validation against actual "
            "manufactured eyewear before production use. "
            "PENDING VTO validation: Virtual try-on acceptance testing not yet performed. "
            "PENDING commercial rights: No evidence of legitimate commercial use rights provided. "
            "Template geometry has warnings for temple centerline extraction and lens-rim collision "
            "detection - this is expected for synthetic test templates and must be resolved before "
            "production deployment."
        )
    }
    
    with open(approval_path, "w", encoding="utf-8") as f:
        json.dump(approval, f, indent=2)
    
    print(f"Created {approval_path}")
    print(f"  Technical certification: ✓")
    print(f"  Real product validation: PENDING")
    print(f"  VTO validation: PENDING")
    print(f"  Commercial rights: PENDING")


if __name__ == "__main__":
    for template_name in ["metal_rectangle_01", "metal_aviator_01", "browline_metal_01"]:
        create_approval(template_name)
        print()
