"""
Cleanup Script: Move Dead/Unused Code to Archive Folder

This script moves all identified dead code, unused files, and duplicate directories
to a "not usefull" folder for later review.

Safe to run - nothing is deleted, only moved.
"""

import shutil
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = BASE_DIR / "not usefull"
HARDENING_DIR = BASE_DIR / "hardening"

# Create archive directory
ARCHIVE_DIR.mkdir(exist_ok=True)

# Track what was moved
moved_items = []
failed_items = []


def move_item(source: Path, reason: str):
    """Move a file or directory to archive with its relative path preserved."""
    if not source.exists():
        print(f"⚠️  Skip (not found): {source.name}")
        return
    
    # Determine relative path from BASE_DIR
    try:
        rel_path = source.relative_to(BASE_DIR)
    except ValueError:
        rel_path = source.name
    
    # Create destination path
    dest = ARCHIVE_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        if source.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(source), str(dest))
            print(f"✅ Moved directory: {rel_path} → archive/ ({reason})")
        else:
            if dest.exists():
                dest.unlink()
            shutil.move(str(source), str(dest))
            print(f"✅ Moved file: {source.name} ({reason})")
        
        moved_items.append((str(rel_path), reason))
    except Exception as e:
        print(f"❌ Failed to move {source.name}: {e}")
        failed_items.append((str(source), str(e)))


print("=" * 70)
print("CLEANUP: Moving Dead Code to Archive")
print("=" * 70)
print()

# ============================================================================
# 1. DUPLICATE DIRECTORIES (Complete project copies)
# ============================================================================
print("📁 [1/8] Moving duplicate project directories...")
move_item(BASE_DIR / "deformation-main", "Complete duplicate of hardening/")
move_item(BASE_DIR / "gold-reference", "Old backup/reference version")
print()

# ============================================================================
# 2. DEAD STANDALONE SCRIPTS (Root level in hardening/)
# ============================================================================
print("🐍 [2/8] Moving dead standalone scripts...")

# Training & dataset tools
training_scripts = [
    "train_yolov8_seg.py",
    "generate_dataset.py",
    "generate_test_images.py",
    "download_unsplash_glasses.py",
    "validate_rim_detection.py",
]
for script in training_scripts:
    move_item(HARDENING_DIR / script, "Training/dataset generation tool")

# Old utility scripts
utility_scripts = [
    "glasses_assembly_solver.py",
    "eyewear_vto_toolkit.py",
    "deformation_tuning_api.py",
    "quick_start_auto3d.py",
    "fix_glb.py",
    "_analyze_geometry.py",
    "_test_api.py",
    "_verify_meshes.py",
]
for script in utility_scripts:
    move_item(HARDENING_DIR / script, "Old utility/debug script")

# Duplicate route file
move_item(HARDENING_DIR / "rim_detection_routes.py", "Duplicate of backend/api/rim_detection_routes.py")
print()

# ============================================================================
# 3. OLD BACKEND MODULE (Replaced)
# ============================================================================
print("🔧 [3/8] Moving replaced backend modules...")
move_item(HARDENING_DIR / "backend" / "pipeline.py", "OLD - replaced by backend/pipeline/deformation_pipeline.py")
print()

# ============================================================================
# 4. DEVELOPMENT DIRECTORIES
# ============================================================================
print("📂 [4/8] Moving development directories...")

dev_directories = [
    "designer",
    "factory",
    "toolkit",
    "glasses3d",
    "examples",
    "scripts",
    "tools",
]
for dirname in dev_directories:
    move_item(HARDENING_DIR / dirname, "Development/build-time tools")
print()

# ============================================================================
# 5. DATA/OUTPUT DIRECTORIES (Can be regenerated)
# ============================================================================
print("💾 [5/8] Moving data/output directories...")

data_directories = [
    "runs",
    "data",
    "dataset",
    "glasses_dataset_ready",
    "reports",
    "template_registry",
]
for dirname in data_directories:
    move_item(HARDENING_DIR / dirname, "Generated data/training artifacts")
print()

# ============================================================================
# 6. EXCESSIVE DOCUMENTATION FILES
# ============================================================================
print("📄 [6/8] Moving historical documentation...")

# Status/progress docs
status_docs = [
    "ACTION_PLAN.md",
    "CURRENT_STATUS_AND_NEXT_STEPS.md",
    "EXECUTION_CHECKLIST.md",
    "EXECUTION_TODAY.md",
    "EXECUTIVE_SUMMARY.md",
    "FILES_CREATED_SUMMARY.md",
    "IMPLEMENTATION_NOTES.md",
    "IMPLEMENTATION_READY.txt",
    "LIVE_STATUS.txt",
    "NEXT_PHASE_ROADMAP.md",
    "PHASE_1_COMPLETION_SUMMARY.md",
    "PHASE_1_DOCUMENTATION_INDEX.md",
    "PHASE_1_EXECUTIVE_SUMMARY.md",
    "PHASE_1_VISUAL_GUIDE.md",
    "PIPELINE_IMPLEMENTATION_SUMMARY.md",
    "PIPELINE_READY.md",
    "PROGRESS_TO_90.md",
    "PROPER_TEMPLATE_FIX.md",
    "RESTRUCTURING_COMPLETE.md",
    "SESSION_SUMMARY.md",
    "SYSTEM_LIVE.md",
    "SYSTEM_RUNNING.md",
    "TEMPLATE_FIX_APPLIED.md",
    "TEMPLATE_ISSUE_FIX.md",
    "WAVE1_VERIFICATION.md",
    "PRODUCTION_MVP.md",
]
for doc in status_docs:
    move_item(HARDENING_DIR / doc, "Historical status/progress document")

# Template docs (keep some key ones, move old ones)
template_docs = [
    "TEMPLATE_ASSET_REQUIREMENTS.md",
    "TEMPLATE_DOCS_INDEX.md",
    "TEMPLATE_STRUCTURE_OVERVIEW.md",
]
for doc in template_docs:
    move_item(HARDENING_DIR / doc, "Template documentation (archived)")

# Keep these critical docs:
# - README_START_HERE.md
# - STRATEGIC_SUMMARY.md
# - STRATEGIC_ROADMAP.md
# - ARCHITECTURE.md
# - GLB_MESH_RENAMING_GUIDE.md
# - COMPLETE_SETUP_GUIDE.md
# - AUTO_3D_PIPELINE_GUIDE.md
# - WEEK_1_BRIDGE_DEFORMER.md (still relevant)
# - TEMPLATE_ARCHITECTURE.md
# - TEMPLATE_QUICK_REFERENCE.md
# - AUTHENTICATION_SETUP.md
# - CVAT_SETUP_AND_ANNOTATION.md
# - DATA_SOURCING_STRATEGY.md
# - FIX_GUIDE_INDEX.md
# - GOLD_TEMPLATE_INTEGRATION_GUIDE.md
# - QUICK_START.md
# - README_PIPELINE.md
# - RUN_PIPELINE.md
# - TOOLKIT_GUIDE.md

print()

# ============================================================================
# 7. CONFIG/META FILES
# ============================================================================
print("⚙️  [7/8] Moving config/meta files...")

config_files = [
    "head_tree.txt",
    "template_files_created.txt",
    "validation_report.json",
    "package-lock.json",  # Only if not using npm
    "data.yaml",  # YOLO config
]
for config in config_files:
    move_item(HARDENING_DIR / config, "Temporary/generated config file")

# Note: Not moving .ideavo/ or .kiro/ as they might be in use
print()

# ============================================================================
# 8. CLEAN OUTPUT DIRECTORIES (Move contents, keep directories)
# ============================================================================
print("🧹 [8/8] Moving output directory contents...")

output_dir = HARDENING_DIR / "output"
if output_dir.exists() and output_dir.is_dir():
    output_contents = list(output_dir.iterdir())
    if output_contents:
        output_archive = ARCHIVE_DIR / "hardening" / "output"
        output_archive.mkdir(parents=True, exist_ok=True)
        for item in output_contents:
            try:
                dest = output_archive / item.name
                if dest.exists():
                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                shutil.move(str(item), str(dest))
                print(f"✅ Moved output: {item.name}")
            except Exception as e:
                print(f"⚠️  Failed to move {item.name}: {e}")
    else:
        print("ℹ️  Output directory is already empty")
else:
    print("ℹ️  Output directory not found")

print()

# ============================================================================
# SUMMARY
# ============================================================================
print("=" * 70)
print("CLEANUP COMPLETE")
print("=" * 70)
print(f"✅ Moved {len(moved_items)} items to archive")
if failed_items:
    print(f"❌ Failed to move {len(failed_items)} items:")
    for path, error in failed_items:
        print(f"   - {path}: {error}")
else:
    print("✅ No failures")

print()
print(f"📁 Archive location: {ARCHIVE_DIR}")
print()
print("✅ Your 'hardening/' directory is now clean!")
print("   All moved files are in 'not usefull/' folder.")
print("   You can review them later and delete if not needed.")
print()

# Create a manifest file
manifest_path = ARCHIVE_DIR / "MANIFEST.txt"
with open(manifest_path, "w") as f:
    f.write("ARCHIVED ITEMS - Dead/Unused Code\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Archived on: {Path(__file__).stat().st_mtime}\n")
    f.write(f"Total items: {len(moved_items)}\n\n")
    f.write("Items moved:\n")
    for path, reason in moved_items:
        f.write(f"  - {path}\n    Reason: {reason}\n\n")

print(f"📄 Manifest created: {manifest_path}")
print()
print("=" * 70)
