#!/usr/bin/env python3
"""Compare two GLB files and generate difference report."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def load_glb(path):
    """Load GLB file and return scene."""
    return trimesh.load(str(path), force="scene", process=False)


def compare_vertices(scene1, scene2):
    """Compare vertex positions between two scenes and compute RMS difference."""
    differences = {}
    
    # Find common geometry
    common_parts = set(scene1.geometry.keys()) & set(scene2.geometry.keys())
    
    for name in common_parts:
        mesh1 = scene1.geometry[name]
        mesh2 = scene2.geometry[name]
        
        if not isinstance(mesh1, trimesh.Trimesh) or not isinstance(mesh2, trimesh.Trimesh):
            continue
        
        # Check if meshes have same vertex count
        if mesh1.vertices.shape != mesh2.vertices.shape:
            differences[name] = {
                "status": "incompatible",
                "reason": f"Different vertex counts: {len(mesh1.vertices)} vs {len(mesh2.vertices)}"
            }
            continue
        
        # Compute RMS difference
        vertex_diff = mesh1.vertices - mesh2.vertices
        rms = np.sqrt(np.mean(np.sum(vertex_diff ** 2, axis=1)))
        max_diff = np.max(np.linalg.norm(vertex_diff, axis=1))
        
        differences[name] = {
            "status": "compared",
            "vertex_count": len(mesh1.vertices),
            "rms_difference_mm": float(rms * 1000),
            "max_difference_mm": float(max_diff * 1000)
        }
    
    return differences


def extract_dimensions(scene):
    """Extract physical dimensions from scene."""
    dimensions = {}
    
    # Frame width
    front_parts = ["Frame", "Bridge", "LeftLens", "RightLens", "LeftRim", "RightRim"]
    x_coords = []
    for name in front_parts:
        if name in scene.geometry:
            bounds = scene.geometry[name].bounds
            x_coords.extend([bounds[0, 0], bounds[1, 0]])
    
    if x_coords:
        dimensions["frame_width"] = (max(x_coords) - min(x_coords)) * 1000
    
    # Lens dimensions
    for side in ["Left", "Right"]:
        lens_name = f"{side}Lens"
        if lens_name in scene.geometry:
            extents = scene.geometry[lens_name].extents * 1000
            dimensions[f"{side.lower()}_lens_width"] = float(extents[0])
            dimensions[f"{side.lower()}_lens_height"] = float(extents[1])
    
    # Bridge width
    if "Bridge" in scene.geometry:
        dimensions["bridge_width"] = float(scene.geometry["Bridge"].extents[0] * 1000)
    
    # Temple length (approximate)
    for side in ["Left", "Right"]:
        temple_name = f"{side}Temple"
        if temple_name in scene.geometry:
            extents = scene.geometry[temple_name].extents * 1000
            dimensions[f"{side.lower()}_temple_length"] = float(max(extents))
    
    return dimensions


def compare_dimensions(dims1, dims2):
    """Compare dimension dictionaries."""
    comparison = {}
    
    all_keys = set(dims1.keys()) | set(dims2.keys())
    
    for key in all_keys:
        val1 = dims1.get(key)
        val2 = dims2.get(key)
        
        if val1 is None:
            comparison[key] = {"status": "missing_in_before", "after": val2}
        elif val2 is None:
            comparison[key] = {"status": "missing_in_after", "before": val1}
        else:
            diff = val2 - val1
            pct_change = (diff / val1 * 100) if val1 != 0 else 0
            comparison[key] = {
                "status": "compared",
                "before": round(val1, 2),
                "after": round(val2, 2),
                "difference": round(diff, 2),
                "percent_change": round(pct_change, 2)
            }
    
    return comparison


def extract_anchors(scene):
    """Extract VTO anchors from scene metadata."""
    extras = scene.metadata.get("extras", {})
    anchors = extras.get("anchors", {})
    
    # Convert to mm
    anchors_mm = {}
    for name, pos in anchors.items():
        anchors_mm[name] = [coord * 1000 for coord in pos]
    
    return anchors_mm


def generate_html_report(report_data, output_path):
    """Generate HTML report with comparison results."""
    html_template = """<!DOCTYPE html>
<html>
<head>
    <title>GLB Comparison Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }
        h2 { color: #555; margin-top: 30px; border-bottom: 2px solid #ddd; padding-bottom: 5px; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background-color: #4CAF50; color: white; }
        tr:hover { background-color: #f5f5f5; }
        .metric { display: inline-block; margin: 10px 20px; }
        .metric-label { font-weight: bold; color: #666; }
        .metric-value { font-size: 1.2em; color: #333; }
        .positive { color: #4CAF50; }
        .negative { color: #f44336; }
        .neutral { color: #666; }
        .summary { background: #e8f5e9; padding: 15px; border-radius: 5px; margin: 20px 0; }
    </style>
</head>
<body>
    <div class="container">
        <h1>GLB Comparison Report</h1>
        
        <div class="summary">
            <h3>Files Compared</h3>
            <p><strong>Before:</strong> {before_file}</p>
            <p><strong>After:</strong> {after_file}</p>
            <p><strong>Generated:</strong> {timestamp}</p>
        </div>
        
        <h2>Dimension Comparison</h2>
        <table>
            <tr>
                <th>Dimension</th>
                <th>Before (mm)</th>
                <th>After (mm)</th>
                <th>Difference (mm)</th>
                <th>Change %</th>
            </tr>
            {dimension_rows}
        </table>
        
        <h2>Vertex Position Differences</h2>
        <table>
            <tr>
                <th>Component</th>
                <th>Vertex Count</th>
                <th>RMS Difference (mm)</th>
                <th>Max Difference (mm)</th>
            </tr>
            {vertex_rows}
        </table>
        
        <h2>Anchor Position Comparison</h2>
        <table>
            <tr>
                <th>Anchor</th>
                <th>Before (mm)</th>
                <th>After (mm)</th>
                <th>Difference (mm)</th>
            </tr>
            {anchor_rows}
        </table>
    </div>
</body>
</html>"""
    
    # Generate dimension rows
    dim_rows = []
    for key, data in report_data["dimension_comparison"].items():
        if data["status"] == "compared":
            change_class = "positive" if abs(data["percent_change"]) < 1 else "negative"
            dim_rows.append(
                f"<tr><td>{key}</td><td>{data['before']}</td><td>{data['after']}</td>"
                f"<td class='{change_class}'>{data['difference']:+.2f}</td>"
                f"<td class='{change_class}'>{data['percent_change']:+.1f}%</td></tr>"
            )
    
    # Generate vertex rows
    vertex_rows = []
    for name, data in report_data["vertex_differences"].items():
        if data["status"] == "compared":
            rms_class = "positive" if data["rms_difference_mm"] < 0.1 else "negative"
            vertex_rows.append(
                f"<tr><td>{name}</td><td>{data['vertex_count']}</td>"
                f"<td class='{rms_class}'>{data['rms_difference_mm']:.4f}</td>"
                f"<td class='{rms_class}'>{data['max_difference_mm']:.4f}</td></tr>"
            )
    
    # Generate anchor rows
    anchor_rows = []
    if "anchor_comparison" in report_data:
        for name, data in report_data["anchor_comparison"].items():
            if "difference" in data:
                diff = np.linalg.norm(data["difference"])
                diff_class = "positive" if diff < 1.0 else "negative"
                before_str = f"[{', '.join(f'{x:.2f}' for x in data['before'])}]"
                after_str = f"[{', '.join(f'{x:.2f}' for x in data['after'])}]"
                diff_str = f"[{', '.join(f'{x:.2f}' for x in data['difference'])}]"
                anchor_rows.append(
                    f"<tr><td>{name}</td><td>{before_str}</td><td>{after_str}</td>"
                    f"<td class='{diff_class}'>{diff_str}</td></tr>"
                )
    
    html = html_template.format(
        before_file=report_data["before_file"],
        after_file=report_data["after_file"],
        timestamp=report_data["timestamp"],
        dimension_rows="\n".join(dim_rows) if dim_rows else "<tr><td colspan='5'>No dimension data</td></tr>",
        vertex_rows="\n".join(vertex_rows) if vertex_rows else "<tr><td colspan='4'>No vertex data</td></tr>",
        anchor_rows="\n".join(anchor_rows) if anchor_rows else "<tr><td colspan='4'>No anchor data</td></tr>"
    )
    
    with open(output_path, "w") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="Compare two GLB files")
    parser.add_argument("--before", required=True, help="Path to before GLB file")
    parser.add_argument("--after", required=True, help="Path to after GLB file")
    parser.add_argument("--report", required=True, help="Output HTML report path")
    parser.add_argument("--json", help="Optional JSON output path")
    
    args = parser.parse_args()
    
    before_path = Path(args.before)
    after_path = Path(args.after)
    
    if not before_path.exists():
        print(f"Error: Before file not found: {before_path}")
        return 1
    
    if not after_path.exists():
        print(f"Error: After file not found: {after_path}")
        return 1
    
    print(f"Loading {before_path}...")
    scene_before = load_glb(before_path)
    
    print(f"Loading {after_path}...")
    scene_after = load_glb(after_path)
    
    print("Comparing vertices...")
    vertex_diff = compare_vertices(scene_before, scene_after)
    
    print("Extracting dimensions...")
    dims_before = extract_dimensions(scene_before)
    dims_after = extract_dimensions(scene_after)
    dim_comparison = compare_dimensions(dims_before, dims_after)
    
    print("Extracting anchors...")
    anchors_before = extract_anchors(scene_before)
    anchors_after = extract_anchors(scene_after)
    
    # Compare anchors
    anchor_comparison = {}
    for name in set(anchors_before.keys()) | set(anchors_after.keys()):
        if name in anchors_before and name in anchors_after:
            before = np.array(anchors_before[name])
            after = np.array(anchors_after[name])
            anchor_comparison[name] = {
                "before": anchors_before[name],
                "after": anchors_after[name],
                "difference": (after - before).tolist()
            }
    
    # Build report
    from datetime import datetime
    report = {
        "timestamp": datetime.now().isoformat(),
        "before_file": str(before_path),
        "after_file": str(after_path),
        "vertex_differences": vertex_diff,
        "dimension_comparison": dim_comparison,
        "anchor_comparison": anchor_comparison
    }
    
    # Save JSON if requested
    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"JSON report saved to: {json_path}")
    
    # Generate HTML report
    print("Generating HTML report...")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    generate_html_report(report, report_path)
    
    print(f"HTML report saved to: {report_path}")
    print("\nSummary:")
    print(f"  Components compared: {len(vertex_diff)}")
    print(f"  Dimensions compared: {len(dim_comparison)}")
    print(f"  Anchors compared: {len(anchor_comparison)}")
    
    return 0


if __name__ == "__main__":
    exit(main())
