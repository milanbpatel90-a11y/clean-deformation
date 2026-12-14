#!/usr/bin/env python3
"""Inspect measurement provenance from product images."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.measurement.extractor import MeasurementExtractor
from backend.models import FrameShape, FrameMaterial


def print_evidence_table(measurements):
    """Print formatted table of measurement evidence."""
    print("\n" + "=" * 100)
    print("MEASUREMENT PROVENANCE REPORT")
    print("=" * 100)
    
    dimensions = [
        "frame_width",
        "lens_width",
        "lens_height",
        "bridge_width",
        "temple_length"
    ]
    
    # Print header
    print(f"\n{'Dimension':<20} {'Value':<10} {'Source':<25} {'Confidence':<12} {'Method':<20} {'Hinge':<8}")
    print("-" * 100)
    
    # Print each dimension
    for dim in dimensions:
        value = getattr(measurements, dim, None)
        evidence = measurements.measurement_evidence.get(dim, {})
        
        source = evidence.get("source", "unknown")
        confidence = evidence.get("confidence")
        confidence_str = f"{confidence:.2f}" if confidence is not None else "None"
        method = evidence.get("detection_method", "unknown")
        hinge_assisted = evidence.get("hinge_assisted", False)
        hinge_str = "Yes" if hinge_assisted else "No"
        
        print(f"{dim:<20} {value:<10.1f} {source:<25} {confidence_str:<12} {method:<20} {hinge_str:<8}")
    
    # Print fusion quality if available
    if measurements.fusion_quality:
        print("\n" + "-" * 100)
        print("FUSION QUALITY METRICS")
        print("-" * 100)
        fq = measurements.fusion_quality
        print(f"Data sources count:      {fq.get('data_sources_count', 'N/A')}")
        print(f"AI detection coverage:   {fq.get('ai_detection_coverage', 'N/A')}")
        print(f"Confidence range:        {fq.get('confidence_range', 'N/A')}")
        print(f"Outliers rejected:       {fq.get('outliers_rejected', 'N/A')}")
    
    print("\n" + "=" * 100 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Inspect measurement provenance from product images")
    parser.add_argument("--image", required=True, help="Path to product image")
    parser.add_argument("--shape", default="geometric", help="Frame shape (default: geometric)")
    parser.add_argument("--material", default="metal", help="Frame material (default: metal)")
    parser.add_argument("--known-width", type=float, help="Known frame width in mm")
    
    args = parser.parse_args()
    
    # Load image
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1
    
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        return 1
    
    print(f"Loaded image: {image_path}")
    print(f"Image dimensions: {image.shape[1]}x{image.shape[0]}")
    
    # Parse shape and material
    try:
        shape = FrameShape(args.shape.lower())
    except ValueError:
        print(f"Warning: Unknown shape '{args.shape}', using GEOMETRIC")
        shape = FrameShape.GEOMETRIC
    
    try:
        material = FrameMaterial(args.material.lower())
    except ValueError:
        print(f"Warning: Unknown material '{args.material}', using METAL")
        material = FrameMaterial.METAL
    
    # Extract measurements
    extractor = MeasurementExtractor()
    
    try:
        measurements, lens_contour = extractor.extract_from_images(
            front=image,
            shape=shape,
            material=material,
            nose_pads=True,
            color="#d9a7a2",
            known_frame_width_mm=args.known_width
        )
        
        # Print results
        print_evidence_table(measurements)
        
        # Print additional measurements
        print("ADDITIONAL MEASUREMENTS")
        print("-" * 100)
        print(f"Rim thickness:           {measurements.rim_thickness:.2f} mm")
        print(f"Temple curve angle:      {measurements.temple_curve_angle:.1f}°")
        print(f"Material:                {measurements.material.value}")
        print(f"Shape:                   {measurements.shape.value}")
        print(f"Nose pads:               {'Yes' if measurements.nose_pads else 'No'}")
        print(f"Color:                   {measurements.color}")
        
        return 0
        
    except ValueError as e:
        print(f"\nError extracting measurements: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
