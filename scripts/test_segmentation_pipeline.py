"""Manual validation script for anatomical segmentation pipeline."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.segmentation.segmenter import GlassesSegmenter
from backend.segmentation.hinge_review import HingeReview


def visualize_segmentation(image_path: str, show_confidence: bool = False):
    """Visualize segmentation results with confidence scores and component separation."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    print(f"\nProcessing: {image_path}")
    print(f"Image shape: {img.shape}")
    
    # Initialize segmenter
    segmenter = GlassesSegmenter(confidence_threshold=0.6)
    print(f"Segmenter model: {segmenter.model_type}")
    print(f"Confidence threshold: {segmenter.confidence_threshold}")
    
    # Run segmentation
    result = segmenter.segment(img)
    
    # Display results
    print("\n=== Segmentation Results ===")
    print(f"Model type: {result.get('model_type', 'N/A')}")
    print(f"Detections: {result.get('detections', 0)}")
    print(f"Geometry assisted: {result.get('geometry_assisted', False)}")
    print(f"Requires review: {result.get('requires_image_review', False)}")
    
    if "ai_detected_components" in result:
        print(f"\nAI Detected Components: {result['ai_detected_components']}")
    if "geometry_proposed_components" in result:
        print(f"Geometry Proposed Components: {result['geometry_proposed_components']}")
    
    if "component_detections" in result and show_confidence:
        print("\n=== Detection Confidence ===")
        for detection in result["component_detections"]:
            print(f"  {detection['class_name']}: {detection['confidence']:.3f}")
    
    # Try HingeReview if available
    model_path = Path(__file__).resolve().parents[1] / "models" / "best.pt"
    if model_path.exists():
        try:
            reviewer = HingeReview(model_path)
            hinge_result = reviewer.segment(img)
            hinge_obs = reviewer.get_hinge_observations()
            
            print("\n=== Hinge Detection ===")
            print(f"HingeReview model: {reviewer.model_type}")
            if hinge_obs:
                for name, pos in hinge_obs.items():
                    print(f"  {name}: ({pos[0]:.1f}, {pos[1]:.1f})")
            else:
                print("  No hinge positions detected")
        except Exception as e:
            print(f"\n=== Hinge Detection ===")
            print(f"  HingeReview unavailable: {e}")
    else:
        print("\n=== Hinge Detection ===")
        print(f"  Model not found at {model_path}")
    
    # Visualize masks
    if show_confidence and "components" in result:
        print("\n=== Visualizing Components ===")
        
        # Create visualization
        vis = img.copy()
        colors = {
            "left_lens": (0, 255, 0),      # Green
            "right_lens": (0, 255, 255),   # Cyan
            "bridge": (255, 0, 0),         # Blue
            "left_rim": (255, 255, 0),     # Yellow
            "right_rim": (255, 128, 0),    # Orange
            "left_temple": (128, 0, 255),  # Purple
            "right_temple": (255, 0, 255), # Magenta
            "left_hinge": (0, 128, 255),   # Light blue
            "right_hinge": (255, 128, 128),# Pink
            "nose_pads": (128, 255, 128),  # Light green
        }
        
        for name, mask in result["components"].items():
            if name in colors:
                color = colors[name]
                # Create colored overlay
                colored = np.zeros_like(vis)
                colored[mask > 0] = color
                vis = cv2.addWeighted(vis, 1.0, colored, 0.3, 0)
                
                # Add label
                y, x = np.where(mask > 0)
                if len(y) > 0:
                    cy, cx = int(np.mean(y)), int(np.mean(x))
                    label = name
                    if "ai_detected_components" in result and name in result["ai_detected_components"]:
                        label += " [AI]"
                    elif "geometry_proposed_components" in result and name in result["geometry_proposed_components"]:
                        label += " [GEO]"
                    cv2.putText(vis, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, (255, 255, 255), 2)
                    cv2.putText(vis, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, (0, 0, 0), 1)
        
        # Show visualization
        window_name = f"Segmentation: {Path(image_path).name}"
        cv2.imshow(window_name, vis)
        print(f"Displaying visualization. Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Test anatomical segmentation pipeline with confidence visualization"
    )
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--show-confidence", action="store_true", 
                       help="Display confidence scores and visualize components")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"Error: Image not found at {args.image}")
        sys.exit(1)
    
    visualize_segmentation(args.image, args.show_confidence)


if __name__ == "__main__":
    main()
