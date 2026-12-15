#!/usr/bin/env python
"""Manual VTO testing script with live camera."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.vto import FaceDetector, FrameScaler, TemporalSmoother


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Test VTO with live camera")
    parser.add_argument(
        "--glb",
        type=Path,
        help="Path to GLB file (optional, for display metadata)",
    )
    parser.add_argument(
        "--frame-width",
        type=float,
        default=140.0,
        help="Frame width in millimeters (default: 140.0)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without display (for CI testing)",
    )
    return parser.parse_args()


def draw_landmarks(image, face_mesh, detector):
    """Draw face landmarks on image."""
    height, width = image.shape[:2]

    # Draw key landmarks
    key_landmarks = {
        "Left Pupil": detector.LEFT_PUPIL,
        "Right Pupil": detector.RIGHT_PUPIL,
        "Nose Bridge": 168,
    }

    for name, idx in key_landmarks.items():
        landmark = face_mesh.landmark[idx]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(image, (x, y), 3, (0, 255, 0), -1)


def draw_info(image, info_text):
    """Draw information text on image."""
    y_offset = 30
    for i, line in enumerate(info_text):
        y = y_offset + i * 30
        cv2.putText(
            image,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def main():
    """Run live VTO test."""
    args = parse_args()

    print("VTO Live Test")
    print("=" * 60)
    print(f"Frame width: {args.frame_width} mm")
    if args.glb:
        print(f"GLB file: {args.glb}")
    print(f"Camera: {args.camera}")
    print("=" * 60)
    print("\nPress 'q' to quit, 'r' to reset smoother, 's' to save frame")
    print()

    # Initialize VTO components
    detector = FaceDetector(
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    scaler = FrameScaler()
    smoother = TemporalSmoother(
        process_noise=0.01,
        measurement_noise=0.1,
        initial_variance=1.0,
    )

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        return 1

    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_count = 0
    fps_start_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break

            frame_count += 1

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb_frame.shape[:2]

            # Detect face
            face_mesh = detector.detect_face(rgb_frame)

            info_text = []

            if face_mesh is not None:
                # Measure IPD
                ipd_pixels = detector.measure_interpupillary_distance(
                    face_mesh, width
                )
                mm_per_pixel = detector.compute_mm_per_pixel(ipd_pixels)
                ipd_mm = ipd_pixels * mm_per_pixel

                # Measure face width
                face_width_pixels = detector.measure_face_width(face_mesh, width)
                face_width_mm = face_width_pixels * mm_per_pixel

                # Compute scale
                scale = scaler.scale_frame_to_face(
                    face_mesh, args.frame_width, ipd_pixels, width
                )

                # Compute transform
                transform = scaler.compute_transform_matrix(
                    face_mesh, scale, width, height
                )

                # Extract pose (simplified)
                translation = transform[:3, 3]
                pose = np.array(
                    [translation[0], translation[1], translation[2], 0.0, 0.0, 0.0]
                )

                # Apply smoothing
                smoothed_pose = smoother.smooth_pose(pose)

                # Detect tracking loss
                tracking_lost = smoother.detect_tracking_loss()

                # Draw landmarks
                draw_landmarks(frame, face_mesh, detector)

                # Prepare info text
                info_text = [
                    f"Face Detected: YES",
                    f"IPD: {ipd_mm:.1f}mm ({ipd_pixels:.1f}px)",
                    f"Face Width: {face_width_mm:.1f}mm",
                    f"Frame: {args.frame_width:.1f}mm",
                    f"Scale: {scale:.3f}",
                    f"Position: ({smoothed_pose[0]:.1f}, {smoothed_pose[1]:.1f})",
                    f"Tracking: {'LOST' if tracking_lost else 'OK'}",
                    f"Frames: {smoother.frame_count}",
                    f"FPS: {fps:.1f}",
                ]
            else:
                info_text = [
                    "Face Detected: NO",
                    "Move face into view",
                    f"FPS: {fps:.1f}",
                ]

            # Draw info
            draw_info(frame, info_text)

            # Calculate FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()

            # Display frame
            if not args.no_display:
                cv2.imshow("VTO Live Test", frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("Quitting...")
                    break
                elif key == ord("r"):
                    print("Resetting smoother...")
                    smoother.reset()
                elif key == ord("s"):
                    filename = f"vto_frame_{frame_count:06d}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Saved frame: {filename}")
            else:
                # In no-display mode, run for 100 frames then exit
                if frame_count >= 100:
                    print(f"Processed {frame_count} frames in no-display mode")
                    break

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        detector.close()

        # Print statistics
        print("\n" + "=" * 60)
        print("Session Statistics")
        print("=" * 60)
        print(f"Total frames: {frame_count}")
        print(f"Smoother frames: {smoother.frame_count}")
        if smoother.frame_count > 0:
            stats = smoother.get_pose_statistics()
            if stats:
                print(f"Confidence: {stats['confidence']:.3f}")
        print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
