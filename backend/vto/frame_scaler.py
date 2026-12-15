"""Frame scaling for physically consistent VTO rendering."""

from typing import Tuple
import numpy as np


class FrameScaler:
    """Scale eyewear frames to match face measurements while preserving physical dimensions."""

    # MediaPipe Face Mesh landmark indices for positioning
    NOSE_BRIDGE = 168
    LEFT_TEMPLE_START = 234
    RIGHT_TEMPLE_START = 454
    NOSE_TIP = 1

    def scale_frame_to_face(
        self,
        face_mesh,
        frame_width_mm: float,
        ipd_pixels: float,
        image_width_pixels: int,
        average_ipd_mm: float = 63.0,
    ) -> float:
        """
        Compute scale factor for frame to match face while preserving frame width.

        The scale factor ensures that a frame with physical width frame_width_mm
        renders at the correct relative size compared to the detected face.

        Args:
            face_mesh: Detected face landmarks
            frame_width_mm: Physical frame width in millimeters
            ipd_pixels: Measured interpupillary distance in pixels
            image_width_pixels: Image width in pixels
            average_ipd_mm: Average human IPD in millimeters (default: 63mm)

        Returns:
            Scale factor to apply to frame geometry
        """
        # Compute millimeters per pixel based on IPD
        mm_per_pixel = average_ipd_mm / ipd_pixels

        # Compute desired frame width in pixels
        frame_width_pixels = frame_width_mm / mm_per_pixel

        # Compute face width from landmarks
        left_face = face_mesh[self.LEFT_TEMPLE_START]
        right_face = face_mesh[self.RIGHT_TEMPLE_START]
        face_width_pixels = abs(right_face.x - left_face.x) * image_width_pixels

        # Scale factor: how much to scale the frame relative to face width
        # A frame that is 140mm wide on a face with 140mm width should have scale ~1.0
        # We want the frame to occupy the appropriate portion of the face
        scale = frame_width_pixels / face_width_pixels if face_width_pixels > 0 else 1.0

        return float(scale)

    def compute_transform_matrix(
        self,
        face_mesh,
        scale: float,
        image_width: int,
        image_height: int,
    ) -> np.ndarray:
        """
        Compute 4x4 transformation matrix to position frame on face.

        The transform positions the frame at the nose bridge and orients it
        according to face yaw and pitch.

        Args:
            face_mesh: Detected face landmarks
            scale: Scale factor from scale_frame_to_face
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            4x4 transformation matrix (rotation, scale, translation)
        """
        # Get key landmarks
        nose_bridge = face_mesh[self.NOSE_BRIDGE]
        nose_tip = face_mesh[self.NOSE_TIP]
        left_temple = face_mesh[self.LEFT_TEMPLE_START]
        right_temple = face_mesh[self.RIGHT_TEMPLE_START]

        # Convert normalized coordinates to image space
        nose_x = nose_bridge.x * image_width
        nose_y = nose_bridge.y * image_height
        nose_z = nose_bridge.z * image_width  # z is relative to x scale

        tip_x = nose_tip.x * image_width
        tip_y = nose_tip.y * image_height
        tip_z = nose_tip.z * image_width

        left_x = left_temple.x * image_width
        right_x = right_temple.x * image_width
        temple_y = (left_temple.y + right_temple.y) * 0.5 * image_height

        # Compute face orientation vectors
        # Forward vector from nose bridge to nose tip
        forward = np.array([tip_x - nose_x, tip_y - nose_y, tip_z - nose_z])
        forward_norm = np.linalg.norm(forward)
        if forward_norm > 0:
            forward = forward / forward_norm
        else:
            forward = np.array([0, 0, -1])

        # Right vector from left to right temple
        right = np.array([right_x - left_x, 0, 0])
        right_norm = np.linalg.norm(right)
        if right_norm > 0:
            right = right / right_norm
        else:
            right = np.array([1, 0, 0])

        # Up vector from cross product
        up = np.cross(right, forward)
        up_norm = np.linalg.norm(up)
        if up_norm > 0:
            up = up / up_norm
        else:
            up = np.array([0, -1, 0])

        # Recompute right to ensure orthogonal
        right = np.cross(forward, up)

        # Build rotation matrix
        rotation = np.eye(4)
        rotation[0, :3] = right
        rotation[1, :3] = up
        rotation[2, :3] = forward

        # Build scale matrix
        scale_matrix = np.eye(4)
        scale_matrix[0, 0] = scale
        scale_matrix[1, 1] = scale
        scale_matrix[2, 2] = scale

        # Build translation matrix (position at nose bridge)
        translation = np.eye(4)
        translation[0, 3] = nose_x
        translation[1, 3] = nose_y
        translation[2, 3] = nose_z

        # Combine: T * R * S
        transform = translation @ rotation @ scale_matrix

        return transform

    def compute_anchor_positions(
        self, face_mesh, image_width: int, image_height: int
    ) -> dict[str, Tuple[float, float, float]]:
        """
        Extract VTO anchor positions from face mesh.

        Args:
            face_mesh: Detected face landmarks
            image_width: Image width in pixels
            image_height: Image height in pixels

        Returns:
            Dictionary mapping anchor names to (x, y, z) positions in pixels
        """
        anchors = {}

        # Key VTO anchors
        anchor_indices = {
            "nose_bridge": self.NOSE_BRIDGE,
            "left_temple": self.LEFT_TEMPLE_START,
            "right_temple": self.RIGHT_TEMPLE_START,
            "nose_tip": self.NOSE_TIP,
        }

        for name, idx in anchor_indices.items():
            landmark = face_mesh[idx]
            anchors[name] = (
                landmark.x * image_width,
                landmark.y * image_height,
                landmark.z * image_width,
            )

        return anchors
