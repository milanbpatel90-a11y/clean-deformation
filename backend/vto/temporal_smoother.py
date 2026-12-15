"""Temporal smoothing for stable VTO pose tracking using Kalman filtering."""

import numpy as np
from typing import Optional, Tuple


class TemporalSmoother:
    """Apply Kalman filter to smooth pose estimates and reduce jitter."""

    def __init__(
        self,
        process_noise: float = 0.01,
        measurement_noise: float = 0.1,
        initial_variance: float = 1.0,
    ):
        """
        Initialize Kalman filter for 6-DOF pose (position + rotation).

        State vector: [x, y, z, pitch, yaw, roll]

        Args:
            process_noise: Process noise covariance (system uncertainty)
            measurement_noise: Measurement noise covariance (sensor uncertainty)
            initial_variance: Initial state covariance
        """
        # State dimension: 6 DOF (position + rotation)
        self.state_dim = 6

        # State vector: [x, y, z, pitch, yaw, roll]
        self.state = np.zeros(self.state_dim)

        # State covariance matrix
        self.P = np.eye(self.state_dim) * initial_variance

        # Process noise covariance
        self.Q = np.eye(self.state_dim) * process_noise

        # Measurement noise covariance
        self.R = np.eye(self.state_dim) * measurement_noise

        # State transition matrix (identity for constant pose model)
        self.F = np.eye(self.state_dim)

        # Measurement matrix (direct observation)
        self.H = np.eye(self.state_dim)

        # Innovation (residual) for tracking loss detection
        self.innovation = np.zeros(self.state_dim)
        self.innovation_covariance = np.eye(self.state_dim)

        # Tracking state
        self.initialized = False
        self.frame_count = 0

    def smooth_pose(self, new_pose: np.ndarray) -> np.ndarray:
        """
        Update Kalman filter with new pose measurement and return smoothed pose.

        Args:
            new_pose: Observed pose [x, y, z, pitch, yaw, roll]

        Returns:
            Smoothed pose [x, y, z, pitch, yaw, roll]
        """
        if new_pose.shape != (self.state_dim,):
            raise ValueError(
                f"Expected pose with {self.state_dim} dimensions, got {new_pose.shape}"
            )

        if not self.initialized:
            # Initialize state with first measurement
            self.state = new_pose.copy()
            self.initialized = True
            self.frame_count = 1
            return self.state.copy()

        # Prediction step
        # Predict state: x_pred = F * x
        predicted_state = self.F @ self.state

        # Predict covariance: P_pred = F * P * F^T + Q
        predicted_covariance = self.F @ self.P @ self.F.T + self.Q

        # Update step
        # Innovation (residual): y = z - H * x_pred
        self.innovation = new_pose - self.H @ predicted_state

        # Innovation covariance: S = H * P_pred * H^T + R
        self.innovation_covariance = (
            self.H @ predicted_covariance @ self.H.T + self.R
        )

        # Kalman gain: K = P_pred * H^T * S^-1
        try:
            kalman_gain = (
                predicted_covariance @ self.H.T @ np.linalg.inv(self.innovation_covariance)
            )
        except np.linalg.LinAlgError:
            # Covariance matrix is singular, use pseudo-inverse
            kalman_gain = (
                predicted_covariance @ self.H.T @ np.linalg.pinv(self.innovation_covariance)
            )

        # Update state: x = x_pred + K * y
        self.state = predicted_state + kalman_gain @ self.innovation

        # Update covariance: P = (I - K * H) * P_pred
        self.P = (np.eye(self.state_dim) - kalman_gain @ self.H) @ predicted_covariance

        self.frame_count += 1

        return self.state.copy()

    def detect_tracking_loss(self, sigma_threshold: float = 3.0) -> bool:
        """
        Detect tracking loss when innovation exceeds threshold.

        Tracking loss indicates the face moved too fast or tracking failed.

        Args:
            sigma_threshold: Number of standard deviations for threshold (default: 3)

        Returns:
            True if tracking loss detected
        """
        if not self.initialized or self.frame_count < 2:
            return False

        # Compute Mahalanobis distance: sqrt(y^T * S^-1 * y)
        try:
            mahalanobis = np.sqrt(
                self.innovation.T
                @ np.linalg.inv(self.innovation_covariance)
                @ self.innovation
            )
        except np.linalg.LinAlgError:
            # Use pseudo-inverse if covariance is singular
            mahalanobis = np.sqrt(
                self.innovation.T
                @ np.linalg.pinv(self.innovation_covariance)
                @ self.innovation
            )

        # Compare to chi-square threshold
        # For 6 DOF and 3-sigma, threshold is approximately sqrt(6) * 3 ≈ 7.35
        threshold = sigma_threshold * np.sqrt(self.state_dim)

        return float(mahalanobis) > threshold

    def reset(self):
        """Reset filter state (e.g., after tracking loss)."""
        self.state = np.zeros(self.state_dim)
        self.P = np.eye(self.state_dim)
        self.innovation = np.zeros(self.state_dim)
        self.initialized = False
        self.frame_count = 0

    def get_state_confidence(self) -> float:
        """
        Get confidence in current state estimate.

        Returns:
            Confidence value between 0 and 1 (based on trace of covariance)
        """
        if not self.initialized:
            return 0.0

        # Use trace of covariance as uncertainty measure
        trace = np.trace(self.P)

        # Convert to confidence (inverse of uncertainty)
        # Clamp to [0, 1] range
        confidence = 1.0 / (1.0 + trace)

        return float(confidence)

    def get_pose_statistics(self, window_size: int = 30) -> Optional[dict]:
        """
        Compute pose statistics over recent frames.

        Args:
            window_size: Number of frames for statistics

        Returns:
            Dictionary with pose statistics, or None if insufficient data
        """
        if self.frame_count < 2:
            return None

        # For now, return current state variance
        # A full implementation would maintain a history buffer
        variance = np.diag(self.P)

        return {
            "frame_count": self.frame_count,
            "position_variance": variance[:3].tolist(),
            "rotation_variance": variance[3:].tolist(),
            "confidence": self.get_state_confidence(),
        }
