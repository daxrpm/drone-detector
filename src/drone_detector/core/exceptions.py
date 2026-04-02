"""Domain exceptions for the drone detection system.

All exceptions are typed and carry contextual information.
They never leak framework internals.
"""

from __future__ import annotations


class DroneDetectorError(Exception):
    """Base exception for all drone detector errors."""


class CameraConnectionError(DroneDetectorError):
    """Raised when a camera source cannot be connected or reconnected."""

    def __init__(self, source: str, reason: str) -> None:
        self.source = source
        self.reason = reason
        super().__init__(f"Cannot connect to camera '{source}': {reason}")


class CameraReadError(DroneDetectorError):
    """Raised when frame reading fails transiently."""

    def __init__(self, source: str, reason: str) -> None:
        self.source = source
        self.reason = reason
        super().__init__(f"Failed to read frame from '{source}': {reason}")


class ModelLoadError(DroneDetectorError):
    """Raised when detector model cannot be loaded."""

    def __init__(self, model_path: str, backend: str, reason: str) -> None:
        self.model_path = model_path
        self.backend = backend
        self.reason = reason
        super().__init__(f"Cannot load model '{model_path}' with backend '{backend}': {reason}")


class ModelInferenceError(DroneDetectorError):
    """Raised when inference fails on a frame."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Inference error: {reason}")


class NotificationError(DroneDetectorError):
    """Raised when an alert notification fails to send."""

    def __init__(self, channel: str, reason: str) -> None:
        self.channel = channel
        self.reason = reason
        super().__init__(f"Notification to '{channel}' failed: {reason}")


class ConfigurationError(DroneDetectorError):
    """Raised when configuration is invalid or incomplete."""

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(f"Configuration error in '{field}': {reason}")
