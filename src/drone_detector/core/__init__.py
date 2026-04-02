"""Core domain layer — no framework dependencies."""

from drone_detector.core.domain import (
    AlertEvent,
    BackendType,
    BoundingBox,
    CameraInfo,
    CameraType,
    Detection,
    DetectionFrame,
    RunMode,
    SystemHealth,
)
from drone_detector.core.exceptions import (
    CameraConnectionError,
    CameraReadError,
    ConfigurationError,
    DroneDetectorError,
    ModelInferenceError,
    ModelLoadError,
    NotificationError,
)
from drone_detector.core.interfaces import (
    IAlertThrottle,
    IDetector,
    IDisplay,
    IFrameSource,
    IHealthReporter,
    INotifier,
)

__all__ = [
    "AlertEvent",
    "BackendType",
    "BoundingBox",
    "CameraConnectionError",
    "CameraInfo",
    "CameraReadError",
    "CameraType",
    "ConfigurationError",
    "Detection",
    "DetectionFrame",
    "DroneDetectorError",
    "IAlertThrottle",
    "IDetector",
    "IDisplay",
    "IFrameSource",
    "IHealthReporter",
    "INotifier",
    "ModelInferenceError",
    "ModelLoadError",
    "NotificationError",
    "RunMode",
    "SystemHealth",
]
