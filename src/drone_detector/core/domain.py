"""Core domain models for the drone detection system.

Immutable value objects representing detections, frames, and events.
No framework dependencies — pure Python dataclasses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, StrEnum, auto
from typing import NamedTuple


class BackendType(StrEnum):
    """Inference backend options ordered by CPU performance."""

    PYTORCH = "pytorch"
    ONNX = "onnx"
    OPENVINO = "openvino"


class CameraType(StrEnum):
    """Supported camera source types."""

    WEBCAM = "webcam"
    IP_RTSP = "ip_rtsp"
    IP_HTTP = "ip_http"


class RunMode(StrEnum):
    """Application run mode."""

    DESKTOP = "desktop"  # Show OpenCV window
    SERVER = "server"  # Headless, no display


class DetectionStatus(Enum):
    """Status of a single detection event."""

    DETECTED = auto()
    LOST = auto()


class BoundingBox(NamedTuple):
    """Axis-aligned bounding box in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center_x(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def center_y(self) -> int:
        return (self.y1 + self.y2) // 2


@dataclass(frozen=True)
class Detection:
    """A single drone detection within a frame."""

    bbox: BoundingBox
    confidence: float
    class_id: int
    class_name: str
    timestamp: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class DetectionFrame:
    """Result of running inference on a single video frame."""

    detections: tuple[Detection, ...]
    frame_id: int
    timestamp: float
    inference_ms: float
    frame_width: int
    frame_height: int

    @property
    def has_drones(self) -> bool:
        return len(self.detections) > 0

    @property
    def drone_count(self) -> int:
        return len(self.detections)

    @property
    def best_detection(self) -> Detection | None:
        if not self.detections:
            return None
        return max(self.detections, key=lambda d: d.confidence)


@dataclass(frozen=True)
class AlertEvent:
    """Represents a drone alert that should trigger a notification."""

    frame_result: DetectionFrame
    camera_id: str
    camera_name: str
    alert_id: str
    timestamp: float = field(default_factory=time.time)

    @property
    def drone_count(self) -> int:
        return self.frame_result.drone_count

    @property
    def best_confidence(self) -> float:
        best = self.frame_result.best_detection
        return best.confidence if best else 0.0


@dataclass(frozen=True)
class CameraInfo:
    """Static information about a camera source."""

    camera_id: str
    name: str
    camera_type: CameraType
    source: str  # Device index (str) or URL


@dataclass(frozen=True)
class SystemHealth:
    """Snapshot of system operational health."""

    uptime_seconds: float
    frames_processed: int
    frames_dropped: int
    detections_total: int
    alerts_sent: int
    alerts_failed: int
    current_fps: float
    inference_avg_ms: float
    camera_connected: bool
    last_detection_timestamp: float | None

    @property
    def drop_rate(self) -> float:
        total = self.frames_processed + self.frames_dropped
        if total == 0:
            return 0.0
        return self.frames_dropped / total
