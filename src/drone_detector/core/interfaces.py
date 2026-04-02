"""Abstract interfaces (ports) for the drone detection system.

Following Hexagonal Architecture / Ports & Adapters:
- All concrete implementations depend on these abstractions.
- The core never imports from adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from drone_detector.core.domain import (
        AlertEvent,
        CameraInfo,
        DetectionFrame,
        SystemHealth,
    )


class IFrameSource(ABC):
    """Port: yields raw video frames from any camera source."""

    @property
    @abstractmethod
    def camera_info(self) -> CameraInfo:
        """Static metadata about this camera."""
        ...

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the camera source is currently connected."""
        ...

    @abstractmethod
    def connect(self) -> None:
        """Open connection to the camera source.

        Raises:
            CameraConnectionError: If connection cannot be established.
        """
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Release resources gracefully."""
        ...

    @abstractmethod
    def read_frame(self) -> np.ndarray | None:
        """Read one frame synchronously.

        Returns:
            BGR frame as numpy array, or None if frame unavailable.
        """
        ...

    def __enter__(self) -> IFrameSource:
        self.connect()
        return self

    def __exit__(self, *args: object) -> None:
        self.disconnect()


class IDetector(ABC):
    """Port: runs inference and returns detections for a frame."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights and initialize backend.

        Raises:
            ModelLoadError: If model cannot be loaded.
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Release model from memory."""
        ...

    @abstractmethod
    def detect(self, frame: np.ndarray, frame_id: int) -> DetectionFrame:
        """Run inference on a single BGR frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).
            frame_id: Monotonically increasing frame counter.

        Returns:
            DetectionFrame with all detections found.
        """
        ...

    def __enter__(self) -> IDetector:
        self.load()
        return self

    def __exit__(self, *args: object) -> None:
        self.unload()


class INotifier(ABC):
    """Port: sends alert notifications to external channels."""

    @abstractmethod
    async def send_alert(self, event: AlertEvent, frame: np.ndarray | None = None) -> bool:
        """Send a drone detection alert.

        Args:
            event: The alert event containing detection info.
            frame: Optional annotated frame to send as image.

        Returns:
            True if notification was sent successfully.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify the notifier service is reachable."""
        ...


class IDisplay(ABC):
    """Port: renders annotated frames to a display surface."""

    @abstractmethod
    def show(self, frame: np.ndarray, detection_frame: DetectionFrame | None = None) -> bool:
        """Render a frame with optional detection overlays.

        Returns:
            False if the user requested quit (e.g., pressed 'q').
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Destroy display window and release resources."""
        ...


class IAlertThrottle(ABC):
    """Port: controls how frequently alerts are sent.

    Prevents flooding WhatsApp with a new message every frame.
    """

    @abstractmethod
    def should_alert(self, camera_id: str, drone_count: int) -> bool:
        """Decide whether to send an alert right now.

        Args:
            camera_id: ID of the camera that triggered detection.
            drone_count: Number of drones currently detected.

        Returns:
            True if an alert should be dispatched.
        """
        ...

    @abstractmethod
    def record_alert_sent(self, camera_id: str) -> None:
        """Record that an alert was successfully sent."""
        ...


class IHealthReporter(ABC):
    """Port: reports system health metrics."""

    @abstractmethod
    def get_health(self) -> SystemHealth:
        """Return current health snapshot."""
        ...
