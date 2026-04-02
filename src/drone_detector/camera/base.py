"""Base camera implementation with reconnection logic.

Provides the resilient reconnection loop common to all camera types.
Concrete cameras extend this and implement _open() / _read_raw().
"""

from __future__ import annotations

import time
from abc import abstractmethod
from typing import TYPE_CHECKING

import cv2
import numpy as np
import structlog

from drone_detector.core.domain import CameraInfo
from drone_detector.core.exceptions import CameraConnectionError
from drone_detector.core.interfaces import IFrameSource

if TYPE_CHECKING:
    pass

logger = structlog.get_logger(__name__)


class BaseCamera(IFrameSource):
    """Abstract base for all camera sources.

    Handles:
    - Reconnection with exponential backoff
    - Frame-rate capping to reduce CPU load
    - Frame drop detection and logging
    """

    def __init__(
        self,
        camera_info: CameraInfo,
        reconnect_attempts: int = 10,
        reconnect_delay: float = 5.0,
        fps_cap: int = 30,
    ) -> None:
        self._camera_info = camera_info
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay = reconnect_delay
        self._fps_cap = fps_cap
        self._cap: cv2.VideoCapture | None = None
        self._connected = False
        self._last_frame_time: float = 0.0
        self._frame_interval = 1.0 / max(fps_cap, 1)
        self._log = logger.bind(
            component="Camera",
            camera_id=camera_info.camera_id,
            camera_name=camera_info.name,
        )

    # ------------------------------------------------------------------
    # IFrameSource interface
    # ------------------------------------------------------------------

    @property
    def camera_info(self) -> CameraInfo:
        return self._camera_info

    @property
    def is_connected(self) -> bool:
        return self._connected and self._cap is not None and self._cap.isOpened()

    def connect(self) -> None:
        """Open camera connection with retry logic.

        Raises:
            CameraConnectionError: After exhausting all reconnect attempts.
        """
        self._log.info("Connecting to camera", source=self._camera_info.source)
        self._open_with_retry()

    def disconnect(self) -> None:
        """Release OpenCV capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False
        self._log.info("Camera disconnected")

    def read_frame(self) -> np.ndarray | None:
        """Read one frame, enforcing FPS cap and handling reconnection.

        Returns:
            BGR frame array, or None if frame unavailable this cycle.
        """
        # FPS cap: skip this cycle if not enough time has passed
        now = time.monotonic()
        if now - self._last_frame_time < self._frame_interval:
            return None

        if not self.is_connected:
            self._log.warning("Camera disconnected, attempting reconnection")
            try:
                self._open_with_retry()
            except CameraConnectionError:
                return None

        ret, frame = self._read_raw()
        if not ret or frame is None:
            self._log.warning("Failed to read frame, marking as disconnected")
            self._connected = False
            return None

        self._last_frame_time = now
        return frame

    # ------------------------------------------------------------------
    # Abstract methods for subclasses
    # ------------------------------------------------------------------

    @abstractmethod
    def _open(self) -> cv2.VideoCapture:
        """Open and return a configured cv2.VideoCapture.

        Raises:
            CameraConnectionError: If camera cannot be opened.
        """
        ...

    def _read_raw(self) -> tuple[bool, np.ndarray | None]:
        """Read a raw frame from the VideoCapture.

        Can be overridden for specialized sources.
        """
        if self._cap is None:
            return False, None
        ret, frame = self._cap.read()
        return ret, frame if ret else None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _open_with_retry(self) -> None:
        """Open camera connection with exponential backoff retry.

        Raises:
            CameraConnectionError: After all attempts exhausted.
        """
        delay = self._reconnect_delay
        last_error: Exception | None = None

        for attempt in range(1, self._reconnect_attempts + 1):
            try:
                if self._cap is not None:
                    self._cap.release()

                self._cap = self._open()
                self._connected = True
                self._log.info(
                    "Camera connected successfully",
                    attempt=attempt,
                )
                return
            except CameraConnectionError as exc:
                last_error = exc
                self._log.warning(
                    "Camera connection attempt failed",
                    attempt=attempt,
                    max_attempts=self._reconnect_attempts,
                    retry_in_seconds=delay,
                    error=str(exc),
                )
                if attempt < self._reconnect_attempts:
                    time.sleep(delay)
                    delay = min(delay * 1.5, 60.0)  # Cap at 60 seconds

        raise CameraConnectionError(
            self._camera_info.source,
            f"Failed after {self._reconnect_attempts} attempts. Last error: {last_error}",
        )

    def _configure_capture(self, cap: cv2.VideoCapture, width: int, height: int) -> None:
        """Apply resolution settings to an open capture."""
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Reduce internal buffer to minimize latency (keep latest frame)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
