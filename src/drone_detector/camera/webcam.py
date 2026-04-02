"""Local webcam camera source.

Uses OpenCV's VideoCapture with a device index.
Suitable for USB webcams and built-in laptop cameras.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

from drone_detector.camera.base import BaseCamera
from drone_detector.core.domain import CameraInfo, CameraType
from drone_detector.core.exceptions import CameraConnectionError

if TYPE_CHECKING:
    from drone_detector.config.settings import CameraSettings


class WebcamSource(BaseCamera):
    """Webcam camera using device index (e.g., /dev/video0 = index 0)."""

    def __init__(self, settings: CameraSettings) -> None:
        info = CameraInfo(
            camera_id=settings.id,
            name=settings.name,
            camera_type=CameraType.WEBCAM,
            source=str(settings.device_index),
        )
        super().__init__(
            camera_info=info,
            reconnect_attempts=settings.reconnect_attempts,
            reconnect_delay=settings.reconnect_delay_seconds,
            fps_cap=settings.fps_cap,
        )
        self._device_index = settings.device_index
        self._width = settings.frame_width
        self._height = settings.frame_height

    def _open(self) -> cv2.VideoCapture:
        """Open webcam by device index."""
        # Use V4L2 backend on Linux for better performance
        cap = cv2.VideoCapture(self._device_index, cv2.CAP_V4L2)
        if not cap.isOpened():
            # Fallback: default backend
            cap = cv2.VideoCapture(self._device_index)

        if not cap.isOpened():
            raise CameraConnectionError(
                str(self._device_index),
                f"Device index {self._device_index} not available",
            )

        self._configure_capture(cap, self._width, self._height)

        # Set MJPG codec for higher FPS on most webcams
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))

        self._log.debug(
            "Webcam opened",
            actual_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            actual_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            actual_fps=cap.get(cv2.CAP_PROP_FPS),
        )
        return cap
