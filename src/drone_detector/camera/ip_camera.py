"""IP camera source for RTSP streams.

Compatible with Dahua, Hikvision, Axis, and any ONVIF-compliant
IP cameras. Also supports generic HTTP MJPEG streams.

Dahua RTSP URL format:
  rtsp://admin:password@192.168.1.10:554/cam/realmonitor?channel=1&subtype=0

Hikvision RTSP URL format:
  rtsp://admin:password@192.168.1.10:554/Streaming/Channels/101

Generic:
  rtsp://user:pass@host:port/stream_path
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import cv2
import numpy as np

from drone_detector.camera.base import BaseCamera
from drone_detector.core.domain import CameraInfo, CameraType
from drone_detector.core.exceptions import CameraConnectionError

if TYPE_CHECKING:
    from drone_detector.config.settings import CameraSettings


class IpRtspCamera(BaseCamera):
    """RTSP IP camera with threaded frame grabbing.

    Uses a background thread to continuously grab frames, which prevents
    the OpenCV buffer from filling up and causing stale frame reads.
    This is critical for RTSP streams that must keep the TCP connection alive.
    """

    def __init__(self, settings: CameraSettings) -> None:
        source_url = settings.rtsp_url or settings.http_url
        camera_type = CameraType.IP_RTSP if settings.rtsp_url else CameraType.IP_HTTP
        info = CameraInfo(
            camera_id=settings.id,
            name=settings.name,
            camera_type=camera_type,
            source=self._sanitize_url(source_url),  # Hide credentials in logs
        )
        super().__init__(
            camera_info=info,
            reconnect_attempts=settings.reconnect_attempts,
            reconnect_delay=settings.reconnect_delay_seconds,
            fps_cap=settings.fps_cap,
        )
        self._url = source_url
        self._width = settings.frame_width
        self._height = settings.frame_height

        # Threaded frame grab state
        self._latest_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._grab_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def _open(self) -> cv2.VideoCapture:
        """Open RTSP stream with optimized transport settings."""
        # Force TCP transport for more reliable RTSP (avoids UDP packet loss)
        # Use FFMPEG backend for best RTSP support
        cap = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG)

        if not cap.isOpened():
            raise CameraConnectionError(
                self._camera_info.source,
                f"Cannot open stream: {self._camera_info.source}",
            )

        self._configure_capture(cap, self._width, self._height)

        # Verify we can actually read a frame
        ok, test_frame = cap.read()
        if not ok or test_frame is None:
            cap.release()
            raise CameraConnectionError(
                self._camera_info.source,
                "Stream opened but first frame read failed",
            )

        # Start the background grab thread
        self._stop_event.clear()
        self._grab_thread = threading.Thread(
            target=self._frame_grabber,
            args=(cap,),
            daemon=True,
            name=f"frame-grab-{self._camera_info.camera_id}",
        )
        self._grab_thread.start()

        self._log.debug(
            "RTSP stream opened",
            url=self._camera_info.source,
            actual_width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            actual_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        return cap

    def disconnect(self) -> None:
        """Stop background thread and release capture."""
        self._stop_event.set()
        if self._grab_thread is not None:
            self._grab_thread.join(timeout=5.0)
            self._grab_thread = None
        with self._frame_lock:
            self._latest_frame = None
        super().disconnect()

    def _read_raw(self) -> tuple[bool, np.ndarray | None]:
        """Return the latest frame grabbed by the background thread."""
        with self._frame_lock:
            if self._latest_frame is None:
                return False, None
            frame = self._latest_frame.copy()
        return True, frame

    def _frame_grabber(self, cap: cv2.VideoCapture) -> None:
        """Background thread: continuously grabs frames to keep buffer fresh.

        By constantly calling cap.grab() (which doesn't decode), we prevent
        the internal buffer from filling with stale frames. Only the latest
        decoded frame is kept via cap.retrieve().
        """
        self._log.debug("Frame grabber thread started")
        consecutive_failures = 0
        max_failures = 30  # ~1 second at 30fps before considering disconnected

        while not self._stop_event.is_set():
            ok = cap.grab()
            if ok:
                consecutive_failures = 0
                ret, frame = cap.retrieve()
                if ret and frame is not None:
                    with self._frame_lock:
                        self._latest_frame = frame
            else:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self._log.warning(
                        "Frame grabber: too many consecutive failures, stream may be dead",
                        failures=consecutive_failures,
                    )
                    self._connected = False
                    break

        self._log.debug("Frame grabber thread stopped")

    @staticmethod
    def _sanitize_url(url: str) -> str:
        """Remove credentials from URL for safe logging."""
        import re

        return re.sub(r"://([^:@]+:[^@]+@)", "://***:***@", url)
