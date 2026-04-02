"""OpenCV display adapter for desktop mode.

Renders annotated frames with:
- Colored bounding boxes around detections
- Confidence scores and class names
- FPS counter
- System status overlay

Only used when DISPLAY is available (desktop mode).
Falls back gracefully if display is not available.
"""

from __future__ import annotations

import time
from collections import deque
from typing import TYPE_CHECKING

import cv2
import numpy as np
import structlog

from drone_detector.core.interfaces import IDisplay

if TYPE_CHECKING:
    from drone_detector.config.settings import DisplaySettings
    from drone_detector.core.domain import DetectionFrame

logger = structlog.get_logger(__name__)

# Color scheme (BGR format)
_COLOR_DRONE = (0, 0, 255)  # Red for drone detections
_COLOR_TEXT = (255, 255, 255)  # White text
_COLOR_BACKGROUND = (0, 0, 0)  # Black text background
_COLOR_FPS = (0, 255, 0)  # Green for FPS counter
_COLOR_NO_DETECTION = (0, 255, 0)  # Green border when no drone
_COLOR_DETECTION = (0, 0, 255)  # Red border when drone detected

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.6
_FONT_THICKNESS = 2
_BOX_THICKNESS = 2


class OpenCvDisplay(IDisplay):
    """Desktop display using an OpenCV namedWindow.

    Maintains a rolling FPS buffer for smooth display.
    Draws bounding boxes, labels, and status overlays.
    """

    def __init__(self, settings: DisplaySettings) -> None:
        self._settings = settings
        self._window_created = False
        self._fps_buffer: deque[float] = deque(maxlen=30)
        self._last_frame_time = time.monotonic()
        self._log = logger.bind(component="OpenCvDisplay")

    def show(
        self,
        frame: np.ndarray,
        detection_frame: DetectionFrame | None = None,
    ) -> bool:
        """Render frame with detections to the OpenCV window.

        Args:
            frame: BGR frame to display.
            detection_frame: Optional detection results to overlay.

        Returns:
            False if user pressed 'q' to quit.
        """
        if not self._window_created:
            self._create_window()

        display_frame = frame.copy()

        # Apply scale factor
        if self._settings.scale != 1.0:
            h, w = display_frame.shape[:2]
            new_w = int(w * self._settings.scale)
            new_h = int(h * self._settings.scale)
            display_frame = cv2.resize(display_frame, (new_w, new_h))

        # Draw detections
        if detection_frame and self._settings.show_bboxes:
            display_frame = self._draw_detections(display_frame, detection_frame)

        # Draw FPS
        if self._settings.show_fps:
            display_frame = self._draw_fps(display_frame, detection_frame)

        # Draw status border (red = drone detected, green = clear)
        if detection_frame and detection_frame.has_drones:
            h, w = display_frame.shape[:2]
            cv2.rectangle(display_frame, (0, 0), (w - 1, h - 1), _COLOR_DETECTION, 4)

        cv2.imshow(self._settings.window_title, display_frame)

        # Update FPS tracking
        now = time.monotonic()
        dt = now - self._last_frame_time
        if dt > 0:
            self._fps_buffer.append(1.0 / dt)
        self._last_frame_time = now

        # Check for quit key (waitKey(1) = 1ms delay = ~realtime)
        key = cv2.waitKey(1) & 0xFF
        return key != ord("q")

    def close(self) -> None:
        """Destroy the display window."""
        cv2.destroyAllWindows()
        self._window_created = False
        self._log.info("Display window closed")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_window(self) -> None:
        """Create the named OpenCV window."""
        cv2.namedWindow(self._settings.window_title, cv2.WINDOW_NORMAL)
        self._window_created = True
        self._log.info("Display window created", title=self._settings.window_title)

    def _draw_detections(
        self,
        frame: np.ndarray,
        detection_frame: DetectionFrame,
    ) -> np.ndarray:
        """Draw bounding boxes and labels for each detection."""
        scale = self._settings.scale

        for det in detection_frame.detections:
            x1 = int(det.bbox.x1 * scale)
            y1 = int(det.bbox.y1 * scale)
            x2 = int(det.bbox.x2 * scale)
            y2 = int(det.bbox.y2 * scale)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), _COLOR_DRONE, _BOX_THICKNESS)

            # Build label
            if self._settings.show_confidence:
                label = f"{det.class_name} {det.confidence:.2f}"
            else:
                label = det.class_name

            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, _FONT_SCALE, _FONT_THICKNESS)
            label_y = max(y1 - 5, text_h + 5)
            cv2.rectangle(
                frame,
                (x1, label_y - text_h - baseline - 2),
                (x1 + text_w + 2, label_y + 2),
                _COLOR_DRONE,
                -1,  # filled
            )
            cv2.putText(
                frame,
                label,
                (x1 + 1, label_y - baseline),
                _FONT,
                _FONT_SCALE,
                _COLOR_TEXT,
                _FONT_THICKNESS,
                cv2.LINE_AA,
            )

        return frame

    def _draw_fps(
        self,
        frame: np.ndarray,
        detection_frame: DetectionFrame | None,
    ) -> np.ndarray:
        """Draw FPS counter and inference time in the top-left corner."""
        fps = sum(self._fps_buffer) / len(self._fps_buffer) if self._fps_buffer else 0.0

        lines = [f"FPS: {fps:.1f}"]
        if detection_frame:
            lines.append(f"Infer: {detection_frame.inference_ms:.1f}ms")
            if detection_frame.has_drones:
                lines.append(f"DRONES: {detection_frame.drone_count}")

        y_offset = 25
        for line in lines:
            (text_w, text_h), _ = cv2.getTextSize(line, _FONT, _FONT_SCALE, 1)
            # Semi-transparent background
            cv2.rectangle(
                frame,
                (5, y_offset - text_h - 5),
                (10 + text_w, y_offset + 5),
                (0, 0, 0),
                -1,
            )
            color = _COLOR_FPS if "DRONES" not in line else _COLOR_DETECTION
            cv2.putText(
                frame,
                line,
                (8, y_offset),
                _FONT,
                _FONT_SCALE,
                color,
                1,
                cv2.LINE_AA,
            )
            y_offset += text_h + 10

        return frame
