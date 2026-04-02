"""Alert throttling to prevent WhatsApp message flooding.

Implements a per-camera cooldown: after an alert is sent for a camera,
no new alert is sent for that camera until the cooldown expires.

Thread-safe: uses threading.Lock for concurrent access protection.
"""

from __future__ import annotations

import threading
import time

import structlog

from drone_detector.core.interfaces import IAlertThrottle

logger = structlog.get_logger(__name__)


class CooldownThrottle(IAlertThrottle):
    """Per-camera cooldown-based alert throttle.

    After sending an alert for camera X, blocks new alerts for X
    for `cooldown_seconds`. Different cameras are throttled independently.

    Also supports a minimum detection count threshold before alerting,
    which prevents single-frame false positives from triggering alerts.
    """

    def __init__(
        self,
        cooldown_seconds: float,
        min_confidence: float = 0.50,
        min_detections: int = 1,
    ) -> None:
        self._cooldown = cooldown_seconds
        self._min_confidence = min_confidence
        self._min_detections = min_detections
        # camera_id -> last alert timestamp
        self._last_alert: dict[str, float] = {}
        self._lock = threading.Lock()
        self._log = logger.bind(
            component="CooldownThrottle",
            cooldown_seconds=cooldown_seconds,
        )

    def should_alert(self, camera_id: str, drone_count: int) -> bool:
        """Decide whether to fire an alert for this camera.

        Returns True only if:
        1. Minimum detection count is met
        2. Cooldown period has expired since last alert
        """
        if drone_count < self._min_detections:
            return False

        with self._lock:
            last_alert = self._last_alert.get(camera_id, 0.0)
            elapsed = time.monotonic() - last_alert
            if elapsed < self._cooldown:
                remaining = self._cooldown - elapsed
                self._log.debug(
                    "Alert suppressed by cooldown",
                    camera_id=camera_id,
                    remaining_seconds=round(remaining, 1),
                )
                return False
        return True

    def record_alert_sent(self, camera_id: str) -> None:
        """Mark that an alert was sent for this camera right now."""
        with self._lock:
            self._last_alert[camera_id] = time.monotonic()
        self._log.debug("Alert recorded", camera_id=camera_id)

    def time_until_next_alert(self, camera_id: str) -> float:
        """Return seconds remaining until next alert is allowed.

        Returns 0.0 if an alert can be sent immediately.
        """
        with self._lock:
            last_alert = self._last_alert.get(camera_id, 0.0)
            elapsed = time.monotonic() - last_alert
            remaining = self._cooldown - elapsed
            return max(0.0, remaining)

    def reset(self, camera_id: str) -> None:
        """Reset cooldown for a camera (useful for testing)."""
        with self._lock:
            self._last_alert.pop(camera_id, None)
