"""Application factory: assembles all components from configuration.

Follows the Dependency Injection pattern — all concrete implementations
are wired here. The pipeline only knows about interfaces.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import structlog

from drone_detector.camera.ip_camera import IpRtspCamera
from drone_detector.camera.webcam import WebcamSource
from drone_detector.core.domain import CameraType, RunMode
from drone_detector.core.exceptions import ConfigurationError
from drone_detector.core.interfaces import IDisplay, IFrameSource, INotifier
from drone_detector.core.pipeline import DetectionPipeline
from drone_detector.detection.yolo_detector import Yolo11Detector
from drone_detector.notifications.alert_throttle import CooldownThrottle
from drone_detector.notifications.whatsapp_notifier import WhatsAppNotifier

if TYPE_CHECKING:
    from drone_detector.config.settings import AppSettings

logger = structlog.get_logger(__name__)


def _build_camera(settings: AppSettings) -> IFrameSource:
    """Build the appropriate camera source from settings."""
    camera_settings = settings.camera

    if camera_settings.type == CameraType.WEBCAM:
        logger.info("Building webcam source", device=camera_settings.device_index)
        return WebcamSource(camera_settings)

    if camera_settings.type in (CameraType.IP_RTSP, CameraType.IP_HTTP):
        url = camera_settings.rtsp_url or camera_settings.http_url
        if not url:
            raise ConfigurationError(
                "CAMERA_RTSP_URL or CAMERA_HTTP_URL",
                "Required for IP camera type but not set",
            )
        logger.info("Building IP camera source", type=camera_settings.type.value)
        return IpRtspCamera(camera_settings)

    raise ConfigurationError("CAMERA_TYPE", f"Unknown camera type: {camera_settings.type}")


def _build_display(settings: AppSettings) -> IDisplay | None:
    """Build display adapter for desktop mode, or None for server mode."""
    if settings.run_mode == RunMode.SERVER:
        logger.info("Server mode: no display")
        return None

    # Check if a display is available (DISPLAY env var on Linux)
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        logger.warning(
            "No DISPLAY or WAYLAND_DISPLAY environment variable found. "
            "Falling back to server mode (no window)."
        )
        return None

    try:
        from drone_detector.display.opencv_display import OpenCvDisplay

        logger.info("Building OpenCV display", title=settings.display.window_title)
        return OpenCvDisplay(settings.display)
    except ImportError:
        logger.warning("OpenCV display not available, running headless")
        return None


def _build_notifier(settings: AppSettings) -> INotifier:
    """Build the notification adapter."""
    if settings.whatsapp.enabled:
        recipient_count = (1 if settings.whatsapp.group_jid else 0) + len(
            settings.whatsapp.individual_numbers
        )
        logger.info(
            "Building WhatsApp notifier",
            instance=settings.whatsapp.instance_name,
            recipient_count=recipient_count,
        )
        return WhatsAppNotifier(settings.whatsapp, settings.alert)
    else:
        logger.warning("WhatsApp notifications disabled. Alerts will be logged only.")
        return _NullNotifier()


class _NullNotifier(INotifier):
    """No-op notifier when WhatsApp is disabled."""

    async def send_alert(self, event: object, frame: object = None) -> bool:  # type: ignore[override]
        logger.info(
            "Drone alert (no notifier configured)",
            drone_count=getattr(event, "drone_count", "?"),
            camera=getattr(event, "camera_name", "?"),
        )
        return True

    async def health_check(self) -> bool:
        return True


def build_pipeline(settings: AppSettings) -> DetectionPipeline:
    """Assemble the complete detection pipeline.

    Args:
        settings: Validated application settings.

    Returns:
        Fully configured DetectionPipeline ready to run().
    """
    camera = _build_camera(settings)

    detector = Yolo11Detector(
        settings=settings.detection,
        models_dir=settings.models_dir,
    )

    throttle = CooldownThrottle(
        cooldown_seconds=settings.alert.cooldown_seconds,
        min_confidence=settings.alert.min_confidence,
        min_detections=settings.alert.min_detections,
    )

    notifier = _build_notifier(settings)
    display = _build_display(settings)

    pipeline = DetectionPipeline(
        settings=settings,
        camera=camera,
        detector=detector,
        throttle=throttle,
        notifier=notifier,
        display=display,
    )

    logger.info(
        "Pipeline assembled",
        run_mode=settings.run_mode.value,
        backend=settings.detection.backend.value,
        model=settings.detection.model_variant,
        camera_type=settings.camera.type.value,
        whatsapp_enabled=settings.whatsapp.enabled,
        has_display=display is not None,
    )

    return pipeline
