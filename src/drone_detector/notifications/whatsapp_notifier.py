"""WhatsApp notification adapter using Evolution API v2.

Sends drone detection alerts as text + optional image to a
configured WhatsApp group and/or individual numbers.

Implements INotifier with:
- Async non-blocking HTTP requests
- Automatic retry with exponential backoff
- Image encoding and compression
- Rich message formatting with detection details
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import structlog

from drone_detector.core.exceptions import NotificationError
from drone_detector.core.interfaces import INotifier
from drone_detector.notifications.evolution_client import EvolutionApiClient
from drone_detector.utils.retry import retry_async

if TYPE_CHECKING:
    from drone_detector.config.settings import AlertSettings, WhatsAppSettings
    from drone_detector.core.domain import AlertEvent

logger = structlog.get_logger(__name__)


def _format_alert_message(event: AlertEvent) -> str:
    """Format a drone detection alert message for WhatsApp.

    Uses WhatsApp markdown formatting:
    - *text* = bold
    - _text_ = italic
    """
    best = event.frame_result.best_detection
    confidence_pct = f"{best.confidence * 100:.1f}%" if best else "N/A"
    dt = datetime.fromtimestamp(event.timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "🚁 *DRONE DETECTADO*",
        "",
        f"📷 Cámara: *{event.camera_name}*",
        f"🔢 Cantidad: *{event.drone_count}* drone(s)",
        f"🎯 Confianza: *{confidence_pct}*",
        f"🕐 Hora: _{dt}_",
        f"📋 ID Alerta: `{event.alert_id}`",
    ]
    return "\n".join(lines)


def _mask_recipient(recipient: str) -> str:
    """Mask recipient identifiers for safe logs.

    Examples:
        120363XXXXXXXXXX@g.us -> 1203***XXXX@g.us
        593XXXXXXXXX -> 593***XXXX
    """
    text = recipient.strip()
    if not text:
        return "***"

    if "@" in text:
        jid, domain = text.split("@", 1)
        if len(jid) <= 6:
            return f"***@{domain}"
        return f"{jid[:4]}***{jid[-4:]}@{domain}"

    digits = text
    if len(digits) <= 6:
        return "***"
    return f"{digits[:3]}***{digits[-4:]}"


class WhatsAppNotifier(INotifier):
    """WhatsApp notifier via Evolution API v2.

    Sends alerts to a configured group JID and optionally to
    additional individual phone numbers.
    """

    def __init__(
        self,
        whatsapp_settings: WhatsAppSettings,
        alert_settings: AlertSettings,
    ) -> None:
        self._ws = whatsapp_settings
        self._alert = alert_settings
        self._log = logger.bind(
            component="WhatsAppNotifier",
            instance=whatsapp_settings.instance_name,
        )
        self._client = EvolutionApiClient(
            base_url=whatsapp_settings.evolution_api_url,
            api_key=whatsapp_settings.api_key.get_secret_value(),
            instance_name=whatsapp_settings.instance_name,
            timeout_seconds=whatsapp_settings.request_timeout_seconds,
        )

    async def send_alert(
        self,
        event: AlertEvent,
        frame: np.ndarray | None = None,
    ) -> bool:
        """Send a drone detection alert via WhatsApp.

        Sends to the configured group and any additional individual numbers.
        If send_image is enabled and a frame is provided, the image is sent
        with the alert message as caption.

        Args:
            event: The detection alert event.
            frame: Optional annotated BGR frame to attach.

        Returns:
            True if all messages sent successfully.
        """
        if not self._ws.enabled:
            self._log.debug("WhatsApp notifications disabled, skipping alert")
            return True

        message_text = _format_alert_message(event)
        recipients = self._build_recipients()

        if not recipients:
            self._log.warning("No recipients configured for WhatsApp alert")
            return False

        # Encode frame to JPEG if needed
        image_bytes: bytes | None = None
        if self._alert.send_image and frame is not None:
            image_bytes = self._encode_frame(frame)

        success = True
        async with self._client:
            for recipient in recipients:
                try:
                    sent = await self._send_to_recipient(
                        recipient=recipient,
                        message=message_text,
                        image_bytes=image_bytes,
                        event=event,
                    )
                    if not sent:
                        success = False
                except Exception as exc:
                    self._log.error(
                        "Failed to send alert to recipient",
                        recipient=_mask_recipient(recipient),
                        error=str(exc),
                        exc_info=True,
                    )
                    success = False

        return success

    async def health_check(self) -> bool:
        """Verify Evolution API is reachable."""
        async with self._client:
            return await self._client.health_check()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_recipients(self) -> list[str]:
        """Build the full list of recipient JIDs/numbers."""
        recipients: list[str] = []
        if self._ws.group_jid:
            recipients.append(self._ws.group_jid)
        recipients.extend(self._ws.individual_numbers)
        return recipients

    async def _send_to_recipient(
        self,
        recipient: str,
        message: str,
        image_bytes: bytes | None,
        event: AlertEvent,
    ) -> bool:
        """Send text or image message to a single recipient."""
        try:
            if image_bytes:
                filename = f"drone_{event.alert_id[:8]}.jpg"
                await retry_async(
                    self._client.send_image,
                    recipient,
                    image_bytes,
                    message,
                    filename,
                    max_attempts=self._ws.max_retries,
                    initial_delay=1.0,
                    exceptions=(NotificationError,),
                )
                self._log.info(
                    "Alert image sent",
                    recipient=_mask_recipient(recipient),
                    drone_count=event.drone_count,
                    confidence=f"{event.best_confidence:.2f}",
                )
            else:
                await retry_async(
                    self._client.send_text,
                    recipient,
                    message,
                    max_attempts=self._ws.max_retries,
                    initial_delay=1.0,
                    exceptions=(NotificationError,),
                )
                self._log.info(
                    "Alert text sent",
                    recipient=_mask_recipient(recipient),
                    drone_count=event.drone_count,
                )
            return True
        except NotificationError as exc:
            self._log.error(
                "Alert send failed after retries",
                recipient=_mask_recipient(recipient),
                error=str(exc),
            )
            return False

    def _encode_frame(self, frame: np.ndarray) -> bytes | None:
        """Encode a BGR frame to JPEG bytes.

        Args:
            frame: BGR numpy array.

        Returns:
            JPEG bytes or None on encoding failure.
        """
        try:
            import cv2

            encode_params = [
                cv2.IMWRITE_JPEG_QUALITY,
                self._alert.image_quality,
            ]
            ok, buffer = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                self._log.warning("Frame JPEG encoding failed")
                return None
            return bytes(buffer)
        except Exception as exc:
            self._log.warning("Frame encoding error", error=str(exc))
            return None
