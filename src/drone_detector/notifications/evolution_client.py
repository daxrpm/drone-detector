"""Evolution API v2 HTTP client.

Handles authentication, request formatting, and error handling
for all Evolution API v2 endpoints used by the drone detector.

API docs: https://doc.evolution-api.com/v2/en/get-started/introduction
"""

from __future__ import annotations

import base64
from typing import Any

import httpx
import structlog

from drone_detector.core.exceptions import NotificationError

logger = structlog.get_logger(__name__)


class EvolutionApiClient:
    """Async HTTP client for Evolution API v2.

    Responsible for:
    - Building correct request headers (apikey auth)
    - Sending text messages to groups or individuals
    - Sending media messages (images) with captions
    - Health-checking the API availability
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        instance_name: str,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._instance_name = instance_name
        self._timeout = httpx.Timeout(timeout_seconds)
        self._log = logger.bind(
            component="EvolutionApiClient",
            instance=instance_name,
        )
        # Shared async client (reuse connections)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> EvolutionApiClient:
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers={
                "apikey": self._api_key,
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def send_text(
        self,
        number: str,
        text: str,
        link_preview: bool = False,
    ) -> dict[str, Any]:
        """Send a plain text message.

        Args:
            number: Recipient number with country code OR group JID.
                    For groups: 120363XXXXXXXXX@g.us
                    For individuals: +5511999999999
            text: Message text (supports *bold*, _italic_, ~strikethrough~).
            link_preview: Whether to show URL preview card.

        Returns:
            API response dict.

        Raises:
            NotificationError: On HTTP error or invalid response.
        """
        payload = {
            "number": number,
            "text": text,
            "linkPreview": link_preview,
        }
        return await self._post(f"message/sendText/{self._instance_name}", payload)

    async def send_image(
        self,
        number: str,
        image_bytes: bytes,
        caption: str = "",
        filename: str = "detection.jpg",
    ) -> dict[str, Any]:
        """Send an image message with optional caption.

        Converts image bytes to base64 for the Evolution API media endpoint.

        Args:
            number: Recipient number or group JID.
            image_bytes: Raw JPEG or PNG image bytes.
            caption: Optional text caption below the image.
            filename: Filename hint for the attachment.

        Returns:
            API response dict.

        Raises:
            NotificationError: On HTTP error or invalid response.
        """
        # Evolution API accepts base64 in the media field
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        mime_type = "image/jpeg" if filename.endswith(".jpg") else "image/png"

        payload = {
            "number": number,
            "mediatype": "image",
            "mimetype": mime_type,
            "caption": caption,
            "media": b64_image,
            "fileName": filename,
        }
        return await self._post(f"message/sendMedia/{self._instance_name}", payload)

    async def health_check(self) -> bool:
        """Check if the Evolution API server is reachable.

        Returns:
            True if the server responds with a valid status.
        """
        try:
            client = await self._get_client()
            response = await client.get(f"{self._base_url}/")
            return response.status_code < 500
        except Exception as exc:
            self._log.warning("Health check failed", error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute a POST request to the Evolution API.

        Args:
            endpoint: API path (without base URL or leading slash).
            payload: JSON payload.

        Returns:
            Parsed JSON response.

        Raises:
            NotificationError: On connection error, timeout, or HTTP error.
        """
        url = f"{self._base_url}/{endpoint}"
        try:
            client = await self._get_client()
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            raise NotificationError("evolution-api", f"Request timed out: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise NotificationError(
                "evolution-api",
                f"HTTP {exc.response.status_code}: {exc.response.text[:200]}",
            ) from exc
        except httpx.NetworkError as exc:
            raise NotificationError("evolution-api", f"Network error: {exc}") from exc
        except Exception as exc:
            raise NotificationError("evolution-api", f"Unexpected error: {exc}") from exc

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or lazily create the shared HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers={
                    "apikey": self._api_key,
                    "Content-Type": "application/json",
                },
            )
        return self._client
