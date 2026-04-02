"""Tests for Evolution API v2 client.

Uses httpx mock transport to avoid real HTTP calls.
"""

from __future__ import annotations

import json

import httpx
import pytest

from drone_detector.core.exceptions import NotificationError
from drone_detector.notifications.evolution_client import EvolutionApiClient


class MockTransport(httpx.AsyncBaseTransport):
    """In-memory HTTP transport for testing."""

    def __init__(self, responses: dict[str, tuple[int, dict]]) -> None:
        self._responses = responses

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for pattern, (status, body) in self._responses.items():
            if pattern in path:
                return httpx.Response(
                    status_code=status,
                    json=body,
                    request=request,
                )
        return httpx.Response(404, json={"error": "not found"}, request=request)


@pytest.fixture
def success_transport() -> MockTransport:
    return MockTransport(
        {
            "sendText": (201, {"key": {"id": "msg123"}, "status": "PENDING"}),
            "sendMedia": (201, {"key": {"id": "msg456"}, "status": "PENDING"}),
        }
    )


@pytest.fixture
def error_transport() -> MockTransport:
    return MockTransport(
        {
            "sendText": (500, {"error": "server error"}),
        }
    )


@pytest.mark.asyncio
class TestEvolutionApiClient:
    async def test_send_text_success(self, success_transport: MockTransport) -> None:
        client = EvolutionApiClient(
            base_url="https://evolution.example.com",
            api_key="test-key",
            instance_name="test-instance",
        )
        client._client = httpx.AsyncClient(
            transport=success_transport,
            headers={"apikey": "test-key"},
        )
        result = await client.send_text("120363@g.us", "Hello drone!")
        assert result["key"]["id"] == "msg123"
        assert result["status"] == "PENDING"

    async def test_send_text_server_error_raises(self, error_transport: MockTransport) -> None:
        client = EvolutionApiClient(
            base_url="https://evolution.example.com",
            api_key="test-key",
            instance_name="test-instance",
        )
        client._client = httpx.AsyncClient(
            transport=error_transport,
            headers={"apikey": "test-key"},
        )
        with pytest.raises(NotificationError):
            await client.send_text("120363@g.us", "Hello!")

    async def test_send_image_includes_base64(self, success_transport: MockTransport) -> None:
        client = EvolutionApiClient(
            base_url="https://evolution.example.com",
            api_key="test-key",
            instance_name="test-instance",
        )
        # Capture the request
        captured: list[httpx.Request] = []

        class CapturingTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                captured.append(request)
                return httpx.Response(
                    201,
                    json={"key": {"id": "img123"}, "status": "PENDING"},
                    request=request,
                )

        client._client = httpx.AsyncClient(
            transport=CapturingTransport(),
            headers={"apikey": "test-key"},
        )
        image_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 100  # Fake JPEG header
        await client.send_image("120363@g.us", image_bytes, "Test caption")

        assert len(captured) == 1
        body = json.loads(captured[0].content)
        assert body["mediatype"] == "image"
        assert body["mimetype"] == "image/jpeg"
        assert "media" in body  # base64 field present
        assert body["caption"] == "Test caption"
