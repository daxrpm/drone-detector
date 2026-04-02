"""Tests for core domain models."""

from __future__ import annotations

import pytest

from drone_detector.core.domain import (
    BoundingBox,
    Detection,
    DetectionFrame,
)


class TestBoundingBox:
    def test_dimensions(self) -> None:
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        assert bbox.width == 100
        assert bbox.height == 100
        assert bbox.area == 10000
        assert bbox.center_x == 60
        assert bbox.center_y == 70

    def test_immutable(self) -> None:
        bbox = BoundingBox(10, 20, 110, 120)
        with pytest.raises(AttributeError):
            bbox.x1 = 0  # type: ignore[misc]


class TestDetection:
    def test_valid_detection(self) -> None:
        det = Detection(
            bbox=BoundingBox(0, 0, 100, 100),
            confidence=0.85,
            class_id=0,
            class_name="drone",
        )
        assert det.confidence == 0.85
        assert det.class_name == "drone"

    def test_invalid_confidence_raises(self) -> None:
        with pytest.raises(ValueError):
            Detection(
                bbox=BoundingBox(0, 0, 100, 100),
                confidence=1.5,
                class_id=0,
                class_name="drone",
            )

    def test_zero_confidence_valid(self) -> None:
        det = Detection(
            bbox=BoundingBox(0, 0, 10, 10),
            confidence=0.0,
            class_id=0,
            class_name="drone",
        )
        assert det.confidence == 0.0


class TestDetectionFrame:
    def _make_frame(self, count: int = 2) -> DetectionFrame:
        detections = tuple(
            Detection(
                bbox=BoundingBox(i * 10, i * 10, i * 10 + 50, i * 10 + 50),
                confidence=0.5 + i * 0.1,
                class_id=0,
                class_name="drone",
            )
            for i in range(count)
        )
        return DetectionFrame(
            detections=detections,
            frame_id=1,
            timestamp=0.0,
            inference_ms=15.0,
            frame_width=640,
            frame_height=480,
        )

    def test_has_drones_true(self) -> None:
        frame = self._make_frame(2)
        assert frame.has_drones is True
        assert frame.drone_count == 2

    def test_has_drones_false(self) -> None:
        frame = self._make_frame(0)
        assert frame.has_drones is False
        assert frame.best_detection is None

    def test_best_detection_is_highest_confidence(self) -> None:
        frame = self._make_frame(3)
        best = frame.best_detection
        assert best is not None
        assert best.confidence == max(d.confidence for d in frame.detections)
