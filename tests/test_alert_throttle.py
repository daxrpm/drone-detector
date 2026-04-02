"""Tests for the alert throttle/cooldown mechanism."""

from __future__ import annotations

from drone_detector.notifications.alert_throttle import CooldownThrottle


class TestCooldownThrottle:
    def setup_method(self) -> None:
        self.throttle = CooldownThrottle(cooldown_seconds=5.0, min_detections=1)

    def test_first_alert_is_allowed(self) -> None:
        assert self.throttle.should_alert("cam0", drone_count=1) is True

    def test_alert_blocked_within_cooldown(self) -> None:
        self.throttle.record_alert_sent("cam0")
        assert self.throttle.should_alert("cam0", drone_count=1) is False

    def test_different_cameras_independent(self) -> None:
        self.throttle.record_alert_sent("cam0")
        # cam1 is not affected by cam0's cooldown
        assert self.throttle.should_alert("cam1", drone_count=1) is True

    def test_zero_drones_not_allowed(self) -> None:
        assert self.throttle.should_alert("cam0", drone_count=0) is False

    def test_below_min_detections_blocked(self) -> None:
        throttle = CooldownThrottle(cooldown_seconds=5.0, min_detections=3)
        assert throttle.should_alert("cam0", drone_count=2) is False
        assert throttle.should_alert("cam0", drone_count=3) is True

    def test_reset_clears_cooldown(self) -> None:
        self.throttle.record_alert_sent("cam0")
        self.throttle.reset("cam0")
        assert self.throttle.should_alert("cam0", drone_count=1) is True

    def test_time_until_next_alert_zero_before_first(self) -> None:
        remaining = self.throttle.time_until_next_alert("cam0")
        assert remaining == 0.0

    def test_time_until_next_alert_positive_after_alert(self) -> None:
        self.throttle.record_alert_sent("cam0")
        remaining = self.throttle.time_until_next_alert("cam0")
        assert 0.0 < remaining <= 5.0
