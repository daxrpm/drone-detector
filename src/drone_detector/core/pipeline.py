"""Detection pipeline: the main processing loop.

The pipeline ties together:
- Frame source (camera)
- Detector (YOLO11)
- Alert throttle (cooldown)
- Notifier (WhatsApp)
- Display (optional)
- Health metrics

Designed for 24/7 operation:
- Frame drops are logged but never crash the loop
- Camera disconnection triggers reconnection (handled in camera layer)
- Notifier failures are logged but never crash the loop
- All timing is monotonic-clock based

Run mode:
- DESKTOP: shows OpenCV window, exits on 'q' keypress
- SERVER: no window, runs until SIGTERM/SIGINT
"""

from __future__ import annotations

import asyncio
import signal
import threading
import time
import uuid
from typing import TYPE_CHECKING

import numpy as np
import structlog

from drone_detector.core.domain import AlertEvent, SystemHealth
from drone_detector.core.exceptions import ModelInferenceError

if TYPE_CHECKING:
    from drone_detector.config.settings import AppSettings
    from drone_detector.core.domain import DetectionFrame
    from drone_detector.core.interfaces import (
        IAlertThrottle,
        IDetector,
        IDisplay,
        IFrameSource,
        INotifier,
    )

logger = structlog.get_logger(__name__)


class DetectionPipeline:
    """Main processing pipeline for drone detection.

    The pipeline runs synchronously in the main thread (required for
    OpenCV display). Async notifications are dispatched to a background
    asyncio event loop via run_coroutine_threadsafe().

    Architecture:
        Main thread: frame capture → detection → display → throttle check
        Background thread: asyncio loop for WhatsApp HTTP calls
    """

    def __init__(
        self,
        settings: AppSettings,
        camera: IFrameSource,
        detector: IDetector,
        throttle: IAlertThrottle,
        notifier: INotifier,
        display: IDisplay | None = None,
    ) -> None:
        self._settings = settings
        self._camera = camera
        self._detector = detector
        self._throttle = throttle
        self._notifier = notifier
        self._display = display
        self._log = logger.bind(
            component="DetectionPipeline",
            camera_id=camera.camera_info.camera_id,
            run_mode=settings.run_mode.value,
        )

        # State
        self._running = False
        self._start_time: float = 0.0
        self._frame_id: int = 0
        self._frames_dropped: int = 0
        self._detections_total: int = 0
        self._alerts_sent: int = 0
        self._alerts_failed: int = 0
        self._last_detection_time: float | None = None
        self._inference_times: list[float] = []
        self._consecutive_valid_detections: int = 0

        # Asyncio loop in background thread for notifier
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the detection pipeline.

        Runs until stopped via stop() or 'q' key (desktop mode).
        Blocks the calling thread.
        """
        self._log.info("Starting detection pipeline")
        self._start_time = time.monotonic()
        self._running = True

        # Setup signal handling for graceful shutdown
        self._register_signal_handlers()

        # Start background async loop for notifications
        self._start_async_loop()

        try:
            with self._camera, self._detector:
                self._log.info("Camera and detector initialized, entering main loop")
                self._main_loop()
        except KeyboardInterrupt:
            self._log.info("Keyboard interrupt received")
        except Exception as exc:
            self._log.exception("Fatal error in pipeline", error=str(exc))
            raise
        finally:
            self._cleanup()

    def stop(self) -> None:
        """Signal the pipeline to stop gracefully."""
        self._log.info("Stop requested")
        self._running = False

    def get_health(self) -> SystemHealth:
        """Return current system health metrics."""
        uptime = time.monotonic() - self._start_time if self._start_time else 0.0
        avg_inference = (
            sum(self._inference_times) / len(self._inference_times)
            if self._inference_times
            else 0.0
        )
        # Rolling FPS estimate from last N inference times
        current_fps = 0.0
        if len(self._inference_times) >= 2:
            # Use last 30 frames' total time
            recent = self._inference_times[-30:]
            if sum(recent) > 0:
                current_fps = len(recent) / (sum(recent) / 1000.0)

        return SystemHealth(
            uptime_seconds=uptime,
            frames_processed=self._frame_id,
            frames_dropped=self._frames_dropped,
            detections_total=self._detections_total,
            alerts_sent=self._alerts_sent,
            alerts_failed=self._alerts_failed,
            current_fps=current_fps,
            inference_avg_ms=avg_inference,
            camera_connected=self._camera.is_connected,
            last_detection_timestamp=self._last_detection_time,
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _main_loop(self) -> None:
        """Core frame processing loop.

        Runs until _running is False or user quits display.
        """
        while self._running:
            # 1. Capture frame
            frame = self._camera.read_frame()
            if frame is None:
                self._frames_dropped += 1
                time.sleep(0.005)  # 5ms backoff when no frame available
                continue

            self._frame_id += 1

            # 2. Run detection
            detection_frame = self._run_detection(frame)
            if detection_frame is None:
                continue

            # Track inference timing (keep last 100 for stats)
            self._inference_times.append(detection_frame.inference_ms)
            if len(self._inference_times) > 100:
                self._inference_times = self._inference_times[-100:]

            # 3. Log detection summary periodically
            if self._frame_id % 300 == 0:  # Every 300 frames
                self._log_status(detection_frame)

            # 4. Handle detections
            if detection_frame.has_drones:
                self._detections_total += detection_frame.drone_count
                self._last_detection_time = time.monotonic()
                best = detection_frame.best_detection
                best_conf = best.confidence if best else 0.0

                if best_conf >= self._settings.alert.min_confidence:
                    self._consecutive_valid_detections += 1
                else:
                    self._consecutive_valid_detections = 0

                # Keep this as debug to avoid log flooding on every frame.
                self._log.debug(
                    "Drone candidate detected",
                    count=detection_frame.drone_count,
                    confidence=f"{best_conf:.2f}",
                    streak=self._consecutive_valid_detections,
                    required_streak=self._settings.alert.confirmation_frames,
                    inference_ms=f"{detection_frame.inference_ms:.1f}",
                )
                self._handle_detection(detection_frame, frame)
            else:
                self._consecutive_valid_detections = 0

            # 5. Update display (desktop mode)
            if self._display is not None:
                should_continue = self._display.show(frame, detection_frame)
                if not should_continue:
                    self._log.info("User requested quit via display")
                    self._running = False

    def _run_detection(self, frame: np.ndarray) -> DetectionFrame | None:
        """Run inference, catching and logging any errors."""
        try:
            return self._detector.detect(frame, self._frame_id)
        except ModelInferenceError as exc:
            self._log.error("Inference error, skipping frame", error=str(exc))
            return None
        except Exception as exc:
            self._log.exception("Unexpected inference error", error=str(exc))
            return None

    def _handle_detection(
        self,
        detection_frame: DetectionFrame,
        frame: np.ndarray,
    ) -> None:
        """Decide whether to alert and dispatch notification."""
        camera_id = self._camera.camera_info.camera_id

        if not self._throttle.should_alert(camera_id, detection_frame.drone_count):
            return

        # Check minimum confidence
        best = detection_frame.best_detection
        if best and best.confidence < self._settings.alert.min_confidence:
            self._log.debug(
                "Detection below min confidence threshold",
                confidence=best.confidence,
                threshold=self._settings.alert.min_confidence,
            )
            return

        # Temporal confirmation (consecutive frames) to reduce false positives
        if self._consecutive_valid_detections < self._settings.alert.confirmation_frames:
            self._log.debug(
                "Detection not confirmed yet",
                streak=self._consecutive_valid_detections,
                required=self._settings.alert.confirmation_frames,
            )
            return

        self._log.info(
            "Drone detection confirmed",
            count=detection_frame.drone_count,
            confidence=f"{best.confidence:.2f}" if best else "0.00",
            streak=self._consecutive_valid_detections,
            required_streak=self._settings.alert.confirmation_frames,
        )

        alert = AlertEvent(
            frame_result=detection_frame,
            camera_id=camera_id,
            camera_name=self._camera.camera_info.name,
            alert_id=str(uuid.uuid4()),
        )

        # Annotate frame for the notification image
        annotated_frame = self._annotate_frame(frame, detection_frame)

        # Dispatch alert asynchronously (never blocks the main loop)
        self._dispatch_alert_async(alert, annotated_frame)
        self._throttle.record_alert_sent(camera_id)

    # ------------------------------------------------------------------
    # Async notification dispatch
    # ------------------------------------------------------------------

    def _dispatch_alert_async(
        self,
        event: AlertEvent,
        frame: np.ndarray,
    ) -> None:
        """Schedule alert sending in the background asyncio loop."""
        if self._async_loop is None:
            self._log.error("Async loop not running, cannot dispatch alert")
            return

        future = asyncio.run_coroutine_threadsafe(
            self._send_alert_coro(event, frame),
            self._async_loop,
        )
        # Non-blocking: we don't wait for the result
        future.add_done_callback(self._on_alert_done)

    async def _send_alert_coro(
        self,
        event: AlertEvent,
        frame: np.ndarray,
    ) -> bool:
        """Coroutine: send alert and update counters."""
        try:
            success = await self._notifier.send_alert(event, frame)
            if success:
                self._alerts_sent += 1
            else:
                self._alerts_failed += 1
            return success
        except Exception as exc:
            self._log.error("Alert coroutine failed", error=str(exc), exc_info=True)
            self._alerts_failed += 1
            return False

    def _on_alert_done(self, future: asyncio.Future) -> None:  # type: ignore[type-arg]
        """Callback when alert future completes."""
        exc = future.exception()
        if exc:
            self._log.error("Alert future raised exception", error=str(exc))

    def _start_async_loop(self) -> None:
        """Start asyncio event loop in background thread."""
        self._async_loop = asyncio.new_event_loop()

        def run_loop() -> None:
            asyncio.set_event_loop(self._async_loop)  # type: ignore[arg-type]
            self._async_loop.run_forever()  # type: ignore[union-attr]

        self._async_thread = threading.Thread(
            target=run_loop,
            daemon=True,
            name="async-notifier",
        )
        self._async_thread.start()
        self._log.info("Background async loop started")

    def _stop_async_loop(self) -> None:
        """Stop the background asyncio event loop."""
        if self._async_loop and not self._async_loop.is_closed():
            self._async_loop.call_soon_threadsafe(self._async_loop.stop)
        if self._async_thread:
            self._async_thread.join(timeout=5.0)
        self._log.info("Background async loop stopped")

    # ------------------------------------------------------------------
    # Frame annotation
    # ------------------------------------------------------------------

    def _annotate_frame(
        self,
        frame: np.ndarray,
        detection_frame: DetectionFrame,
    ) -> np.ndarray:
        """Draw bounding boxes on frame for the alert image."""
        import cv2

        annotated = frame.copy()
        for det in detection_frame.detections:
            cv2.rectangle(
                annotated,
                (det.bbox.x1, det.bbox.y1),
                (det.bbox.x2, det.bbox.y2),
                (0, 0, 255),
                2,
            )
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (det.bbox.x1, max(det.bbox.y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return annotated

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        """Release all resources on shutdown."""
        self._log.info("Cleaning up pipeline resources")
        if self._display:
            self._display.close()
        self._stop_async_loop()
        health = self.get_health()
        self._log.info(
            "Pipeline stopped",
            uptime_seconds=round(health.uptime_seconds, 1),
            frames_processed=health.frames_processed,
            detections_total=health.detections_total,
            alerts_sent=health.alerts_sent,
            alerts_failed=health.alerts_failed,
        )

    def _register_signal_handlers(self) -> None:
        """Register SIGTERM and SIGINT for graceful shutdown."""

        def _handle_signal(sig: int, _frame: object) -> None:
            self._log.info("Signal received, stopping pipeline", signal=sig)
            self._running = False

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    def _log_status(self, detection_frame: DetectionFrame) -> None:
        """Log periodic status update."""
        health = self.get_health()
        self._log.info(
            "Pipeline status",
            fps=round(health.current_fps, 1),
            inference_ms=round(detection_frame.inference_ms, 1),
            frames=health.frames_processed,
            dropped=health.frames_dropped,
            detections_total=health.detections_total,
            alerts_sent=health.alerts_sent,
        )
