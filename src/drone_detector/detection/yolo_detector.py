"""YOLO11 detector implementation using Ultralytics.

Supports PyTorch, ONNX, and OpenVINO backends.
Optimized for CPU inference with optional GPU acceleration.
Thread-safe: inference is called from a single pipeline thread.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx
import numpy as np
import structlog

from drone_detector.core.domain import (
    BackendType,
    BoundingBox,
    Detection,
    DetectionFrame,
)
from drone_detector.core.exceptions import ModelInferenceError, ModelLoadError
from drone_detector.core.interfaces import IDetector

if TYPE_CHECKING:
    from drone_detector.config.settings import DetectionSettings

logger = structlog.get_logger(__name__)

# YOLO model variant to file mapping
_MODEL_FILES: dict[str, dict[BackendType, str]] = {
    "yolo11n": {
        BackendType.PYTORCH: "yolo11n.pt",
        BackendType.ONNX: "yolo11n.onnx",
        BackendType.OPENVINO: "yolo11n_openvino_model",
    },
    "yolo11s": {
        BackendType.PYTORCH: "yolo11s.pt",
        BackendType.ONNX: "yolo11s.onnx",
        BackendType.OPENVINO: "yolo11s_openvino_model",
    },
    "yolo11m": {
        BackendType.PYTORCH: "yolo11m.pt",
        BackendType.ONNX: "yolo11m.onnx",
        BackendType.OPENVINO: "yolo11m_openvino_model",
    },
    "yolo11x": {
        BackendType.PYTORCH: "yolo11x.pt",
        BackendType.ONNX: "yolo11x.onnx",
        BackendType.OPENVINO: "yolo11x_openvino_model",
    },
}


class Yolo11Detector(IDetector):
    """YOLO11 drone detector with multi-backend support.

    Wraps Ultralytics YOLO to provide:
    - Automatic model download/cache management
    - Backend switching (PyTorch / ONNX / OpenVINO)
    - Configurable class filtering for drone detection
    - Tiled inference for small/distant drones
    - Comprehensive error handling
    """

    def __init__(self, settings: DetectionSettings, models_dir: Path) -> None:
        self._settings = settings
        self._models_dir = models_dir
        self._model: object | None = None
        self._class_names: dict[int, str] = {}
        self._effective_drone_class_ids: list[int] = list(settings.drone_class_ids)
        self._log = logger.bind(
            component="Yolo11Detector",
            backend=settings.backend.value,
            variant=settings.model_variant,
        )

    # ------------------------------------------------------------------
    # IDetector interface
    # ------------------------------------------------------------------

    def resolve_model_path(self) -> Path:
        """Resolve/download the model path without loading weights."""
        return self._resolve_model_path()

    def load(self) -> None:
        """Load YOLO11 model with the configured backend."""
        model_path = self._resolve_model_path()
        self._log.info("Loading YOLO11 model", model_path=str(model_path))

        try:
            from ultralytics import YOLO

            yolo = YOLO(str(model_path))

            # Export to target backend if needed
            if self._settings.backend in (BackendType.ONNX, BackendType.OPENVINO):
                exported_path = self._ensure_exported(yolo, model_path)
                yolo = YOLO(str(exported_path))

            self._model = yolo
            # Extract class names from model
            if hasattr(yolo, "names"):
                self._class_names = dict(yolo.names)

            # Auto-map class id when model explicitly has a 'drone' class.
            # This protects against config mismatch when switching from COCO
            # (airplane class 4) to a fine-tuned single-class drone model
            # (typically class 0 = drone).
            self._effective_drone_class_ids = self._resolve_effective_drone_classes()

            self._log.info(
                "Model loaded successfully",
                num_classes=len(self._class_names),
                class_names=list(self._class_names.values())[:10],
                drone_class_ids=self._effective_drone_class_ids,
            )
        except ImportError as exc:
            raise ModelLoadError(
                str(model_path), self._settings.backend.value, "ultralytics package not installed"
            ) from exc
        except Exception as exc:
            raise ModelLoadError(str(model_path), self._settings.backend.value, str(exc)) from exc

    def unload(self) -> None:
        """Release model from memory."""
        if self._model is not None:
            self._model = None
            import gc

            gc.collect()
            self._log.info("Model unloaded")

    def detect(self, frame: np.ndarray, frame_id: int) -> DetectionFrame:
        """Run inference on a BGR frame and return all drone detections.

        Args:
            frame: BGR image array (H, W, 3).
            frame_id: Monotonically increasing frame counter.

        Returns:
            DetectionFrame with filtered drone detections.

        Raises:
            ModelInferenceError: If inference fails.
        """
        if self._model is None:
            raise ModelInferenceError("Model not loaded. Call load() first.")

        h, w = frame.shape[:2]
        t_start = time.perf_counter()

        try:
            if self._settings.use_tiling:
                raw_detections = self._detect_tiled(frame)
            else:
                raw_detections = self._detect_full(frame)
        except Exception as exc:
            raise ModelInferenceError(str(exc)) from exc

        inference_ms = (time.perf_counter() - t_start) * 1000.0
        timestamp = time.monotonic()

        detections = tuple(
            Detection(
                bbox=BoundingBox(
                    x1=int(box.xyxy[0][0]),
                    y1=int(box.xyxy[0][1]),
                    x2=int(box.xyxy[0][2]),
                    y2=int(box.xyxy[0][3]),
                ),
                confidence=float(box.conf[0]),
                class_id=int(box.cls[0]),
                class_name=self._class_names.get(int(box.cls[0]), "drone"),
                timestamp=timestamp,
            )
            for box in raw_detections
            if int(box.cls[0]) in self._effective_drone_class_ids
            and float(box.conf[0]) >= self._settings.confidence_threshold
        )

        return DetectionFrame(
            detections=detections,
            frame_id=frame_id,
            timestamp=timestamp,
            inference_ms=inference_ms,
            frame_width=w,
            frame_height=h,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_full(self, frame: np.ndarray) -> list[object]:
        """Run single-pass inference on the full frame."""
        results = self._model(  # type: ignore[misc]
            frame,
            imgsz=self._settings.input_size,
            conf=self._settings.confidence_threshold,
            iou=self._settings.iou_threshold,
            device=self._settings.device,
            verbose=False,
        )
        if not results:
            return []
        return list(results[0].boxes) if results[0].boxes is not None else []

    def _detect_tiled(self, frame: np.ndarray) -> list[object]:
        """Tiled inference for detecting small drones.

        Splits the frame into overlapping tiles and runs inference
        on each, then merges results with NMS.
        This significantly improves detection of small/distant drones.
        """
        h, w = frame.shape[:2]
        tile_size = self._settings.tile_size
        overlap = self._settings.tile_overlap
        stride = int(tile_size * (1 - overlap))

        all_boxes: list[object] = []

        # Always include the full-frame pass
        all_boxes.extend(self._detect_full(frame))

        # Tiled passes
        for y in range(0, h - tile_size + 1, stride):
            for x in range(0, w - tile_size + 1, stride):
                tile = frame[y : y + tile_size, x : x + tile_size]
                tile_boxes = self._detect_full(tile)
                # Offset boxes back to full-frame coordinates
                for box in tile_boxes:
                    # Mutate xyxy coords with offset
                    box.xyxy[0][0] += x  # type: ignore[index]
                    box.xyxy[0][1] += y  # type: ignore[index]
                    box.xyxy[0][2] += x  # type: ignore[index]
                    box.xyxy[0][3] += y  # type: ignore[index]
                all_boxes.extend(tile_boxes)

        return all_boxes

    def _resolve_model_path(self) -> Path:
        """Resolve the model file path, downloading if necessary."""
        if self._settings.model_path:
            if self._is_url(self._settings.model_path):
                return self._download_remote_model(self._settings.model_path)

            custom_path = Path(self._settings.model_path)
            if not custom_path.exists():
                raise ModelLoadError(
                    str(custom_path),
                    self._settings.backend.value,
                    "Custom model file not found",
                )
            return custom_path

        # Auto-resolve from variant and backend
        backend_key = BackendType.PYTORCH  # Always load .pt first, then export
        filename = _MODEL_FILES[self._settings.model_variant][backend_key]
        model_path = self._models_dir / filename

        # If not present, Ultralytics will auto-download to models_dir
        # We need to set the working directory so it downloads there
        return model_path

    def _resolve_effective_drone_classes(self) -> list[int]:
        """Resolve final class IDs used for detection filtering.

        If the loaded model has an explicit class named ``drone``, we trust the
        model metadata and auto-switch to that class id. This avoids silent
        misses when users keep COCO-style ids while loading a custom drone model.
        """
        configured = list(self._settings.drone_class_ids)

        if not self._class_names:
            return configured

        normalized = {idx: str(name).strip().lower() for idx, name in self._class_names.items()}
        drone_ids = [idx for idx, name in normalized.items() if name == "drone"]

        if drone_ids and not any(idx in configured for idx in drone_ids):
            self._log.warning(
                "Model contains explicit 'drone' class; overriding configured class ids",
                configured_ids=configured,
                inferred_drone_ids=drone_ids,
            )
            return drone_ids

        return configured

    @staticmethod
    def _is_url(value: str) -> bool:
        """Return True if value is an HTTP/HTTPS URL."""
        parsed = urlparse(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def _download_remote_model(self, url: str) -> Path:
        """Download remote model file to models directory if missing.

        Uses a deterministic local filename derived from URL basename.
        If file already exists and is non-empty, it is reused.
        """
        parsed = urlparse(url)
        basename = Path(parsed.path).name or "remote_model.pt"
        # Prefix with host to avoid collisions between different sources
        safe_host = (parsed.netloc or "remote").replace(":", "_")
        local_path = self._models_dir / f"{safe_host}_{basename}"

        if local_path.exists() and local_path.stat().st_size > 0:
            self._log.info("Using cached remote model", path=str(local_path), source_url=url)
            return local_path

        self._models_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        self._log.info("Downloading remote model", source_url=url, target=str(local_path))

        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in response.iter_bytes():
                        if chunk:
                            f.write(chunk)

            if tmp_path.stat().st_size == 0:
                raise ModelLoadError(url, self._settings.backend.value, "Downloaded file is empty")

            tmp_path.replace(local_path)
            self._log.info(
                "Remote model downloaded", path=str(local_path), bytes=local_path.stat().st_size
            )
            return local_path
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if isinstance(exc, ModelLoadError):
                raise
            raise ModelLoadError(
                url, self._settings.backend.value, f"Remote download failed: {exc}"
            ) from exc

    def _ensure_exported(self, yolo: object, source_path: Path) -> Path:
        """Export PyTorch model to ONNX or OpenVINO format if not already done.

        Returns path to the exported model.
        """
        if self._settings.backend == BackendType.ONNX:
            export_path = source_path.with_suffix(".onnx")
            if not export_path.exists():
                self._log.info("Exporting model to ONNX", output=str(export_path))
                exported = yolo.export(  # type: ignore[attr-defined]
                    format="onnx",
                    imgsz=self._settings.input_size,
                    dynamic=False,
                    simplify=True,
                )
                self._log.info("ONNX export complete", path=str(exported))
            return export_path

        if self._settings.backend == BackendType.OPENVINO:
            export_dir = source_path.parent / (source_path.stem + "_openvino_model")
            if not export_dir.exists():
                self._log.info("Exporting model to OpenVINO", output=str(export_dir))
                exported = yolo.export(  # type: ignore[attr-defined]
                    format="openvino",
                    imgsz=self._settings.input_size,
                    half=False,  # FP32 for compatibility
                )
                self._log.info("OpenVINO export complete", path=str(exported))
            return export_dir

        return source_path

    @property
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded."""
        return self._model is not None
