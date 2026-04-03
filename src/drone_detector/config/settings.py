"""Application settings loaded from environment variables and .env file.

Uses Pydantic Settings for strict typing and validation.
All sensitive values (API keys, passwords) come only from environment.

IMPORTANT about .env inline comments:
    python-dotenv does NOT strip inline comments from values.
    Always put comments on their own line:
        # OK:    KEY=value
        #        # comment above
        # BAD:   KEY=value  # this becomes part of the value!
    The _strip_comment() validator below provides a defensive fallback
    for string fields that might accidentally contain a comment prefix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from drone_detector.core.domain import BackendType, CameraType, RunMode


def _strip_comment(value: str) -> str:
    """Strip accidental inline comments from string env-var values.

    python-dotenv does not strip inline comments, so a line like:
        KEY=   # some explanation
    gets parsed as '# some explanation' instead of ''.

    This validator normalises that by treating any value that starts
    with '#' (after stripping whitespace) as an empty string.
    """
    stripped = value.strip()
    if stripped.startswith("#"):
        return ""
    return stripped


class CameraSettings(BaseSettings):
    """Camera source configuration."""

    model_config = SettingsConfigDict(env_prefix="CAMERA_", extra="ignore")

    type: CameraType = CameraType.WEBCAM
    device_index: int = 0
    rtsp_url: str = ""
    http_url: str = ""
    name: str = "Main Camera"
    id: str = "cam0"
    reconnect_attempts: int = 10
    reconnect_delay_seconds: float = 5.0
    frame_width: int = 0
    frame_height: int = 0
    fps_cap: int = 30

    @field_validator("rtsp_url", "http_url", mode="before")
    @classmethod
    def sanitize_url(cls, v: object) -> str:
        return _strip_comment(str(v)) if v is not None else ""


class DetectionSettings(BaseSettings):
    """Detection model configuration."""

    model_config = SettingsConfigDict(env_prefix="DETECTION_", extra="ignore")

    backend: BackendType = BackendType.ONNX
    # Default to a fine-tuned single-class drone model.
    # Supports local path or remote URL.
    model_path: str = (
        "https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x/resolve/main/weight/best.pt"
    )
    model_variant: Literal["yolo11n", "yolo11s", "yolo11m", "yolo11x"] = "yolo11x"
    confidence_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=1.0)
    input_size: int = Field(default=960, ge=320, le=1280)
    device: str = "cpu"
    # Fine-tuned single-class drone models generally use class 0.
    # For COCO fallback, use class 4 (airplane proxy).
    drone_class_ids: list[int] = Field(default_factory=lambda: [0])
    use_tiling: bool = True
    tile_size: int = 640
    tile_overlap: float = 0.2
    num_threads: int = 0

    @field_validator("model_path", mode="before")
    @classmethod
    def sanitize_model_path(cls, v: object) -> str:
        """Strip accidental inline comments from model_path."""
        return _strip_comment(str(v)) if v is not None else ""

    @model_validator(mode="after")
    def warn_if_likely_coco_person_class(self) -> DetectionSettings:
        """Warn when config is likely to detect persons as drones.

        If model_path is empty, the app auto-downloads YOLO11 COCO weights,
        where class 0 is "person" and class 4 is "airplane".
        Using class 0 with COCO causes face/person false positives for drones.
        """
        auto_coco = self.model_path == ""
        if auto_coco and 0 in self.drone_class_ids:
            import warnings

            warnings.warn(
                "DETECTION_DRONE_CLASS_IDS includes class 0 while using auto YOLO11 "
                "COCO weights (DETECTION_MODEL_PATH is empty). In COCO, class 0 is "
                "'person', which causes face/person false positives. "
                "Use DETECTION_DRONE_CLASS_IDS=[4] for COCO, or load a fine-tuned "
                "drone model where class 0 is actually 'drone'.",
                stacklevel=2,
            )
        return self


class AlertSettings(BaseSettings):
    """Alert throttling and behavior configuration."""

    model_config = SettingsConfigDict(env_prefix="ALERT_", extra="ignore")

    # Minimum seconds between WhatsApp alerts per camera
    cooldown_seconds: float = Field(default=30.0, ge=1.0)
    # Send annotated image with alert? (false = text only)
    send_image: bool = True
    # Maximum image JPEG quality (1-95)
    image_quality: int = Field(default=75, ge=1, le=95)
    # Minimum confidence to trigger an alert
    min_confidence: float = Field(default=0.50, ge=0.1, le=1.0)
    # Minimum detections to trigger alert (avoid single-frame false positives)
    min_detections: int = Field(default=1, ge=1)
    # Number of consecutive frames with valid detection required
    # before sending an alert (reduces one-frame false positives).
    confirmation_frames: int = Field(default=4, ge=1, le=120)


class WhatsAppSettings(BaseSettings):
    """Evolution API v2 WhatsApp notification settings."""

    model_config = SettingsConfigDict(env_prefix="WHATSAPP_", extra="ignore")

    enabled: bool = True
    evolution_api_url: str = ""  # e.g. https://evolution.myserver.com
    api_key: SecretStr = SecretStr("")
    instance_name: str = ""  # Evolution API instance name
    # Group JID for alerts: format 120363XXXXXXXXX@g.us
    group_jid: str = ""
    # Optional: also send to individual numbers (comma-separated)
    individual_numbers: list[str] = Field(default_factory=list)
    # HTTP request timeout seconds
    request_timeout_seconds: float = 10.0
    # Max retries on transient failure
    max_retries: int = 3

    @field_validator("evolution_api_url", mode="before")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")


class DisplaySettings(BaseSettings):
    """Display window configuration."""

    model_config = SettingsConfigDict(env_prefix="DISPLAY_", extra="ignore")

    # Draw bounding boxes on frames
    show_bboxes: bool = True
    # Show confidence scores
    show_confidence: bool = True
    # Show FPS counter
    show_fps: bool = True
    # Window title
    window_title: str = "Drone Detector"
    # Scale factor for display (1.0 = original size)
    scale: float = 1.4


class LoggingSettings(BaseSettings):
    """Logging configuration."""

    model_config = SettingsConfigDict(env_prefix="LOG_", extra="ignore")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    file_path: str = ""
    max_file_mb: int = 50
    backup_count: int = 5
    json_format: bool = False

    @field_validator("file_path", mode="before")
    @classmethod
    def sanitize_file_path(cls, v: object) -> str:
        """Strip accidental inline comments from log file path."""
        return _strip_comment(str(v)) if v is not None else ""


class AppSettings(BaseSettings):
    """Root application settings.

    Reads from environment variables and optional .env file.
    Nested settings use their own env prefixes.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="APP_",
        extra="ignore",
        case_sensitive=False,
    )

    run_mode: RunMode = RunMode.DESKTOP
    # Models directory for caching downloaded weights
    models_dir: Path = Path("models")
    # Data directory for logs, snapshots, etc.
    data_dir: Path = Path("data")

    camera: CameraSettings = Field(default_factory=CameraSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    alert: AlertSettings = Field(default_factory=AlertSettings)
    whatsapp: WhatsAppSettings = Field(default_factory=WhatsAppSettings)
    display: DisplaySettings = Field(default_factory=DisplaySettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @model_validator(mode="after")
    def ensure_directories(self) -> AppSettings:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self

    @model_validator(mode="after")
    def validate_whatsapp_if_enabled(self) -> AppSettings:
        if self.whatsapp.enabled:
            missing = []
            if not self.whatsapp.evolution_api_url:
                missing.append("WHATSAPP_EVOLUTION_API_URL")
            if not self.whatsapp.api_key.get_secret_value():
                missing.append("WHATSAPP_API_KEY")
            if not self.whatsapp.instance_name:
                missing.append("WHATSAPP_INSTANCE_NAME")

            has_group = bool(self.whatsapp.group_jid)
            has_individuals = len(self.whatsapp.individual_numbers) > 0
            if not has_group and not has_individuals:
                missing.append("WHATSAPP_GROUP_JID or WHATSAPP_INDIVIDUAL_NUMBERS")
            if missing:
                import warnings

                warnings.warn(
                    f"WhatsApp notifications enabled but missing: {', '.join(missing)}. "
                    "Notifications will be disabled.",
                    stacklevel=2,
                )
                # Pydantic v2: use model_copy to produce a new instance with
                # enabled=False, then replace the field on self.
                disabled_wa = self.whatsapp.model_copy(update={"enabled": False})
                object.__setattr__(self, "whatsapp", disabled_wa)
        return self


def load_settings(env_file: str = ".env") -> AppSettings:
    """Load and validate all application settings.

    Loads the .env file into os.environ FIRST (with override=False so
    real environment variables always win), then instantiates each
    pydantic-settings sub-class so they all read from the same
    populated os.environ.  This is necessary because pydantic-settings
    v2 does NOT propagate env_file from a parent BaseSettings to nested
    sub-settings instances that are created via default_factory.

    Args:
        env_file: Path to the .env file (default: ".env").

    Raises:
        SystemExit: On configuration validation failure.
    """
    # Step 1 — populate os.environ from the .env file so every
    # BaseSettings sub-class can read it regardless of its own
    # model_config.  override=False means real env-vars always win.
    from dotenv import load_dotenv

    load_dotenv(env_file, override=False)

    # Step 2 — instantiate sub-settings (they now read from os.environ)
    try:
        return AppSettings(
            camera=CameraSettings(),
            detection=DetectionSettings(),
            alert=AlertSettings(),
            whatsapp=WhatsAppSettings(),
            display=DisplaySettings(),
            logging=LoggingSettings(),
        )
    except Exception as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc
