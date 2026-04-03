# 🚁 Drone Detector

Real-time drone detection system using **YOLO11** with CPU-optimized inference via **ONNX** or **Intel OpenVINO**, supporting local webcams and IP cameras (Dahua, Hikvision, etc.), with automated **WhatsApp alerts** via [Evolution API v2](https://doc.evolution-api.com/v2/en/get-started/introduction).

Built for 24/7 unattended operation on Linux. No GPU required (but GPU-accelerated if available).

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Detection Pipeline                   │
│                                                         │
│  IFrameSource   →   IDetector   →   IAlertThrottle     │
│  (Camera)           (YOLO11)        (Cooldown)          │
│                          │                              │
│                          ↓                              │
│                    DetectionFrame                       │
│                     /         \                         │
│               IDisplay       INotifier                  │
│            (OpenCV window)  (WhatsApp)                  │
└─────────────────────────────────────────────────────────┘
```

**Hexagonal Architecture** — all concrete implementations depend on abstract interfaces. Easy to swap backends, cameras, and notifiers.

## Features

- **YOLO11s/n/m** — best CPU inference speed in its class
- **ONNX Runtime** (~30ms/frame on i9-12900KS) or **OpenVINO** (~11ms/frame) backends
- **Webcam** and **IP camera (RTSP/HTTP)** support — compatible with Dahua, Hikvision, Axis
- **Threaded RTSP frame grabber** — prevents buffer stale frame issues
- **Automatic camera reconnection** with exponential backoff
- **WhatsApp alerts** via Evolution API v2 — text + annotated snapshot
- **Per-camera cooldown** — prevent WhatsApp flooding
- **Desktop mode** with annotated OpenCV window
- **Server mode** — headless, suitable for systemd/Docker
- **Structured logging** with rotation (structlog)
- **24/7 resilient** — all errors are caught, logged, and recovered
- Managed with **UV** — fast, reproducible, no virtualenv hassle

## Requirements

- Python ≥ 3.11
- Linux (tested on Ubuntu 22.04 / Fedora 39)
- [UV](https://docs.astral.sh/uv/) package manager
- [Evolution API v2](https://github.com/EvolutionAPI/evolution-api) server (for WhatsApp alerts)

## Quick Start

### 1. Install UV

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc  # or restart terminal
```

### 2. Clone and install

```bash
git clone <repo-url> drone-detector
cd drone-detector
uv sync
```

For OpenVINO support (Intel CPUs — faster inference):
```bash
uv sync --extra openvino
```

For NVIDIA GPU support:
```bash
uv sync --extra gpu
```

### 3. Configure

```bash
cp .env.example .env
# Edit .env with your settings
nano .env
```

**Minimum configuration for local webcam without WhatsApp:**
```env
CAMERA_TYPE=webcam
CAMERA_DEVICE_INDEX=0
DETECTION_BACKEND=onnx
DETECTION_MODEL_VARIANT=yolo11x
DETECTION_MODEL_PATH=https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x/resolve/main/weight/best.pt
DETECTION_DRONE_CLASS_IDS=[0]
DETECTION_INPUT_SIZE=960
DETECTION_USE_TILING=true
WHATSAPP_ENABLED=false
```

**With WhatsApp alerts:**
```env
WHATSAPP_ENABLED=true
WHATSAPP_EVOLUTION_API_URL=https://your-evolution-api.com
WHATSAPP_API_KEY=your-api-key
WHATSAPP_INSTANCE_NAME=your-instance
WHATSAPP_GROUP_JID=120363XXXXXXXXXXXXXXXXX@g.us
```

### 4. Run

```bash
# Desktop mode (shows detection window)
uv run drone-detector

# Server/headless mode
uv run drone-detector --mode server

# IP camera (RTSP)
CAMERA_TYPE=ip_rtsp CAMERA_RTSP_URL="rtsp://admin:pass@192.168.1.10:554/stream" uv run drone-detector
```

## Configuration Reference

All settings can be set in `.env` or as environment variables. See [`.env.example`](.env.example) for full documentation.

| Variable | Default | Description |
|---|---|---|
| `APP_RUN_MODE` | `desktop` | `desktop` or `server` |
| `CAMERA_TYPE` | `webcam` | `webcam`, `ip_rtsp`, `ip_http` |
| `CAMERA_RTSP_URL` | — | RTSP URL for IP cameras |
| `DETECTION_BACKEND` | `onnx` | `pytorch`, `onnx`, `openvino` |
| `DETECTION_MODEL_VARIANT` | `yolo11x` | `yolo11n`, `yolo11s`, `yolo11m`, `yolo11x` |
| `DETECTION_MODEL_PATH` | HF fine-tuned drone model URL | Local path or HTTP URL |
| `DETECTION_CONFIDENCE_THRESHOLD` | `0.45` | Detection confidence (0-1) |
| `ALERT_COOLDOWN_SECONDS` | `30` | Seconds between WhatsApp alerts |
| `ALERT_CONFIRMATION_FRAMES` | `4` | Consecutive detection frames required before alert |
| `WHATSAPP_ENABLED` | `true` | Enable/disable WhatsApp |
| `WHATSAPP_EVOLUTION_API_URL` | — | Evolution API v2 URL |
| `WHATSAPP_API_KEY` | — | Evolution API key |
| `WHATSAPP_GROUP_JID` | — | WhatsApp group JID (optional if using individuals) |
| `WHATSAPP_INDIVIDUAL_NUMBERS` | `[]` | Direct phone targets list (optional if using group) |

## IP Camera Setup (Dahua)

Dahua cameras RTSP URL format:
```
rtsp://admin:password@192.168.1.10:554/cam/realmonitor?channel=1&subtype=0
```
- `subtype=0` = main stream (high resolution)
- `subtype=1` = sub stream (lower resolution, recommended for CPU)

```env
CAMERA_TYPE=ip_rtsp
CAMERA_RTSP_URL=rtsp://admin:your_password@192.168.1.10:554/cam/realmonitor?channel=1&subtype=1
CAMERA_NAME=Dahua Exterior
```

## Inference Backends

| Backend | Speed (i9-12900KS) | Setup | Best For |
|---|---|---|---|
| `pytorch` | 43ms/frame | Zero setup | Development/debugging |
| `onnx` | 31ms/frame | Auto-exported | General CPU use |
| `openvino` | 11ms/frame | Auto-exported | Intel CPUs (recommended) |

The first run exports the model automatically. Subsequent runs use the cached export.

## Recommended Model (Real Drone Class)

By default this project is configured to use:

- **doguilmak/Drone-Detection-YOLOv11x**
- Fine-tuned single class: `drone`
- Hugging Face model URL:
  `https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x/resolve/main/weight/best.pt`

Why this matters:

- COCO YOLO models do **not** have a real drone class.
- COCO class `0` is `person`, and class `4` is `airplane` (proxy only).
- A fine-tuned drone model significantly reduces face/person false positives.

The app supports remote model URLs directly (`DETECTION_MODEL_PATH=https://...`) and caches them in `models/` automatically.

## Model Variants (COCO baseline)

| Variant | Size | Speed (ONNX) | mAP | Best For |
|---|---|---|---|---|
| `yolo11n` | 10MB | ~15ms | 39.5 | Weak CPUs, fastest |
| `yolo11s` | 36MB | ~31ms | 47.0 | **Recommended** balance |
| `yolo11m` | 77MB | ~76ms | 51.5 | Best accuracy |
| `yolo11x` | 218MB | ~196ms | 54.7 | Highest accuracy, heavy CPU |

**Note:** COCO models are baseline only for drones. For production drone detection, use a fine-tuned drone model (`class 0 = drone`) like the configured Hugging Face model.

## Running as a System Service (Linux)

Create `/etc/systemd/system/drone-detector.service`:

```ini
[Unit]
Description=Drone Detector Service
After=network.target
Wants=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/drone-detector
ExecStart=/home/your-user/.local/bin/uv run drone-detector --mode server
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

# Environment
EnvironmentFile=/path/to/drone-detector/.env

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable drone-detector
sudo systemctl start drone-detector
sudo journalctl -u drone-detector -f  # Follow logs
```

## CLI Commands

```bash
# Run detection (default)
uv run drone-detector

# Force headless server mode
uv run drone-detector --mode server

# Check configuration and API health
uv run drone-detector health

# Inspect model classes (verify which class id is 'drone')
uv run drone-detector inspect-model

# Pre-download and export model (do this once before first run)
uv run drone-detector export-model --variant yolo11x --format onnx
uv run drone-detector export-model --variant yolo11x --format openvino
```

## WhatsApp Setup (Evolution API v2)

1. Deploy [Evolution API v2](https://github.com/EvolutionAPI/evolution-api) on your server
2. Create an instance and connect your WhatsApp number
3. Get the group JID by calling:
   ```
   GET /group/fetchAllGroups/{instance}
   ```
4. Configure `.env` with the URL, API key, instance name, and group JID

Alert message format:
```
🚁 *DRONE DETECTADO*

📷 Cámara: *Main Camera*
🔢 Cantidad: *1* drone(s)
🎯 Confianza: *87.3%*
🕐 Hora: _2026-04-02 20:15:33 UTC_
📋 ID Alerta: `a3f9b21c`
```

## Development

```bash
# Install dev dependencies
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Run tests with coverage
uv run pytest tests/ --cov=src/drone_detector --cov-report=term-missing

# Lint
uv run ruff check src/ tests/

# Type check
uv run mypy src/
```

## Project Structure

```
src/drone_detector/
├── core/
│   ├── domain.py        # Immutable value objects (Detection, DetectionFrame, etc.)
│   ├── interfaces.py    # Abstract ports (IDetector, IFrameSource, etc.)
│   ├── exceptions.py    # Typed domain exceptions
│   ├── pipeline.py      # Main detection loop (24/7 resilient)
│   └── factory.py       # Dependency injection / wiring
├── detection/
│   └── yolo_detector.py # YOLO11 + ONNX/OpenVINO inference
├── camera/
│   ├── base.py          # Base camera with reconnection logic
│   ├── webcam.py        # USB/built-in webcam
│   └── ip_camera.py     # RTSP/HTTP IP cameras (Dahua, etc.)
├── notifications/
│   ├── evolution_client.py   # Evolution API v2 HTTP client
│   ├── whatsapp_notifier.py  # WhatsApp alert adapter
│   └── alert_throttle.py     # Cooldown/throttle logic
├── display/
│   └── opencv_display.py     # OpenCV window renderer
├── config/
│   └── settings.py      # Pydantic settings (env vars + .env)
├── utils/
│   ├── logging.py       # Structlog setup
│   └── retry.py         # Exponential backoff utilities
└── main.py              # CLI entry point (Click)
```

## License

MIT
