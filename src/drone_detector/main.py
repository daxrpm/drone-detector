"""CLI entry point for the drone detector.

Usage:
    uv run drone-detector                    # Use .env configuration
    uv run drone-detector --mode server      # Force server/headless mode
    uv run drone-detector --mode desktop     # Force desktop mode with window
    uv run drone-detector --camera webcam    # Override camera type
    uv run drone-detector --backend openvino # Override inference backend
    uv run drone-detector health             # Check system health and exit
"""

from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group(invoke_without_command=True)
@click.option(
    "--mode",
    type=click.Choice(["desktop", "server"], case_sensitive=False),
    default=None,
    help="Run mode: 'desktop' shows a window, 'server' runs headless.",
    envvar="APP_RUN_MODE",
)
@click.option(
    "--camera",
    type=click.Choice(["webcam", "ip_rtsp", "ip_http"], case_sensitive=False),
    default=None,
    help="Override camera type.",
    envvar="CAMERA_TYPE",
)
@click.option(
    "--backend",
    type=click.Choice(["pytorch", "onnx", "openvino"], case_sensitive=False),
    default=None,
    help="Override inference backend.",
    envvar="DETECTION_BACKEND",
)
@click.option(
    "--env-file",
    default=".env",
    show_default=True,
    help="Path to .env configuration file.",
    type=click.Path(),
)
@click.pass_context
def cli(
    ctx: click.Context,
    mode: str | None,
    camera: str | None,
    backend: str | None,
    env_file: str,
) -> None:
    """🚁 Drone Detector — Real-time detection with YOLO11 + WhatsApp alerts."""
    if ctx.invoked_subcommand is None:
        ctx.ensure_object(dict)
        ctx.obj["mode"] = mode
        ctx.obj["camera"] = camera
        ctx.obj["backend"] = backend
        ctx.obj["env_file"] = env_file
        ctx.invoke(run_command)


@cli.command("run")
@click.pass_context
def run_command(ctx: click.Context) -> None:
    """Start the drone detection pipeline."""
    import os

    obj = ctx.obj or {}
    env_file = obj.get("env_file", ".env")

    # Apply CLI overrides to os.environ BEFORE load_settings
    # (load_settings calls load_dotenv with override=False, so env-vars win)
    _set_env_overrides(obj)

    from drone_detector.config.settings import load_settings
    from drone_detector.core.factory import build_pipeline
    from drone_detector.utils.logging import setup_logging

    settings = load_settings(env_file=env_file)

    # Apply CLI overrides
    if obj.get("mode"):
        from drone_detector.core.domain import RunMode

        object.__setattr__(settings, "run_mode", RunMode(obj["mode"]))

    # Setup logging
    setup_logging(
        level=settings.logging.level,
        json_format=settings.logging.json_format,
        log_file=settings.logging.file_path,
        max_file_mb=settings.logging.max_file_mb,
        backup_count=settings.logging.backup_count,
    )

    import structlog

    log = structlog.get_logger(__name__)

    _print_startup_banner(settings)

    try:
        pipeline = build_pipeline(settings)
        log.info("Starting drone detection", pid=os.getpid())
        pipeline.run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(0)
    except Exception as exc:
        console.print(f"\n[red]Fatal error: {exc}[/red]")
        log.exception("Fatal pipeline error", error=str(exc))
        sys.exit(1)


@cli.command("health")
@click.option(
    "--api-url",
    envvar="WHATSAPP_EVOLUTION_API_URL",
    help="Evolution API URL to check.",
)
def health_command(api_url: str | None) -> None:
    """Check system health: API connectivity and configuration."""
    import asyncio

    from drone_detector.config.settings import load_settings

    settings = load_settings(env_file=".env")

    table = Table(title="Drone Detector Health Check")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    # Configuration check
    table.add_row("Configuration", "[green]OK[/green]", "Settings loaded successfully")

    # WhatsApp check
    if settings.whatsapp.enabled:
        try:
            from drone_detector.notifications.whatsapp_notifier import (
                WhatsAppNotifier,
            )

            notifier = WhatsAppNotifier(settings.whatsapp, settings.alert)
            ok = asyncio.run(notifier.health_check())
            status = "[green]OK[/green]" if ok else "[red]FAILED[/red]"
            details = settings.whatsapp.evolution_api_url
        except Exception as exc:
            status = "[red]ERROR[/red]"
            details = str(exc)
        table.add_row("WhatsApp (Evolution API)", status, details)
    else:
        table.add_row("WhatsApp", "[yellow]DISABLED[/yellow]", "Set WHATSAPP_ENABLED=true")

    # Camera check
    cam_type = settings.camera.type.value
    cam_source = (
        f"device:{settings.camera.device_index}"
        if settings.camera.type.value == "webcam"
        else settings.camera.rtsp_url or settings.camera.http_url
    )
    table.add_row("Camera Config", "[green]OK[/green]", f"{cam_type}: {cam_source}")

    # Model check
    model_path = settings.models_dir / f"{settings.detection.model_variant}.pt"
    model_status = (
        "[green]CACHED[/green]" if model_path.exists() else "[yellow]WILL DOWNLOAD[/yellow]"
    )
    table.add_row(
        "Detection Model",
        model_status,
        f"{settings.detection.model_variant} ({settings.detection.backend.value})",
    )

    console.print(table)


@cli.command("export-model")
@click.option(
    "--variant",
    default="yolo11s",
    type=click.Choice(["yolo11n", "yolo11s", "yolo11m"]),
    help="YOLO11 variant to export.",
)
@click.option(
    "--format",
    "export_format",
    default="onnx",
    type=click.Choice(["onnx", "openvino"]),
    help="Export format.",
)
def export_model_command(variant: str, export_format: str) -> None:
    """Download and export YOLO11 model to ONNX or OpenVINO format."""

    from drone_detector.config.settings import load_settings

    settings = load_settings(env_file=".env")

    console.print(f"[cyan]Exporting {variant} to {export_format}...[/cyan]")

    try:
        from ultralytics import YOLO

        model_path = settings.models_dir / f"{variant}.pt"
        yolo = YOLO(str(model_path))

        exported = yolo.export(format=export_format, imgsz=settings.detection.input_size)
        console.print(f"[green]Export complete:[/green] {exported}")
    except Exception as exc:
        console.print(f"[red]Export failed: {exc}[/red]")
        sys.exit(1)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _set_env_overrides(obj: dict) -> None:
    """Apply CLI overrides to environment before settings load."""
    import os

    if obj.get("camera"):
        os.environ["CAMERA_TYPE"] = obj["camera"]
    if obj.get("backend"):
        os.environ["DETECTION_BACKEND"] = obj["backend"]


def _print_startup_banner(settings: object) -> None:
    """Print a startup summary to the console."""
    from drone_detector.config.settings import AppSettings

    assert isinstance(settings, AppSettings)

    console.print(
        "\n[bold cyan]🚁 DRONE DETECTOR[/bold cyan] — Starting up\n"
        f"  Mode:     [bold]{settings.run_mode.value}[/bold]\n"
        f"  Camera:   [bold]{settings.camera.type.value}[/bold] "
        f"({settings.camera.name})\n"
        f"  Model:    [bold]{settings.detection.model_variant}[/bold] "
        f"({settings.detection.backend.value})\n"
        f"  Alerts:   [bold]{'WhatsApp' if settings.whatsapp.enabled else 'Disabled'}[/bold]"
        f"{' → ' + settings.whatsapp.group_jid if settings.whatsapp.enabled else ''}\n"
        f"  Cooldown: [bold]{settings.alert.cooldown_seconds}s[/bold]\n"
    )


if __name__ == "__main__":
    cli()
