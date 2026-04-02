"""Camera source adapters."""

from drone_detector.camera.ip_camera import IpRtspCamera
from drone_detector.camera.webcam import WebcamSource

__all__ = ["IpRtspCamera", "WebcamSource"]
