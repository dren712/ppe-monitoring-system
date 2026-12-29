"""Hardware device controller for CCTV/IP cameras, ESP32/Arduino relays, buzzers, and gates."""

from __future__ import annotations

import json
import socket
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from src.database import Database

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


class HardwareManager:
    """Manages connectivity checks and webhook/relay triggers for physical hardware."""

    def __init__(self, db: Database, timeout_seconds: float = 2.5) -> None:
        self.db = db
        self.timeout_seconds = timeout_seconds

    def ping_device(self, device: dict[str, Any]) -> dict[str, Any]:
        """Check connectivity of a camera, webhook controller, or serial/edge endpoint."""
        endpoint = str(device.get("endpoint", "")).strip()
        device_id = int(device["id"])
        device_name = str(device["name"])

        status = "Offline"
        detail = ""

        if endpoint.startswith(("http://", "https://")):
            try:
                req = Request(endpoint, method="GET")
                with urlopen(req, timeout=self.timeout_seconds) as resp:
                    status = "Online"
                    detail = f"HTTP {resp.status}"
            except URLError as exc:
                status = "Offline"
                detail = str(exc.reason)
            except Exception as exc:
                status = "Offline"
                detail = str(exc)
        elif endpoint.startswith("rtsp://"):
            parsed = urlparse(endpoint)
            host = parsed.hostname or ""
            port = parsed.port or 554
            try:
                with socket.create_connection((host, port), timeout=self.timeout_seconds):
                    status = "Online"
                    detail = f"RTSP reachable ({host}:{port})"
            except OSError as exc:
                status = "Offline"
                detail = str(exc)
        elif endpoint.isdigit():
            if cv2 is None:
                status = "Simulated"
                detail = "Camera index configured (local OpenCV required for capture)"
            else:
                cap = cv2.VideoCapture(int(endpoint))
                if cap.isOpened():
                    status = "Online"
                    detail = f"Local camera #{endpoint} ready"
                    cap.release()
                else:
                    status = "Offline"
                    detail = f"Local camera #{endpoint} not detected"
        else:
            status = "Configured"
            detail = f"Endpoint '{endpoint}' saved"

        self.db.update_hardware_status(device_id, status)
        self.db.log_hardware_event(
            device_id=device_id,
            device_name=device_name,
            event_type="PING",
            payload=endpoint,
            response_status=f"{status}: {detail}",
        )
        return {"id": device_id, "status": status, "detail": detail}

    def trigger_device(
        self,
        device: dict[str, Any],
        action: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a control command (e.g. ALERT_BUZZER, OPEN_GATE) to a hardware endpoint."""
        endpoint = str(device.get("endpoint", "")).strip()
        device_id = int(device["id"])
        device_name = str(device["name"])

        payload = {
            "action": action,
            "camera_id": device.get("camera_id", "CAM-01"),
            "zone": device.get("zone", "Main Workshop"),
            "details": details or {},
        }
        payload_str = json.dumps(payload)

        if endpoint.startswith(("http://", "https://")):
            try:
                req = Request(
                    endpoint,
                    data=payload_str.encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=self.timeout_seconds) as resp:
                    resp_status = f"HTTP {resp.status}"
                    self.db.update_hardware_status(device_id, "Online")
            except Exception as exc:
                resp_status = f"Failed: {exc}"
                self.db.update_hardware_status(device_id, "Offline")
        else:
            resp_status = f"Simulated ({action})"

        self.db.log_hardware_event(
            device_id=device_id,
            device_name=device_name,
            event_type=action,
            payload=payload_str,
            response_status=resp_status,
        )
        return {
            "device_id": device_id,
            "device_name": device_name,
            "action": action,
            "response_status": resp_status,
        }

    def dispatch_event(
        self,
        event_kind: str,
        camera_id: str,
        details: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Trigger all hardware devices subscribed to 'violation' or 'compliant' events."""
        devices = self.db.get_hardware_devices()
        results: list[dict[str, Any]] = []
        for dev in devices:
            if event_kind == "violation" and dev.get("trigger_on_violation"):
                results.append(self.trigger_device(dev, "ALERT_BUZZER", details))
            elif event_kind == "compliant" and dev.get("trigger_on_compliant"):
                results.append(self.trigger_device(dev, "OPEN_GATE", details))
        return results
