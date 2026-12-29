"""Tests for face detection attendance and hardware device connection routes."""

import io
import cv2
import numpy as np

from src.detector import Detection
from src.web.app import create_app


class _CompliantDetector:
    model_mode = "fake-compliant"
    has_ppe_classes = True

    def detect(self, frame):
        return [
            Detection("person", 0.95, (40, 30, 180, 320)),
            Detection("helmet", 0.91, (65, 25, 155, 85)),
            Detection("vest", 0.90, (55, 130, 165, 250)),
        ]


def _make_cfg(tmp_path):
    return {
        "app": {"name": "PPE Attendance & Hardware Test", "secret_key": "test"},
        "compliance": {
            "required_ppe": ["helmet", "vest"],
            "confirmation_frames": 1,
            "cooldown_seconds": 0.0,
        },
        "tracker": {"iou_threshold": 0.3, "max_disappeared_frames": 10},
        "camera": {"default_id": "CAM-GATE", "default_zone": "Main Gate", "frame_skip": 1},
        "storage": {
            "database_path": str(tmp_path / "test.db"),
            "evidence_dir": str(tmp_path / "evidence"),
            "processed_dir": str(tmp_path / "processed"),
            "reports_dir": str(tmp_path / "reports"),
            "uploads_dir": str(tmp_path / "uploads"),
        },
    }


def test_face_attendance_registration_and_checkin(tmp_path):
    app = create_app(config_override=_make_cfg(tmp_path), detector_override=_CompliantDetector())
    client = app.test_client()

    assert client.get("/attendance").status_code == 200

    # Create a distinctive synthetic portrait image
    img = np.zeros((360, 240, 3), dtype=np.uint8)
    cv2.rectangle(img, (70, 50), (170, 180), (200, 180, 160), -1)
    cv2.circle(img, (100, 100), 8, (40, 40, 40), -1)
    cv2.circle(img, (140, 100), 8, (40, 40, 40), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    reg_resp = client.post(
        "/attendance/register",
        data={
            "worker_code": "EMP-777",
            "name": "Rohan Kulkarni",
            "department": "Assembly",
            "photo": (io.BytesIO(buf.tobytes()), "rohan.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert reg_resp.status_code == 200
    assert b"EMP-777" in reg_resp.data
    assert b"Rohan Kulkarni" in reg_resp.data

    # Check-in with the same image should match EMP-777 and mark COMPLIANT
    chk_resp = client.post(
        "/attendance/checkin",
        data={
            "photo": (io.BytesIO(buf.tobytes()), "checkin.jpg"),
            "camera_id": "CAM-GATE",
        },
        headers={"Accept": "application/json"},
        content_type="multipart/form-data",
    )
    assert chk_resp.status_code == 200
    payload = chk_resp.get_json()
    assert payload["ppe_status"] == "COMPLIANT"
    assert len(payload["checked_in"]) >= 1
    assert payload["checked_in"][0]["worker_code"] == "EMP-777"


def test_hardware_connection_and_triggers(tmp_path):
    app = create_app(config_override=_make_cfg(tmp_path), detector_override=_CompliantDetector())
    client = app.test_client()

    assert client.get("/hardware").status_code == 200

    add_resp = client.post(
        "/hardware",
        data={
            "name": "Gate Relay 1",
            "device_type": "ESP32 / Arduino Relay",
            "endpoint": "serial://COM3",
            "camera_id": "CAM-GATE",
            "zone": "Main Gate",
            "trigger_on_violation": "1",
            "trigger_on_compliant": "1",
        },
        follow_redirects=True,
    )
    assert add_resp.status_code == 200
    assert b"Gate Relay 1" in add_resp.data

    ping_resp = client.post("/api/hardware/1/ping")
    assert ping_resp.status_code == 200
    assert ping_resp.get_json()["status"] == "Configured"

    trig_resp = client.post("/api/hardware/1/trigger", json={"action": "OPEN_GATE"})
    assert trig_resp.status_code == 200
    assert "Simulated (OPEN_GATE)" in trig_resp.get_json()["response_status"]

    del_resp = client.delete("/api/hardware/1")
    assert del_resp.status_code == 200
