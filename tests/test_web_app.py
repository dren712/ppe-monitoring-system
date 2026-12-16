"""Integration tests for the Flask web dashboard and upload pipeline."""

import io
import cv2
import numpy as np

from src.detector import Detection
from src.web.app import create_app


class _FakeDetector:
    model_mode = "fake-test"
    has_ppe_classes = True

    def detect(self, frame):
        return [
            Detection("person", 0.95, (40, 30, 180, 320)),
            Detection("vest", 0.90, (55, 130, 165, 250)),
            # Missing helmet -> triggers NO-Helmet violation
        ]


def test_web_pages_and_image_upload(tmp_path):
    cfg = {
        "app": {"name": "PPE Test", "secret_key": "test"},
        "compliance": {
            "required_ppe": ["helmet", "vest"],
            "confirmation_frames": 1,
            "cooldown_seconds": 0.0,
        },
        "tracker": {"iou_threshold": 0.3, "max_disappeared_frames": 10},
        "camera": {"default_id": "CAM-TEST", "default_zone": "Test Zone", "frame_skip": 1},
        "storage": {
            "database_path": str(tmp_path / "test.db"),
            "evidence_dir": str(tmp_path / "evidence"),
            "processed_dir": str(tmp_path / "processed"),
            "reports_dir": str(tmp_path / "reports"),
            "uploads_dir": str(tmp_path / "uploads"),
        },
    }

    app = create_app(config_override=cfg, detector_override=_FakeDetector())
    client = app.test_client()

    for route in ("/", "/upload", "/results", "/history", "/reports", "/settings", "/about", "/contact"):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed"

    # Settings update
    s_resp = client.post(
        "/settings",
        data={
            "required_ppe": ["helmet", "vest", "goggles"],
            "confidence_threshold": "0.45",
            "confirmation_frames": "4",
            "cooldown_seconds": "20",
        },
    )
    assert s_resp.status_code == 200
    assert cfg["compliance"]["required_ppe"] == ["helmet", "vest", "goggles"]
    assert cfg["compliance"]["confirmation_frames"] == 4

    # Video feed rejects local file path injection
    bad_feed = client.get("/video_feed?source=/etc/passwd")
    assert bad_feed.status_code == 400

    # Create a dummy JPEG in memory and upload it
    img = np.zeros((360, 240, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    resp = client.post(
        "/upload",
        data={
            "media": (io.BytesIO(buf.tobytes()), "test_worker.jpg"),
            "camera_id": "CAM-TEST",
            "zone": "Test Zone",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"test_worker.jpg" in resp.data

    api_resp = client.get("/api/stats")
    assert api_resp.status_code == 200
    data = api_resp.get_json()
    assert data["total_violations"] == 2
    assert data["by_type"]["NO-Helmet"] == 1
    assert data["by_type"]["NO-Goggles"] == 1

    pdf_resp = client.get("/reports/export/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"


def test_auth_guard_when_enabled(tmp_path):
    cfg = {
        "app": {
            "name": "PPE Auth Test",
            "secret_key": "auth-test",
            "auth": {"enabled": True, "username": "supervisor", "password": "secret"},
        },
        "compliance": {"required_ppe": ["helmet"], "confirmation_frames": 1, "cooldown_seconds": 0.0},
        "tracker": {"iou_threshold": 0.3, "max_disappeared_frames": 10},
        "camera": {"default_id": "CAM-1", "default_zone": "Zone A", "frame_skip": 1},
        "storage": {
            "database_path": str(tmp_path / "auth.db"),
            "evidence_dir": str(tmp_path / "evidence"),
            "processed_dir": str(tmp_path / "processed"),
            "reports_dir": str(tmp_path / "reports"),
            "uploads_dir": str(tmp_path / "uploads"),
        },
    }
    app = create_app(config_override=cfg, detector_override=_FakeDetector())
    client = app.test_client()

    # Unauthenticated request redirects to /login, API returns 401
    assert client.get("/").status_code == 302
    assert client.get("/api/stats").status_code == 401

    # Login succeeds and grants access
    login_resp = client.post(
        "/login",
        data={"username": "supervisor", "password": "secret"},
        follow_redirects=True,
    )
    assert login_resp.status_code == 200
    assert client.get("/api/stats").status_code == 200
