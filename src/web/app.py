"""Flask web dashboard and API for AI-Based PPE Compliance Detector and Monitoring System."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from src.config import load_config
from src.compliance import ComplianceAnalyzer
from src.database import Database
from src.detector import PPEDetector, draw_detections
from src.face_attendance import FaceAttendanceEngine, draw_face_boxes, resize_max_dim
from src.hardware import HardwareManager
from src.reports import ReportGenerator
from src.video_processor import VideoProcessor


ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def create_app(
    config_path: str | Path | None = None,
    config_override: dict[str, Any] | None = None,
    detector_override: Any = None,
) -> Flask:
    """Application factory for the PPE Monitoring Flask dashboard."""
    cfg = config_override if config_override is not None else load_config(config_path)
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.secret_key = cfg.get("app", {}).get("secret_key", "ppe-dev-secret")

    storage = cfg.get("storage", {})
    db = Database(storage.get("database_path", "outputs/ppe_monitoring.db"))
    reports = ReportGenerator(db, storage.get("reports_dir", "outputs/reports"))
    face_engine = FaceAttendanceEngine()
    hardware_mgr = HardwareManager(db)

    # Seed sample demo records when running in ephemeral Vercel demo environment
    if os.environ.get("VERCEL") and db.get_summary_stats()["total_workers_detected"] == 0:
        _seed_demo_data(db, storage.get("evidence_dir", "/tmp/ppe_outputs/evidence"))

    # Lazy-load detector on first inference if not overridden, so web UI starts fast
    state: dict[str, Any] = {
        "detector": detector_override,
        "processor": None,
        "last_result": None,
    }

    def get_processor() -> VideoProcessor:
        if state["processor"] is None:
            if state["detector"] is None:
                m_cfg = cfg.get("model", {})
                state["detector"] = PPEDetector(
                    weights_path=m_cfg.get("weights_path", "weights/ppe_yolov8n.pt"),
                    fallback_weights=m_cfg.get("fallback_weights", "yolov8n.pt"),
                    confidence_threshold=float(m_cfg.get("confidence_threshold", 0.35)),
                    iou_threshold=float(m_cfg.get("iou_threshold", 0.45)),
                    device=m_cfg.get("device", "auto"),
                    imgsz=int(m_cfg.get("imgsz", 640)),
                )
            state["processor"] = VideoProcessor(state["detector"], db, cfg)
        return state["processor"]

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        auth_cfg = cfg.get("app", {}).get("auth", {})
        return {
            "app_title": cfg.get("app", {}).get(
                "name", "AI-Based PPE Compliance Detector"
            ),
            "required_ppe": cfg.get("compliance", {}).get(
                "required_ppe", ["helmet", "vest"]
            ),
            "auth_enabled": bool(auth_cfg.get("enabled", False)),
            "logged_in_user": session.get("user"),
        }

    @app.before_request
    def enforce_auth() -> Any:
        auth_cfg = cfg.get("app", {}).get("auth", {})
        if not auth_cfg.get("enabled", False):
            return None
        if request.endpoint in {"login", "static"}:
            return None
        if session.get("user"):
            return None
        if request.path.startswith("/api/"):
            return jsonify({"error": "Authentication required"}), 401
        return redirect(url_for("login", next=request.path))

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        auth_cfg = cfg.get("app", {}).get("auth", {})
        if request.method == "GET":
            return render_template("login.html", active_page="login")
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if username == auth_cfg.get("username", "admin") and password == auth_cfg.get(
            "password", "changeme"
        ):
            session["user"] = username
            next_url = request.args.get("next") or url_for("index")
            return redirect(next_url)
        return (
            render_template(
                "login.html",
                active_page="login",
                error="Invalid username or password.",
            ),
            401,
        )

    @app.get("/logout")
    def logout() -> Any:
        session.pop("user", None)
        return redirect(url_for("login"))

    # --- Pages ---

    @app.get("/")
    def index() -> str:
        stats = reports.get_analytics()
        return render_template("index.html", stats=stats, active_page="home")

    @app.route("/upload", methods=["GET", "POST"])
    def upload() -> Any:
        if request.method == "GET":
            return render_template("upload.html", active_page="upload")

        file = request.files.get("media")
        if not file or not file.filename:
            return render_template(
                "upload.html",
                active_page="upload",
                error="Please select an image or video file to analyze.",
            ), 400

        filename = secure_filename(file.filename)
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS and ext not in ALLOWED_VIDEO_EXTS:
            return render_template(
                "upload.html",
                active_page="upload",
                error=f"Unsupported file type '{ext}'. Upload JPG/PNG or MP4/AVI/MOV.",
            ), 400

        uploads_dir = Path(storage.get("uploads_dir", "outputs/uploads"))
        uploads_dir.mkdir(parents=True, exist_ok=True)
        unique_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{filename}"
        saved_path = uploads_dir / unique_name
        file.save(saved_path)

        camera_id = request.form.get("camera_id") or cfg.get("camera", {}).get("default_id", "CAM-01")
        zone = request.form.get("zone") or cfg.get("camera", {}).get("default_zone", "Main Workshop")

        processor = get_processor()
        try:
            if ext in ALLOWED_IMAGE_EXTS:
                summary = processor.process_image(saved_path, camera_id=camera_id, zone=zone)
            else:
                summary = processor.process_video(saved_path, camera_id=camera_id, zone=zone)
        except RuntimeError as exc:
            return render_template("upload.html", active_page="upload", error=str(exc)), 400

        state["last_result"] = summary
        return redirect(url_for("results"))

    @app.get("/results")
    def results() -> str:
        sessions = db.get_sessions(limit=10)
        return render_template(
            "results.html",
            result=state["last_result"],
            sessions=sessions,
            active_page="results",
        )

    @app.get("/history")
    def history() -> str:
        v_type = request.args.get("type", "").strip()
        status = request.args.get("status", "").strip()
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()

        violations = db.get_violations(
            limit=200,
            violation_type=v_type or None,
            status=status or None,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        compliant_logs = [
            row
            for row in db.get_attendance_logs(limit=50)
            if row.get("ppe_status") == "COMPLIANT"
        ]
        return render_template(
            "history.html",
            violations=violations,
            compliant_logs=compliant_logs,
            filters={
                "type": v_type,
                "status": status,
                "date_from": date_from,
                "date_to": date_to,
            },
            active_page="history",
        )

    @app.get("/reports")
    def reports_page() -> str:
        stats = reports.get_analytics()
        return render_template("reports.html", stats=stats, active_page="reports")

    @app.get("/about")
    def about() -> str:
        return render_template("about.html", active_page="about")

    @app.get("/contact")
    def contact() -> str:
        return render_template("contact.html", active_page="contact")

    @app.route("/settings", methods=["GET", "POST"])
    def settings() -> Any:
        all_ppe = ["helmet", "vest", "goggles", "gloves", "mask"]
        cfg.setdefault("model", {}).setdefault("confidence_threshold", 0.35)
        cfg.setdefault("compliance", {}).setdefault("required_ppe", ["helmet", "vest"])
        cfg["compliance"].setdefault("confirmation_frames", 3)
        cfg["compliance"].setdefault("cooldown_seconds", 15.0)
        saved_msg = None
        if request.method == "POST":
            selected_ppe = request.form.getlist("required_ppe") or ["helmet"]
            conf = max(0.1, min(0.95, float(request.form.get("confidence_threshold", 0.35))))
            confirm_frames = max(1, min(30, int(request.form.get("confirmation_frames", 3))))
            cooldown = max(0.0, min(300.0, float(request.form.get("cooldown_seconds", 15.0))))

            cfg.setdefault("compliance", {})["required_ppe"] = selected_ppe
            cfg["compliance"]["confirmation_frames"] = confirm_frames
            cfg["compliance"]["cooldown_seconds"] = cooldown
            cfg.setdefault("model", {})["confidence_threshold"] = conf

            # Reset processor so updated rules take effect on next run
            if state["detector"] is not None:
                state["detector"].confidence_threshold = conf
            state["processor"] = None
            saved_msg = "Safety rules and detection thresholds updated."

        return render_template(
            "settings.html",
            active_page="settings",
            all_ppe=all_ppe,
            cfg=cfg,
            saved_msg=saved_msg,
        )

    # --- Live Stream & File Serving ---

    @app.get("/video_feed")
    def video_feed() -> Response:
        src_param = request.args.get("source", "0").strip()
        if src_param.isdigit():
            source: int | str = int(src_param)
        elif src_param.startswith(("rtsp://", "http://", "https://")):
            source = src_param
        else:
            abort(400, description="Source must be a camera index or rtsp/http URL.")
        camera_id = request.args.get("camera_id") or None
        zone = request.args.get("zone") or None
        processor = get_processor()
        return Response(
            processor.stream_camera(source=source, camera_id=camera_id, zone=zone),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/outputs/evidence/<path:filename>")
    def serve_evidence(filename: str) -> Any:
        ev_dir = Path(storage.get("evidence_dir", "outputs/evidence")).resolve()
        return send_from_directory(ev_dir, filename)

    @app.get("/outputs/processed/<path:filename>")
    def serve_processed(filename: str) -> Any:
        proc_dir = Path(storage.get("processed_dir", "outputs/processed")).resolve()
        return send_from_directory(proc_dir, filename)

    # --- Exports & API ---

    @app.get("/reports/export/csv")
    def export_csv() -> Any:
        out_path = reports.export_csv(
            violation_type=request.args.get("type"),
            date_from=request.args.get("date_from"),
            date_to=request.args.get("date_to"),
        )
        return send_file(out_path, as_attachment=True)

    @app.get("/reports/export/excel")
    def export_excel() -> Any:
        out_path = reports.export_excel(
            violation_type=request.args.get("type"),
            date_from=request.args.get("date_from"),
            date_to=request.args.get("date_to"),
        )
        return send_file(out_path, as_attachment=True)

    @app.get("/reports/export/pdf")
    def export_pdf() -> Any:
        out_path = reports.export_pdf(
            violation_type=request.args.get("type"),
            date_from=request.args.get("date_from"),
            date_to=request.args.get("date_to"),
        )
        return send_file(out_path, as_attachment=True)

    @app.get("/api/stats")
    def api_stats() -> Response:
        return jsonify(reports.get_analytics())

    @app.get("/api/violations")
    def api_violations() -> Response:
        rows = db.get_violations(
            limit=int(request.args.get("limit", 100)),
            violation_type=request.args.get("type") or None,
            status=request.args.get("status") or None,
        )
        return jsonify({"violations": rows})

    @app.post("/api/violations/<int:violation_id>/status")
    def api_update_status(violation_id: int) -> Any:
        data = request.get_json(silent=True) or request.form
        new_status = str(data.get("status", "Reviewed"))
        if new_status not in {"Unreviewed", "Reviewed", "Resolved"}:
            return jsonify({"error": "Invalid status"}), 400
        if not db.update_violation_status(violation_id, new_status):
            abort(404)
        return jsonify({"id": violation_id, "status": new_status})

    @app.delete("/api/violations/<int:violation_id>")
    def api_delete_violation(violation_id: int) -> Any:
        if not db.delete_violation(violation_id):
            abort(404)
        return jsonify({"deleted": violation_id})

    # --- Face Detection & Worker Attendance ---

    def _decode_bgr_input(file: Any, snapshot_b64: str) -> np.ndarray | None:
        if file and getattr(file, "filename", ""):
            rgb = np.array(Image.open(file.stream).convert("RGB"))
        elif snapshot_b64.startswith("data:image"):
            _, b64_data = snapshot_b64.split(",", 1)
            raw_bytes = base64.b64decode(b64_data)
            rgb = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
        else:
            return None
        bgr = rgb[:, :, ::-1].copy()
        return resize_max_dim(bgr, max_dim=960)

    @app.get("/attendance")
    def attendance_page() -> str:
        workers = db.get_registered_workers()
        date_filter = request.args.get("date", "").strip()
        dept_filter = request.args.get("department", "").strip()
        logs = db.get_attendance_logs(
            limit=100,
            date_filter=date_filter or None,
            department=dept_filter or None,
        )
        notice = state.pop("attendance_notice", None)
        return render_template(
            "attendance.html",
            active_page="attendance",
            workers=workers,
            logs=logs,
            filters={"date": date_filter, "department": dept_filter},
            notice=notice,
        )

    @app.post("/attendance/register")
    def register_worker_route() -> Any:
        worker_code = request.form.get("worker_code", "").strip().upper()
        name = request.form.get("name", "").strip()
        department = request.form.get("department", "Operations").strip() or "Operations"
        file = request.files.get("photo")
        snapshot_b64 = request.form.get("snapshot_data", "").strip()

        bgr = _decode_bgr_input(file, snapshot_b64)
        if not worker_code or not name or bgr is None:
            state["attendance_notice"] = {
                "kind": "danger",
                "message": "Please provide worker code, full name, and a face photo or webcam capture.",
            }
            return redirect(url_for("attendance_page"))

        ev_dir = Path(storage.get("evidence_dir", "outputs/evidence"))
        ev_dir.mkdir(parents=True, exist_ok=True)
        fname = f"worker_{secure_filename(worker_code)}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
        save_path = ev_dir / fname
        Image.fromarray(bgr[:, :, ::-1].astype(np.uint8), mode="RGB").save(
            save_path, format="JPEG", quality=90
        )

        boxes = face_engine.detect_faces(bgr)
        sig_json = None
        if boxes:
            sig = face_engine.extract_signature(bgr, boxes[0])
            sig_json = face_engine.signature_to_json(sig)

        db.register_worker(
            worker_code=worker_code,
            name=name,
            department=department,
            photo_filename=fname,
            face_signature=sig_json,
        )
        state["attendance_notice"] = {
            "kind": "success",
            "message": f"Registered {name} ({worker_code}) — Face signature enrolled.",
            "snapshot": fname,
        }
        if request.accept_mimetypes.best == "application/json" or snapshot_b64:
            return jsonify({"registered": worker_code, "name": name, "photo": fname})
        return redirect(url_for("attendance_page"))

    @app.post("/attendance/checkin")
    def attendance_checkin() -> Any:
        file = request.files.get("photo")
        snapshot_b64 = request.form.get("snapshot_data", "").strip()
        camera_id = request.form.get("camera_id", "CAM-GATE").strip() or "CAM-GATE"
        zone = request.form.get("zone", "Main Gate").strip() or "Main Gate"

        bgr = _decode_bgr_input(file, snapshot_b64)
        if bgr is None:
            state["attendance_notice"] = {
                "kind": "danger",
                "message": "Please upload a photo or capture from webcam to check in.",
            }
            return redirect(url_for("attendance_page"))

        workers = db.get_registered_workers()
        matches = face_engine.identify_in_frame(bgr, workers)

        # Run PPE compliance check on the same check-in frame
        processor = get_processor()
        detections = processor.detector.detect(bgr)
        required_ppe = cfg.get("compliance", {}).get("required_ppe", ["helmet", "vest"])
        analyzer = ComplianceAnalyzer(required_ppe=required_ppe)
        worker_results = analyzer.analyze(detections)

        if worker_results:
            ppe_status = (
                "COMPLIANT"
                if all(w.is_compliant for w in worker_results)
                else "VIOLATION"
            )
        else:
            detected_labels = {d.label for d in detections}
            ppe_status = (
                "COMPLIANT"
                if all(req in detected_labels for req in required_ppe)
                else "VIOLATION"
            )

        annotated = draw_detections(bgr, worker_results, detections)
        annotated = draw_face_boxes(annotated, matches)

        ev_dir = Path(storage.get("evidence_dir", "outputs/evidence"))
        ev_dir.mkdir(parents=True, exist_ok=True)
        snap_name = f"att_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        Image.fromarray(annotated[:, :, ::-1].astype(np.uint8), mode="RGB").save(
            ev_dir / snap_name, format="JPEG", quality=90
        )

        logged_entries = []
        for m in matches:
            row_id, _ = db.log_attendance(
                worker_code=m.worker_code,
                worker_name=m.worker_name,
                department=m.department,
                camera_id=camera_id,
                zone=zone,
                confidence=m.confidence,
                ppe_status=ppe_status,
                snapshot_image=snap_name,
                dedupe_same_day=False,
            )
            logged_entries.append(
                {
                    "id": row_id,
                    "worker_code": m.worker_code,
                    "worker_name": m.worker_name,
                    "ppe_status": ppe_status,
                    "confidence": m.confidence,
                }
            )

        hw_actions: list[dict[str, Any]] = []
        if ppe_status == "VIOLATION":
            hw_actions = hardware_mgr.dispatch_event(
                "violation", camera_id, {"snapshot": snap_name}
            )
        elif any(m.is_known for m in matches):
            hw_actions = hardware_mgr.dispatch_event(
                "compliant", camera_id, {"worker": matches[0].worker_code}
            )

        primary = logged_entries[0] if logged_entries else None
        if primary:
            conf_pct = round(primary["confidence"] * 100, 1)
            hw_note = f" • Triggered {len(hw_actions)} hardware device(s)" if hw_actions else ""
            state["attendance_notice"] = {
                "kind": "success" if ppe_status == "COMPLIANT" else "danger",
                "message": (
                    f"Check-in: {primary['worker_name']} ({primary['worker_code']}, "
                    f"{conf_pct}% match) • PPE: {ppe_status}{hw_note}"
                ),
                "snapshot": snap_name,
            }

        if request.accept_mimetypes.best == "application/json" or snapshot_b64:
            return jsonify(
                {
                    "checked_in": logged_entries,
                    "ppe_status": ppe_status,
                    "snapshot": snap_name,
                    "hardware_triggered": len(hw_actions),
                }
            )
        return redirect(url_for("attendance_page"))

    @app.delete("/api/workers/<int:worker_id>")
    def api_delete_worker(worker_id: int) -> Any:
        if not db.delete_registered_worker(worker_id):
            abort(404)
        return jsonify({"deleted": worker_id})

    # --- Hardware Side Connection ---

    @app.route("/hardware", methods=["GET", "POST"])
    def hardware_page() -> Any:
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            device_type = request.form.get("device_type", "IP Camera (RTSP)").strip()
            endpoint = request.form.get("endpoint", "").strip()
            camera_id = request.form.get("camera_id", "CAM-01").strip() or "CAM-01"
            zone = request.form.get("zone", "Main Workshop").strip() or "Main Workshop"
            trig_viol = bool(request.form.get("trigger_on_violation"))
            trig_comp = bool(request.form.get("trigger_on_compliant"))

            if name and endpoint:
                db.add_hardware_device(
                    name=name,
                    device_type=device_type,
                    endpoint=endpoint,
                    camera_id=camera_id,
                    zone=zone,
                    trigger_on_violation=trig_viol,
                    trigger_on_compliant=trig_comp,
                )
            return redirect(url_for("hardware_page"))

        devices = db.get_hardware_devices()
        events = db.get_hardware_events(limit=30)
        return render_template(
            "hardware.html",
            active_page="hardware",
            devices=devices,
            events=events,
        )

    @app.post("/api/hardware/<int:device_id>/ping")
    def api_ping_hardware(device_id: int) -> Any:
        devices = [d for d in db.get_hardware_devices() if d["id"] == device_id]
        if not devices:
            abort(404)
        result = hardware_mgr.ping_device(devices[0])
        return jsonify(result)

    @app.post("/api/hardware/<int:device_id>/trigger")
    def api_trigger_hardware(device_id: int) -> Any:
        devices = [d for d in db.get_hardware_devices() if d["id"] == device_id]
        if not devices:
            abort(404)
        data = request.get_json(silent=True) or {}
        action = str(data.get("action", "ALERT_BUZZER"))
        result = hardware_mgr.trigger_device(devices[0], action, {"manual": True})
        return jsonify(result)

    @app.delete("/api/hardware/<int:device_id>")
    def api_delete_hardware(device_id: int) -> Any:
        if not db.delete_hardware_device(device_id):
            abort(404)
        return jsonify({"deleted": device_id})

    return app


def _seed_demo_data(db: Database, evidence_dir: str | Path) -> None:
    """Populate realistic sample records and evidence frames for cloud demo preview."""
    from PIL import Image, ImageDraw

    ev_path = Path(evidence_dir)
    ev_path.mkdir(parents=True, exist_ok=True)
    now = datetime.now()

    samples = [
        ("NO-Helmet", 0.91, "CAM-01", "Assembly Bay", "Worker-3", "demo_ev_1.jpg", 0),
        ("NO-Vest", 0.87, "CAM-02", "Loading Dock", "Worker-7", "demo_ev_2.jpg", 0),
        ("NO-Helmet", 0.89, "CAM-01", "Assembly Bay", "Worker-2", "demo_ev_3.jpg", 1),
        ("NO-Goggles", 0.82, "CAM-03", "Welding Zone", "Worker-5", "demo_ev_4.jpg", 2),
    ]
    for v_type, conf, cam, zone, wid, fname, days_ago in samples:
        img = Image.new("RGB", (640, 360), (24, 34, 52))
        draw = ImageDraw.Draw(img)
        draw.rectangle([210, 40, 430, 330], outline=(220, 38, 38), width=4)
        draw.rectangle([210, 18, 430, 40], fill=(220, 38, 38))
        draw.text((216, 23), f"{wid}: {v_type} ({int(conf * 100)}%)", fill=(255, 255, 255))
        draw.text((24, 24), f"{cam} | {zone}", fill=(245, 158, 11))
        img.save(ev_path / fname, format="JPEG")

        db.log_violation(
            violation_type=v_type,
            confidence=conf,
            camera_id=cam,
            zone=zone,
            worker_id=wid,
            evidence_image=fname,
            source_name="cctv_shift_sample.mp4",
            timestamp=now - timedelta(days=days_ago, hours=days_ago + 1),
        )

    db.log_session(
        source_name="cctv_shift_sample.mp4",
        source_type="video",
        camera_id="CAM-01",
        total_frames=450,
        total_workers_detected=25,
        compliant_detections=21,
        violation_events=4,
        avg_fps=28.4,
    )

    # Seed sample registered workers, attendance logs, and hardware devices for demo
    db.register_worker("EMP-101", "Aarav Sharma", "Assembly Bay")
    db.register_worker("EMP-102", "Priya Deshmukh", "Welding Zone")
    db.log_attendance("EMP-101", "Aarav Sharma", "Assembly Bay", "CAM-GATE", "Main Gate", 0.94, "COMPLIANT")
    db.log_attendance("EMP-102", "Priya Deshmukh", "Welding Zone", "CAM-GATE", "Main Gate", 0.91, "VIOLATION")

    dev1 = db.add_hardware_device(
        "Main Gate IP Camera", "IP Camera (RTSP)", "rtsp://192.168.1.50:554/stream1", "CAM-01", "Main Gate", True, False
    )
    dev2 = db.add_hardware_device(
        "ESP32 Buzzer & Gate Relay", "ESP32 / Arduino Relay", "http://192.168.1.120/trigger", "CAM-GATE", "Main Gate", True, True
    )
    db.log_hardware_event(dev1, "Main Gate IP Camera", "PING", "rtsp://192.168.1.50:554/stream1", "Simulated (Demo)")
    db.log_hardware_event(dev2, "ESP32 Buzzer & Gate Relay", "OPEN_GATE", '{"worker":"EMP-101"}', "Simulated (Demo)")
