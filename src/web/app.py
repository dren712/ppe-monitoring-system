"""Flask web dashboard and API for AI-Based PPE Compliance Detector and Monitoring System."""

from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Any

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
from src.database import Database
from src.detector import PPEDetector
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
        return render_template(
            "history.html",
            violations=violations,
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
