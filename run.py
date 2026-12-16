"""CLI entrypoint for the AI-Based PPE Compliance Detector and Monitoring System."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.database import Database
from src.detector import PPEDetector
from src.video_processor import VideoProcessor
from src.web.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Based PPE Compliance Detector and Monitoring System"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (defaults to configs/config.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    web_p = sub.add_parser("web", help="Start the Flask web dashboard")
    web_p.add_argument("--host", type=str, default=None)
    web_p.add_argument("--port", type=int, default=None)
    web_p.add_argument("--debug", action="store_true")

    proc_p = sub.add_parser("process", help="Process an image or video file via CLI")
    proc_p.add_argument("source", type=str, help="Path to image or video file")
    proc_p.add_argument("--camera-id", type=str, default="CAM-01")
    proc_p.add_argument("--zone", type=str, default="Main Workshop")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command in (None, "web"):
        app_cfg = cfg.get("app", {})
        host = getattr(args, "host", None) or app_cfg.get("host", "0.0.0.0")
        port = getattr(args, "port", None) or int(app_cfg.get("port", 5000))
        debug = getattr(args, "debug", False) or bool(app_cfg.get("debug", False))
        app = create_app(config_override=cfg)
        app.run(host=host, port=port, debug=debug, threaded=True)
    elif args.command == "process":
        m_cfg = cfg.get("model", {})
        detector = PPEDetector(
            weights_path=m_cfg.get("weights_path", "weights/ppe_yolov8n.pt"),
            fallback_weights=m_cfg.get("fallback_weights", "yolov8n.pt"),
            confidence_threshold=float(m_cfg.get("confidence_threshold", 0.35)),
            iou_threshold=float(m_cfg.get("iou_threshold", 0.45)),
            device=m_cfg.get("device", "auto"),
            imgsz=int(m_cfg.get("imgsz", 640)),
        )
        db = Database(cfg["storage"]["database_path"])
        processor = VideoProcessor(detector, db, cfg)
        src = Path(args.source)
        if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            summary = processor.process_image(src, camera_id=args.camera_id, zone=args.zone)
        else:
            summary = processor.process_video(src, camera_id=args.camera_id, zone=args.zone)
        print(
            f"Processed {summary.source_name}: frames={summary.total_frames}, "
            f"workers={summary.total_workers_detected}, compliant={summary.compliant_detections}, "
            f"violations={summary.violation_events}, fps={summary.avg_fps}"
        )


if __name__ == "__main__":
    main()
