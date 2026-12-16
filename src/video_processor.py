"""Video, image, and live camera stream processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # Slim serverless environment (e.g. Vercel)
    cv2 = None  # type: ignore[assignment]

from src.compliance import ComplianceAnalyzer, WorkerComplianceResult
from src.database import Database
from src.detector import PPEDetector, draw_detections
from src.tracker import ConfirmedViolation, ViolationManager, WorkerTracker


@dataclass
class ProcessingSummary:
    """Summary returned after processing an uploaded image or video."""

    source_name: str
    source_type: str
    total_frames: int
    total_workers_detected: int
    compliant_detections: int
    violation_events: int
    avg_fps: float
    output_filename: str | None
    logged_violations: list[dict[str, Any]]
    worker_snapshot: list[dict[str, Any]]


class VideoProcessor:
    """Coordinates detection, tracking, compliance evaluation, evidence saving, and DB logging."""

    def __init__(
        self,
        detector: PPEDetector,
        db: Database,
        config: dict[str, Any],
    ) -> None:
        self.detector = detector
        self.db = db
        self.config = config

        comp_cfg = config.get("compliance", {})
        self.required_ppe: list[str] = list(comp_cfg.get("required_ppe", ["helmet", "vest"]))
        self.confirmation_frames: int = int(comp_cfg.get("confirmation_frames", 3))
        self.cooldown_seconds: float = float(comp_cfg.get("cooldown_seconds", 15.0))

        trk_cfg = config.get("tracker", {})
        self.tracker_iou: float = float(trk_cfg.get("iou_threshold", 0.30))
        self.max_disappeared: int = int(trk_cfg.get("max_disappeared_frames", 20))

        cam_cfg = config.get("camera", {})
        self.default_camera_id: str = str(cam_cfg.get("default_id", "CAM-01"))
        self.default_zone: str = str(cam_cfg.get("default_zone", "Main Workshop"))
        self.frame_skip: int = max(1, int(cam_cfg.get("frame_skip", 1)))

        storage_cfg = config.get("storage", {})
        self.evidence_dir = Path(storage_cfg.get("evidence_dir", "outputs/evidence"))
        self.processed_dir = Path(storage_cfg.get("processed_dir", "outputs/processed"))
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _read_bgr_image(path: Path) -> np.ndarray | None:
        if cv2 is not None:
            return cv2.imread(str(path))
        try:
            rgb = np.array(Image.open(path).convert("RGB"))
            return rgb[:, :, ::-1].copy()
        except Exception:
            return None

    @staticmethod
    def _write_bgr_image(path: Path, frame: np.ndarray) -> None:
        if cv2 is not None:
            cv2.imwrite(str(path), frame)
        else:
            rgb = frame[:, :, ::-1].astype(np.uint8)
            Image.fromarray(rgb, mode="RGB").save(path, format="JPEG")

    def _save_evidence(self, frame: np.ndarray, worker_id: str, v_type: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_type = v_type.replace(" ", "_")
        filename = f"ev_{ts}_{worker_id}_{safe_type}.jpg"
        out_path = self.evidence_dir / filename
        self._write_bgr_image(out_path, frame)
        return filename

    def _record_confirmed(
        self,
        annotated_frame: np.ndarray,
        confirmed: list[ConfirmedViolation],
        camera_id: str,
        zone: str,
        source_name: str,
    ) -> list[dict[str, Any]]:
        logged: list[dict[str, Any]] = []
        for cv_item in confirmed:
            ev_file = self._save_evidence(
                annotated_frame, cv_item.worker_id, cv_item.violation_type
            )
            row_id = self.db.log_violation(
                violation_type=cv_item.violation_type,
                confidence=cv_item.confidence,
                camera_id=camera_id,
                zone=zone,
                worker_id=cv_item.worker_id,
                evidence_image=ev_file,
                source_name=source_name,
            )
            logged.append(
                {
                    "id": row_id,
                    "worker_id": cv_item.worker_id,
                    "violation_type": cv_item.violation_type,
                    "confidence": round(cv_item.confidence, 3),
                    "evidence_image": ev_file,
                    "camera_id": camera_id,
                    "zone": zone,
                }
            )
        return logged

    def process_image(
        self,
        image_path: str | Path,
        camera_id: str | None = None,
        zone: str | None = None,
    ) -> ProcessingSummary:
        """Analyze a single image, log any violations, and save annotated output."""
        path = Path(image_path)
        frame = self._read_bgr_image(path)
        if frame is None:
            raise ValueError(f"Could not read image: {path}")

        cam_id = camera_id or self.default_camera_id
        zone_name = zone or self.default_zone

        t0 = time.perf_counter()
        detections = self.detector.detect(frame)
        analyzer = ComplianceAnalyzer(required_ppe=self.required_ppe)
        worker_results = analyzer.analyze(detections)
        annotated = draw_detections(frame, worker_results, detections)
        elapsed = max(1e-4, time.perf_counter() - t0)

        # For a single static image, confirm immediately (1 frame)
        v_mgr = ViolationManager(confirmation_frames=1, cooldown_seconds=0.0)
        confirmed = v_mgr.process_frame(worker_results)
        logged = self._record_confirmed(annotated, confirmed, cam_id, zone_name, path.name)

        out_name = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{path.stem}.jpg"
        self._write_bgr_image(self.processed_dir / out_name, annotated)

        compliant_count = sum(1 for w in worker_results if w.is_compliant)
        total_workers = len(worker_results)
        fps = round(1.0 / elapsed, 2)

        self.db.log_session(
            source_name=path.name,
            source_type="image",
            camera_id=cam_id,
            total_frames=1,
            total_workers_detected=total_workers,
            compliant_detections=compliant_count,
            violation_events=len(logged),
            avg_fps=fps,
            output_path=out_name,
        )

        return ProcessingSummary(
            source_name=path.name,
            source_type="image",
            total_frames=1,
            total_workers_detected=total_workers,
            compliant_detections=compliant_count,
            violation_events=len(logged),
            avg_fps=fps,
            output_filename=out_name,
            logged_violations=logged,
            worker_snapshot=self._serialize_workers(worker_results),
        )

    def process_video(
        self,
        video_path: str | Path,
        camera_id: str | None = None,
        zone: str | None = None,
        max_frames: int | None = None,
    ) -> ProcessingSummary:
        """Analyze a video file frame-by-frame with tracking, confirmation, and cooldown."""
        if cv2 is None:
            raise RuntimeError(
                "Video file processing requires OpenCV (local/container deployment). "
                "Please upload an image (.jpg/.png) in this serverless demo."
            )
        path = Path(video_path)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {path}")

        cam_id = camera_id or self.default_camera_id
        zone_name = zone or self.default_zone

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        out_name = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{path.stem}.mp4"
        out_path = self.processed_dir / out_name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in / self.frame_skip, (width, height))

        tracker = WorkerTracker(
            iou_threshold=self.tracker_iou,
            max_disappeared_frames=self.max_disappeared,
        )
        analyzer = ComplianceAnalyzer(required_ppe=self.required_ppe)
        v_mgr = ViolationManager(
            confirmation_frames=self.confirmation_frames,
            cooldown_seconds=self.cooldown_seconds,
        )

        frame_idx = 0
        processed_frames = 0
        total_workers = 0
        compliant_workers = 0
        all_logged: list[dict[str, Any]] = []
        last_snapshot: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if self.frame_skip > 1 and (frame_idx % self.frame_skip != 0):
                    continue
                if max_frames is not None and processed_frames >= max_frames:
                    break

                detections = self.detector.detect(frame)
                person_dets = [d for d in detections if d.label == "person"]
                tracked = tracker.update(person_dets)
                worker_results = analyzer.analyze(detections, tracked_workers=tracked)
                annotated = draw_detections(frame, worker_results, detections)

                confirmed = v_mgr.process_frame(worker_results)
                if confirmed:
                    all_logged.extend(
                        self._record_confirmed(
                            annotated, confirmed, cam_id, zone_name, path.name
                        )
                    )

                total_workers += len(worker_results)
                compliant_workers += sum(1 for w in worker_results if w.is_compliant)
                last_snapshot = self._serialize_workers(worker_results)
                processed_frames += 1

                if writer.isOpened():
                    writer.write(annotated)
        finally:
            cap.release()
            if writer.isOpened():
                writer.release()

        elapsed = max(1e-4, time.perf_counter() - t_start)
        avg_fps = round(processed_frames / elapsed, 2) if processed_frames else 0.0

        self.db.log_session(
            source_name=path.name,
            source_type="video",
            camera_id=cam_id,
            total_frames=processed_frames,
            total_workers_detected=total_workers,
            compliant_detections=compliant_workers,
            violation_events=len(all_logged),
            avg_fps=avg_fps,
            output_path=out_name if out_path.exists() else None,
        )

        return ProcessingSummary(
            source_name=path.name,
            source_type="video",
            total_frames=processed_frames,
            total_workers_detected=total_workers,
            compliant_detections=compliant_workers,
            violation_events=len(all_logged),
            avg_fps=avg_fps,
            output_filename=out_name if out_path.exists() else None,
            logged_violations=all_logged,
            worker_snapshot=last_snapshot,
        )

    def stream_camera(
        self,
        source: int | str = 0,
        camera_id: str | None = None,
        zone: str | None = None,
    ) -> Iterator[bytes]:
        """Yield MJPEG frames from a webcam or RTSP/HTTP IP camera stream."""
        if cv2 is None:
            return
        cap = cv2.VideoCapture(source)
        cam_id = camera_id or self.default_camera_id
        zone_name = zone or self.default_zone

        if not cap.isOpened():
            # Yield a single informative placeholder frame if no camera is attached
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                f"Camera source unavailable: {source}",
                (40, 230),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )
            ok, buf = cv2.imencode(".jpg", placeholder)
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
            return

        tracker = WorkerTracker(
            iou_threshold=self.tracker_iou,
            max_disappeared_frames=self.max_disappeared,
        )
        analyzer = ComplianceAnalyzer(required_ppe=self.required_ppe)
        v_mgr = ViolationManager(
            confirmation_frames=self.confirmation_frames,
            cooldown_seconds=self.cooldown_seconds,
        )

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                detections = self.detector.detect(frame)
                person_dets = [d for d in detections if d.label == "person"]
                tracked = tracker.update(person_dets)
                worker_results = analyzer.analyze(detections, tracked_workers=tracked)
                annotated = draw_detections(frame, worker_results, detections)

                confirmed = v_mgr.process_frame(worker_results)
                if confirmed:
                    self._record_confirmed(
                        annotated, confirmed, cam_id, zone_name, f"live:{source}"
                    )

                ok_enc, buf = cv2.imencode(".jpg", annotated)
                if not ok_enc:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                )
        finally:
            cap.release()

    @staticmethod
    def _serialize_workers(worker_results: list[WorkerComplianceResult]) -> list[dict[str, Any]]:
        return [
            {
                "worker_id": wr.worker_id,
                "is_compliant": wr.is_compliant,
                "detected_ppe": wr.detected_ppe,
                "missing_ppe": wr.missing_ppe,
                "confidence": round(wr.confidence, 3),
                "bbox": [round(v, 1) for v in wr.bbox],
            }
            for wr in worker_results
        ]
