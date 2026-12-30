"""Face detection and worker attendance matching (OpenCV Haar Cascade + Pillow fallback)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:  # Slim serverless environment (e.g. Vercel)
    cv2 = None  # type: ignore[assignment]


@dataclass
class FaceMatch:
    """Detected face bounding box and matched worker identity."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    worker_code: str
    worker_name: str
    department: str
    confidence: float
    is_known: bool


def resize_max_dim(frame: np.ndarray, max_dim: int = 960) -> np.ndarray:
    """Downscale large frames to speed up face + PPE inference without hurting accuracy."""
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame
    scale = max_dim / float(longest)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    if cv2 is not None:
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    rgb = frame[:, :, ::-1].astype(np.uint8)
    resized = Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
    return np.array(resized)[:, :, ::-1].copy()


class FaceAttendanceEngine:
    """Detects faces in frames and matches them against registered worker profiles."""

    def __init__(self, match_threshold: float = 0.68) -> None:
        self.match_threshold = match_threshold
        self._cascades: list[Any] = []
        if cv2 is not None:
            cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
                getattr(cv2, "objdetect", None), "CascadeClassifier", None
            )
            data_mod = getattr(cv2, "data", None)
            if cascade_cls is not None and data_mod is not None:
                for xml_name in (
                    "haarcascade_frontalface_default.xml",
                    "haarcascade_frontalface_alt2.xml",
                ):
                    clf = cascade_cls(data_mod.haarcascades + xml_name)
                    if not clf.empty():
                        self._cascades.append(clf)

    def detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return list of (x1, y1, x2, y2) face bounding boxes."""
        if frame is None or frame.size == 0:
            return []
        h_img, w_img = frame.shape[:2]

        if cv2 is not None and self._cascades:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            for clf in self._cascades:
                faces = clf.detectMultiScale(
                    gray,
                    scaleFactor=1.12,
                    minNeighbors=4,
                    minSize=(36, 36),
                )
                if len(faces) > 0:
                    # Sort largest face first
                    boxes = [
                        (int(x), int(y), int(x + w), int(y + h))
                        for (x, y, w, h) in faces
                    ]
                    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                    return boxes

        # Fallback: upper-center subject crop when no frontal Haar face is found
        cx1, cy1 = int(w_img * 0.28), int(h_img * 0.12)
        cx2, cy2 = int(w_img * 0.72), int(h_img * 0.58)
        if cx2 > cx1 and cy2 > cy1:
            return [(cx1, cy1, cx2, cy2)]
        return []

    def extract_signature(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> list[float]:
        """Extract a lighting-normalized 288-dim face descriptor (histogram + 16x16 patch)."""
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return [0.0] * 288

        if cv2 is not None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            gray = clahe.apply(gray)
            patch = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        else:
            rgb = crop[:, :, ::-1].astype(np.uint8)
            pil_gray = Image.fromarray(rgb, mode="RGB").convert("L")
            gray = np.array(pil_gray)
            patch = np.array(
                pil_gray.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32
            ).flatten()

        # Zero-mean unit-norm 16x16 spatial patch (robust to global brightness shifts)
        patch = patch - float(np.mean(patch))
        patch_norm = float(np.linalg.norm(patch))
        if patch_norm > 1e-6:
            patch /= patch_norm

        # 32-bin normalized intensity histogram
        hist, _ = np.histogram(gray, bins=32, range=(0, 256))
        hist = hist.astype(np.float32)
        hist_norm = float(np.linalg.norm(hist))
        if hist_norm > 1e-6:
            hist /= hist_norm

        vec = np.concatenate([patch * 0.75, hist * 0.25])
        total_norm = float(np.linalg.norm(vec))
        if total_norm > 1e-6:
            vec /= total_norm
        return [round(float(v), 5) for v in vec]

    def signature_to_json(self, sig: list[float]) -> str:
        return json.dumps(sig)

    def match_face(
        self,
        signature: list[float],
        registered_workers: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, float]:
        """Find best matching registered worker by cosine similarity."""
        if not registered_workers:
            return None, 0.0

        query = np.array(signature, dtype=np.float32)
        q_norm = float(np.linalg.norm(query))
        if q_norm == 0:
            return None, 0.0
        query /= q_norm

        best_worker: dict[str, Any] | None = None
        best_score = 0.0

        for worker in registered_workers:
            raw_sig = worker.get("face_signature")
            if not raw_sig:
                continue
            try:
                ref = np.array(json.loads(raw_sig), dtype=np.float32)
            except Exception:
                continue
            if ref.shape != query.shape:
                continue
            r_norm = float(np.linalg.norm(ref))
            if r_norm == 0:
                continue
            score = float(np.dot(query, ref / r_norm))
            if score > best_score:
                best_score = score
                best_worker = worker

        if best_worker is not None and best_score >= self.match_threshold:
            return best_worker, round(best_score, 4)
        return None, round(best_score, 4)

    def identify_in_frame(
        self,
        frame: np.ndarray,
        registered_workers: list[dict[str, Any]],
    ) -> list[FaceMatch]:
        """Detect all faces in a frame and match them against registered workers."""
        boxes = self.detect_faces(frame)
        matches: list[FaceMatch] = []
        for bbox in boxes:
            sig = self.extract_signature(frame, bbox)
            worker, score = self.match_face(sig, registered_workers)
            if worker is not None:
                matches.append(
                    FaceMatch(
                        bbox=bbox,
                        worker_code=worker["worker_code"],
                        worker_name=worker["name"],
                        department=worker.get("department", "Operations"),
                        confidence=score,
                        is_known=True,
                    )
                )
            else:
                matches.append(
                    FaceMatch(
                        bbox=bbox,
                        worker_code="UNKNOWN",
                        worker_name="Unknown Visitor",
                        department="Unregistered",
                        confidence=score,
                        is_known=False,
                    )
                )
        return matches


def draw_face_boxes(frame: np.ndarray, matches: list[FaceMatch]) -> np.ndarray:
    """Draw face recognition bounding boxes and worker labels on a BGR frame."""
    if cv2 is None:
        rgb = frame[:, :, ::-1].astype(np.uint8)
        pil_img = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(pil_img)
        for m in matches:
            x1, y1, x2, y2 = m.bbox
            color = (37, 99, 235) if m.is_known else (245, 158, 11)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = (
                f"{m.worker_name} ({m.worker_code}) {int(m.confidence * 100)}%"
                if m.is_known
                else "Unknown Visitor"
            )
            draw.rectangle([x1, max(0, y1 - 18), x1 + len(label) * 7 + 8, y1], fill=color)
            draw.text((x1 + 4, max(2, y1 - 15)), label, fill=(255, 255, 255))
        return np.array(pil_img)[:, :, ::-1].copy()

    annotated = frame.copy()
    for m in matches:
        x1, y1, x2, y2 = m.bbox
        color = (235, 99, 37) if m.is_known else (11, 158, 245)  # BGR
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{m.worker_name} ({m.worker_code}) {int(m.confidence * 100)}%"
            if m.is_known
            else "Unknown Visitor"
        )
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated
