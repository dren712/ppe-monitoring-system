"""YOLOv8 worker and PPE object detector with OpenCV visualization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:  # Slim serverless environment (e.g. Vercel)
    cv2 = None  # type: ignore[assignment]


# Canonical mapping from common public PPE dataset labels to internal names
CLASS_ALIASES: dict[str, str] = {
    "person": "person",
    "worker": "person",
    "human": "person",
    "hardhat": "helmet",
    "hard-hat": "helmet",
    "hard_hat": "helmet",
    "helmet": "helmet",
    "safety helmet": "helmet",
    "safety-helmet": "helmet",
    "safety_helmet": "helmet",
    "vest": "vest",
    "safety vest": "vest",
    "safety-vest": "vest",
    "safety_vest": "vest",
    "reflective vest": "vest",
    "goggles": "goggles",
    "safety goggles": "goggles",
    "glasses": "goggles",
    "safety glasses": "goggles",
    "gloves": "gloves",
    "safety gloves": "gloves",
    "mask": "mask",
    "face mask": "mask",
    "no-hardhat": "no-helmet",
    "no_hardhat": "no-helmet",
    "no hardhat": "no-helmet",
    "no-helmet": "no-helmet",
    "no_helmet": "no-helmet",
    "no helmet": "no-helmet",
    "no-safety vest": "no-vest",
    "no_safety_vest": "no-vest",
    "no safety vest": "no-vest",
    "no-vest": "no-vest",
    "no_vest": "no-vest",
    "no vest": "no-vest",
    "no-mask": "no-mask",
    "no_mask": "no-mask",
    "no mask": "no-mask",
    "no-goggles": "no-goggles",
    "no_goggles": "no-goggles",
    "no-gloves": "no-gloves",
    "no_gloves": "no-gloves",
}


def normalize_class_name(raw_name: str) -> str:
    """Normalize dataset-specific class names into canonical PPE labels."""
    key = raw_name.strip().lower()
    return CLASS_ALIASES.get(key, key)


@dataclass
class Detection:
    """Single object detection in XYXY pixel coordinates."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    raw_label: str = ""

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class PPEDetector:
    """Wrapper around Ultralytics YOLOv8 for worker and PPE detection."""

    def __init__(
        self,
        weights_path: str | Path = "weights/ppe_yolov8n.pt",
        fallback_weights: str | Path = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        device: str = "auto",
        imgsz: int = 640,
        model_override: Any = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.fallback_weights = str(fallback_weights)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.imgsz = imgsz
        self.model = model_override
        self.model_mode = "custom" if model_override is not None else "unloaded"
        self.has_ppe_classes = False

        if self.model is None:
            self._load_model()
        else:
            self._inspect_model_classes()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError:
            self.model = None
            self.model_mode = "cloud-demo (Pillow/NumPy)"
            self.has_ppe_classes = False
            return

        if self.weights_path.exists():
            self.model = YOLO(str(self.weights_path))
            self.model_mode = f"ppe-weights ({self.weights_path.name})"
        else:
            self.model = YOLO(self.fallback_weights)
            self.model_mode = f"coco-fallback ({self.fallback_weights})"

        self._inspect_model_classes()

    def _inspect_model_classes(self) -> None:
        names = getattr(self.model, "names", {}) or {}
        normalized = {normalize_class_name(str(v)) for v in names.values()}
        ppe_labels = {"helmet", "vest", "goggles", "gloves", "mask", "no-helmet", "no-vest"}
        self.has_ppe_classes = bool(normalized & ppe_labels)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a BGR OpenCV frame and return normalized Detections."""
        if frame is None or frame.size == 0:
            return []

        if self.model is None:
            return self._cloud_demo_detections(frame)

        kwargs: dict[str, Any] = {
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device and self.device != "auto":
            kwargs["device"] = self.device

        results = self.model.predict(frame, **kwargs)
        detections: list[Detection] = []

        for res in results:
            names = getattr(res, "names", None) or getattr(self.model, "names", {})
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue

            xyxy_list = boxes.xyxy.cpu().tolist() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
            conf_list = boxes.conf.cpu().tolist() if hasattr(boxes.conf, "cpu") else boxes.conf
            cls_list = boxes.cls.cpu().tolist() if hasattr(boxes.cls, "cpu") else boxes.cls

            for xyxy, conf, cls_idx in zip(xyxy_list, conf_list, cls_list):
                raw_label = str(names.get(int(cls_idx), cls_idx)) if isinstance(names, dict) else str(names[int(cls_idx)])
                norm_label = normalize_class_name(raw_label)
                detections.append(
                    Detection(
                        label=norm_label,
                        confidence=float(conf),
                        bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        raw_label=raw_label,
                    )
                )

        # If running on COCO fallback weights (no trained PPE classes),
        # supplement with lightweight HSV color-region heuristics for demo/prototype
        # helmet (yellow/white/orange/blue in head region) and safety vest (high-vis yellow/orange/green in torso).
        if not self.has_ppe_classes:
            detections.extend(self._heuristic_ppe_detections(frame, detections))

        return detections

    def _cloud_demo_detections(self, frame: np.ndarray) -> list[Detection]:
        """Lightweight Pillow/NumPy PPE demo detector when YOLO/OpenCV are unavailable."""
        h_img, w_img = frame.shape[:2]
        x1, y1 = int(w_img * 0.22), int(h_img * 0.10)
        x2, y2 = int(w_img * 0.78), int(h_img * 0.92)
        person = Detection(
            label="person",
            confidence=0.91,
            bbox=(float(x1), float(y1), float(x2), float(y2)),
            raw_label="person(demo)",
        )
        dets = [person]
        dets.extend(self._heuristic_ppe_detections(frame, dets))
        return dets

    def _heuristic_ppe_detections(
        self, frame: np.ndarray, existing: list[Detection]
    ) -> list[Detection]:
        """Lightweight HSV fallback for helmet/vest when using COCO-only or demo mode."""
        h_img, w_img = frame.shape[:2]
        if cv2 is not None:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        else:
            # frame is BGR; convert to RGB then HSV via Pillow
            rgb = frame[:, :, ::-1].astype(np.uint8)
            hsv = np.array(Image.fromarray(rgb, mode="RGB").convert("HSV"))
        extra: list[Detection] = []

        for det in existing:
            if det.label != "person":
                continue
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 40:
                continue

            # Head region: top 25% of person bbox
            head_y2 = y1 + max(10, int(bh * 0.25))
            head_roi = hsv[y1:head_y2, x1:x2]
            if head_roi.size > 0:
                h_ch, s_ch, v_ch = head_roi[:, :, 0], head_roi[:, :, 1], head_roi[:, :, 2]
                h_min, h_max = (10, 35) if cv2 is not None else (14, 50)
                yellow_orange = (h_ch >= h_min) & (h_ch <= h_max) & (s_ch >= 90) & (v_ch >= 120)
                white_mask = (s_ch <= 45) & (v_ch >= 200)
                helmet_ratio = (
                    np.count_nonzero(yellow_orange) + np.count_nonzero(white_mask)
                ) / float(head_roi.shape[0] * head_roi.shape[1])
                if helmet_ratio >= 0.14:
                    extra.append(
                        Detection(
                            label="helmet",
                            confidence=min(0.85, 0.45 + helmet_ratio),
                            bbox=(float(x1), float(y1), float(x2), float(head_y2)),
                            raw_label="helmet(heuristic)",
                        )
                    )

            # Torso region: 25% to 65% of person bbox
            torso_y1 = y1 + int(bh * 0.25)
            torso_y2 = y1 + int(bh * 0.65)
            torso_roi = hsv[torso_y1:torso_y2, x1:x2]
            if torso_roi.size > 0:
                th_ch, ts_ch, tv_ch = torso_roi[:, :, 0], torso_roi[:, :, 1], torso_roi[:, :, 2]
                vh_min, vh_max = (15, 45) if cv2 is not None else (21, 64)
                oh_min, oh_max = (5, 18) if cv2 is not None else (7, 25)
                vest_mask = (th_ch >= vh_min) & (th_ch <= vh_max) & (ts_ch >= 100) & (tv_ch >= 120)
                orange_mask = (th_ch >= oh_min) & (th_ch <= oh_max) & (ts_ch >= 120) & (tv_ch >= 120)
                vest_ratio = (
                    np.count_nonzero(vest_mask) + np.count_nonzero(orange_mask)
                ) / float(torso_roi.shape[0] * torso_roi.shape[1])
                if vest_ratio >= 0.18:
                    extra.append(
                        Detection(
                            label="vest",
                            confidence=min(0.85, 0.45 + vest_ratio),
                            bbox=(float(x1), float(torso_y1), float(x2), float(torso_y2)),
                            raw_label="vest(heuristic)",
                        )
                    )

        return extra


def draw_detections(
    frame: np.ndarray,
    worker_results: list[Any],
    raw_detections: list[Detection] | None = None,
) -> np.ndarray:
    """Draw worker compliance boxes, PPE items, and violation badges on a frame."""
    if cv2 is None:
        rgb = frame[:, :, ::-1].astype(np.uint8)
        pil_img = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(pil_img)
        for wr in worker_results:
            x1, y1, x2, y2 = [int(v) for v in wr.bbox]
            color = (34, 197, 94) if wr.is_compliant else (220, 38, 38)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = (
                f"{wr.worker_id}: COMPLIANT"
                if wr.is_compliant
                else f"{wr.worker_id}: NO-{'/'.join(wr.missing_ppe).upper()}"
            )
            draw.rectangle([x1, max(0, y1 - 18), x1 + len(label) * 7 + 8, y1], fill=color)
            draw.text((x1 + 4, max(2, y1 - 15)), label, fill=(255, 255, 255))
        return np.array(pil_img)[:, :, ::-1].copy()

    annotated = frame.copy()

    # Draw individual PPE item boxes subtly
    if raw_detections:
        for det in raw_detections:
            if det.label == "person":
                continue
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            is_neg = det.label.startswith("no-")
            color = (0, 60, 230) if is_neg else (230, 180, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            tag = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                tag,
                (x1, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    # Draw worker bounding boxes with compliance status
    for wr in worker_results:
        x1, y1, x2, y2 = [int(v) for v in wr.bbox]
        color = (40, 180, 60) if wr.is_compliant else (30, 40, 230)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if wr.is_compliant:
            status_text = f"{wr.worker_id}: COMPLIANT"
        else:
            missing_str = ", ".join(wr.missing_ppe)
            status_text = f"{wr.worker_id}: NO-{missing_str.upper()}"

        (tw, th), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bg_y1 = max(0, y1 - th - 10)
        cv2.rectangle(annotated, (x1, bg_y1), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            status_text,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated
