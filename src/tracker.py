"""Worker tracking across frames, multi-frame violation confirmation, and cooldown control."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

from src.compliance import WorkerComplianceResult
from src.detector import Detection


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union of two XYXY bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    disappeared: int = 0


class WorkerTracker:
    """Lightweight IoU-based multi-object tracker for persistent anonymous worker IDs."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_disappeared_frames: int = 20,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_disappeared_frames = max_disappeared_frames
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, person_detections: list[Detection]) -> list[tuple[str, Detection]]:
        """Associate current-frame person detections with existing worker tracks."""
        if not person_detections:
            expired = []
            for tid, tr in self._tracks.items():
                tr.disappeared += 1
                if tr.disappeared > self.max_disappeared_frames:
                    expired.append(tid)
            for tid in expired:
                del self._tracks[tid]
            return []

        if not self._tracks:
            assigned: list[tuple[str, Detection]] = []
            for det in person_detections:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(track_id=tid, bbox=det.bbox)
                assigned.append((f"Worker-{tid}", det))
            return assigned

        # Greedy IoU matching sorted by highest IoU
        pairs: list[tuple[float, int, int]] = []
        track_ids = list(self._tracks.keys())
        for tid in track_ids:
            for d_idx, det in enumerate(person_detections):
                iou = compute_iou(self._tracks[tid].bbox, det.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, d_idx))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        result_map: dict[int, tuple[str, Detection]] = {}

        for _, tid, d_idx in pairs:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)
            det = person_detections[d_idx]
            self._tracks[tid].bbox = det.bbox
            self._tracks[tid].disappeared = 0
            result_map[d_idx] = (f"Worker-{tid}", det)

        # Increment disappeared count for unmatched tracks
        for tid in track_ids:
            if tid not in matched_tracks:
                self._tracks[tid].disappeared += 1
                if self._tracks[tid].disappeared > self.max_disappeared_frames:
                    del self._tracks[tid]

        # Register new tracks for unmatched detections
        for d_idx, det in enumerate(person_detections):
            if d_idx not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _Track(track_id=tid, bbox=det.bbox)
                result_map[d_idx] = (f"Worker-{tid}", det)

        return [result_map[i] for i in range(len(person_detections))]


@dataclass
class ConfirmedViolation:
    """A PPE violation that passed multi-frame confirmation and cooldown filtering."""

    worker_id: str
    violation_type: str
    confidence: float
    bbox: tuple[float, float, float, float]


class ViolationManager:
    """Confirms violations across consecutive frames and enforces per-worker cooldowns."""

    def __init__(
        self,
        confirmation_frames: int = 3,
        cooldown_seconds: float = 15.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock or time.monotonic
        # Key: (worker_id, violation_type) -> consecutive missing frame count
        self._streaks: dict[tuple[str, str], int] = {}
        # Key: (worker_id, violation_type) -> last logged timestamp
        self._last_logged: dict[tuple[str, str], float] = {}

    def process_frame(
        self, worker_results: list[WorkerComplianceResult]
    ) -> list[ConfirmedViolation]:
        """Update streaks for current frame and return newly confirmed violations."""
        now = self._clock()
        active_keys: set[tuple[str, str]] = set()
        confirmed: list[ConfirmedViolation] = []

        for wr in worker_results:
            for missing_item in wr.missing_ppe:
                v_type = f"NO-{missing_item.capitalize()}"
                key = (wr.worker_id, v_type)
                active_keys.add(key)

                streak = self._streaks.get(key, 0) + 1
                self._streaks[key] = streak

                if streak >= self.confirmation_frames:
                    last_ts = self._last_logged.get(key)
                    if last_ts is None or (now - last_ts) >= self.cooldown_seconds:
                        self._last_logged[key] = now
                        confirmed.append(
                            ConfirmedViolation(
                                worker_id=wr.worker_id,
                                violation_type=v_type,
                                confidence=wr.violation_confidences.get(
                                    missing_item, wr.confidence
                                ),
                                bbox=wr.bbox,
                            )
                        )

        # Reset streaks for (worker, violation) pairs not observed in this frame
        for key in list(self._streaks.keys()):
            if key not in active_keys:
                del self._streaks[key]

        return confirmed
